"""GPU-6: GW250114 Disjoint Pre-Merger vs. Ringdown Spinning Kerr Area Analysis (No Shortcuts).

Pure-stdlib core (`pyproject.toml` `dependencies = []`), zero-GPU (`0.00 CU`) empirical
verification pipeline replacing the Wave-3 `C2` fixed initial-area constant (`237,223.1 km^2`)
and mixed-clock window check with full pre-merger posterior uncertainty propagation and strict
same-clock disjoint time-window enforcement:

- Primary pre-merger & post-merger time-domain posteriors: LVK Discovery Paper release
  `Zenodo 16877102` (`10.5281/zenodo.16877102`, `CC-BY-4.0`, runtime-only, 0 B in repos/R2,
  supplement to `arXiv:2509.08054` / `Phys. Rev. Lett. 135, 111403 (2025)`): 16 time-domain
  truncated `TDInf` pre-merger ensembles (`-250 t_M .. 0 t_M`, incl. full 35-col
  `pre_-40M_with_lnL_cut.dat`), 34 `ringdown` post-merger ensembles (`6M..20M`), early `4M..6M`
  two-mode ensembles, independent `pyRing` ensembles, and composite prior `area_change_prior.dat`.
- Extended complete start-time sweep (`0M..30M` for `(2,2,0)` and `0M..20M` for `(2,2,0)+(2,2,1)`)
  and frequency-domain IMRCT cross-check: LVK Companion release `Zenodo 17018009`
  (`10.5281/zenodo.17018009`, `MIT`, runtime-only, supplement to `arXiv:2509.08099`).
- Exact full Cartesian-product ($N_i \times N_f$) pairwise convolution in pure Python stdlib
  (zero Monte Carlo pairing noise) computing exact $P(A_f > A_i)$, two-cumulant $X_{\text{diff}}$
  (Eq. 15 of `2509.08054` / Eq. 10 of `2509.08099`), fractional $X_{\text{frac}}$, exact 50% and
  90% credible intervals, prior-adjusted Bayes factors, and exact width-inflation comparison
  against the retired fixed-constant shortcut (`237,223.1 km^2`).
- Epistemic ceiling: `E3.5` at best (`class_c_empirical_unverified_by_kernel`,
  `kernel_authority == 0`). Zero raw data committed to `physproof-forge`, `PhysProof`, or R2.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tarfile
import time
from typing import Any, Sequence

from campaigns.c2_lvk_kerr_area import (
    G_MSUN_OVER_C2_KM,
    O4B_GR_CONCORDANCE_DISCLOSURE,
    kerr_area_physical_km2,
)
from guards.pple_receipt import assert_zero_pii
from guards.spdx_audit import (
    SPDX_TIER_CC0,
    SPDX_TIER_CC_BY_4,
    SPDX_TIER_HARD_BLOCKED,
    SPDX_TIER_PERMISSIVE,
    classify_spdx_policy,
)

GPU6_LANE_ID = "GPU-6"
GPU6_SCHEMA_VERSION = "physproof-gpu6-gw250114-disjoint-area-v1"
GPU6_MAX_EPISTEMIC_GRADE = "E3.5"
GPU6_ALLOWED_EPISTEMIC_GRADES: frozenset[str] = frozenset({"E0", "E3", "E3.5"})
GPU6_TRUST_TIER = "class_c_empirical_unverified_by_kernel"

MIN_PREMERGER_POSTERIOR_SAMPLES = 50
MIN_RINGDOWN_POSTERIOR_SAMPLES = 50
MIN_PREMERGER_REL_STD = 1e-4  # Rejects fixed-constant or near-degenerate A_init shortcuts

DEFAULT_BOOTSTRAP_REPLICATES = 2000
MIN_BOOTSTRAP_REPLICATES = 200
DEFAULT_BOOTSTRAP_SEED = 20261230

SIGMA_DEFINITION_NOTE = (
    "X_diff = mean(Delta A) / std(Delta A) and X_frac = mean(Delta A / A_i) / std(Delta A / A_i) "
    "follow Eq. 15 of arXiv:2509.08054 and Eq. 10 of arXiv:2509.08099; they are mean/std ratios, "
    "not one-sided Gaussian tail-probability equivalents Phi^{-1}(P_grow)."
)
DISJOINTNESS_SCOPE_NOTE = (
    "validate_same_clock_disjoint_window verifies the time-window bounds declared in code "
    "configuration (Table 2 of arXiv:2509.08054); it does not independently inspect timestamps "
    "or likelihood masks inside raw LVK data files."
)
DECISION_RULE_PROVENANCE_NOTE = (
    "Decision rule fixed in code; linear-QNM start times (10.5 t_Mf for 220, 6 t_Mf for 220+221, "
    "10 t_Mf for pyRing) taken from arXiv:2509.08054 and arXiv:2509.08099."
)

VALID_CLOCK_FRAMES: frozenset[str] = frozenset({"geocenter", "H1", "L1"})
VALID_AREA_FRAMES: frozenset[str] = frozenset({"detector_frame", "source_frame"})
VALID_AREA_UNITS: frozenset[str] = frozenset({"geom_msun2", "km2"})

BANNED_GW250114_MODES: frozenset[str] = frozenset({
    "full_imr",
    "imr_shared",
    "imr_full_waveform",
    "joint_imr",
    "nrsur7dq4_full",
    "bilby_full_imr",
})

# Reference clock & timescales from arXiv:2509.08054 Table 2 (verified directly from paper)
GW250114_REFERENCE_CLOCK: dict[str, Any] = {
    "source": "arXiv:2509.08054 Table 2 (LVK Discovery Paper, Phys. Rev. Lett. 135, 111403, 2025)",
    "t_peak_geocenter_s": 1420878141.235932,
    "t_peak_h1_s": 1420878141.2190118,
    "t_peak_l1_s": 1420878141.2165165,
    "ra_rad": 2.333,
    "dec_rad": 0.190,
    "psi_rad": 1.329,
    "ref_redshifted_total_mass_msun": 71.849,
    "t_M_s": 0.354e-3,
    "ref_redshifted_final_mass_msun": 68.409,
    "t_Mf_s": 0.337e-3,
    "ref_redshift_median_aux": 0.085579,
    "ref_redshift_ci90_aux": [0.071313, 0.100328],
}

# Retired Wave-3 C2 fixed-constant shortcut (documented explicitly for before-vs-after audit)
RETIRED_C2_FIXED_A_INIT_KM2: float = round(
    kerr_area_physical_km2(33.6, 0.05) + kerr_area_physical_km2(32.2, 0.05), 2
)

# Model linear-QNM validity onsets taken from arXiv:2509.08054 & arXiv:2509.08099 (fixed in code)
MODEL_VALIDITY_ONSET_M: dict[str, float] = {
    "220": 10.5,
    "220+221": 6.0,
    "pyring_220": 10.0,
}

# Verified LVK published figures from opened arXiv:2509.08054 and arXiv:2509.08099
LVK_PUBLISHED_BENCHMARKS: dict[str, Any] = {
    "arxiv_2509_08054": {
        "arxiv_id": "2509.08054",
        "doi": "10.1103/kw5g-d732",
        "title": "GW250114: testing Hawking's area law and the Kerr nature of black holes",
        "method": "time_domain_disjoint_tdinf_vs_ringdown_pyring",
        "primary_pre_merger_t_lt_M": -40.0,
        "primary_post_merger_220_t_gt_Mf": 10.5,
        "primary_220_significance_sigma": 4.4,
        "primary_220_221_t_gt_Mf": 6.0,
        "primary_220_221_significance_sigma": 3.6,
        "min_sigma_for_t_lt_gt_neg250M": 3.4,
        "sigma_threshold_for_t_lt_ge_neg10M": 5.0,
        "pre_merger_snr_at_neg40M": 55.0,
    },
    "arxiv_2509_08099": {
        "arxiv_id": "2509.08099",
        "title": "Black Hole Spectroscopy and Tests of General Relativity with GW250114",
        "method": "frequency_domain_imrct_full_signal",
        "imrct_area_diff_significance_sigma": 4.8,
        "imrct_area_frac_significance_sigma": 3.7,
        "nr_fit_stability_220_M": [11, 40],
        "nr_fit_stability_220_221_M": [6, 34],
        "note": (
            "2509.08099 Sec. .9 splits the full signal in frequency domain (IMRCT) without excising "
            "the merger and maps post-inspiral progenitor parameters to remnant area via NR fits; "
            "stronger GR assumptions and full-signal SNR yield 4.8 sigma_IMRCT (3.7 sigma_IMRCT fractional)."
        ),
    },
}

# Verified LVK/GWOSC archive registry for GPU-6
GW250114_ARCHIVES: dict[str, dict[str, Any]] = {
    "zenodo_16877102": {
        "archive_id": "zenodo_16877102",
        "zenodo_id": 16877102,
        "doi": "10.5281/zenodo.16877102",
        "source_ref": "https://zenodo.org/records/16877102",
        "primary_file": "GW250114_data_release.tar.gz",
        "expected_size_bytes": 113_795_240,
        "expected_md5": "58c00488e66bc87d588b642cbdf33e2d",
        "license_spdx": "CC-BY-4.0",
        "spdx_tier": SPDX_TIER_CC_BY_4,
        "epistemic_grade": "E3.5",
        "role": (
            "LVK GW250114 discovery paper (arXiv:2509.08054) time-domain truncated pre-merger TDInf "
            "and post-merger ringdown/pyRing posterior ensembles (runtime scratch only; zero LVK code copied)"
        ),
    },
    "zenodo_17018009": {
        "archive_id": "zenodo_17018009",
        "zenodo_id": 17018009,
        "doi": "10.5281/zenodo.17018009",
        "source_ref": "https://zenodo.org/records/17018009",
        "primary_file": "TGR_companion_S250114ax_results.tar.gz",
        "expected_size_bytes": 1_671_496_586,
        "expected_md5": "8778398081ef5713e4c762169c9fd65c",
        "license_spdx": "MIT",
        "spdx_tier": SPDX_TIER_PERMISSIVE,
        "epistemic_grade": "E3.5",
        "role": (
            "LVK GW250114 companion paper (arXiv:2509.08099) complete 0M..30M (220) and 0M..20M (220+221) "
            "ringdown ArviZ NetCDF4 sweeps, pyRing posteriors, and IMRCT summary"
        ),
    },
    "gw250114_gwosc_strain": {
        "archive_id": "gw250114_gwosc_strain",
        "doi": "10.7935/1g4j-2028",
        "source_ref": "https://gwosc.org/eventapi/html/O4_Discovery_Papers/GW250114_082203/v1/",
        "primary_file": "GW250114_082203-v1_H1_L1_strain",
        "expected_size_bytes": 81_639_827,
        "license_spdx": "CC0-1.0",
        "spdx_tier": SPDX_TIER_CC0,
        "epistemic_grade": "E3.5",
        "role": "GWOSC CC0-1.0 raw H1/L1 strain provenance anchor (0 B in git)",
    },
}

# Composite prior P_prior(Delta A > 0) from data/area_change_prior.dat (fixed in code)
FIXED_COMPOSITE_PRIOR_P_GROW: float = 0.647774


@dataclass(frozen=True)
class SameClockDisjointWindow:
    """Declared same-clock disjoint pre-merger and post-merger time windows (code configuration)."""

    inspiral_clock_frame: str
    ringdown_clock_frame: str
    inspiral_start_s: float
    inspiral_end_s: float
    ringdown_start_s: float
    ringdown_end_s: float
    required_gap_s: float
    inspiral_mode: str = "tdinf_premerger_truncated"
    ringdown_mode: str = "ringdown_postmerger_qnm"


@dataclass(frozen=True)
class FixedDecisionRule:
    """GW250114 'area grew' classification thresholds (fixed in code; start times from paper)."""

    model_family: str
    t0_valid_min_M: float
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW
    strong_p_min: float = 0.9973
    strong_x_diff_min: float = 3.0
    strong_bf_min: float = 100.0
    consistent_p_min: float = 0.95
    consistent_x_diff_min: float = 1.645
    consistent_bf_min: float = 10.0
    tension_p_max: float = 0.05


def kerr_area_geom_msun2(mass_msun: float, spin_chi: float) -> float:
    """Exact spinning Kerr horizon area in geometric units `8*pi*M^2*(1 + sqrt(1 - chi^2))` [G^2 M_sun^2 / c^4]."""
    if not math.isfinite(mass_msun) or mass_msun <= 0.0:
        raise ValueError(f"gw250114_invalid_mass: mass_msun={mass_msun} must be finite positive")
    if not math.isfinite(spin_chi) or abs(spin_chi) > 1.0:
        raise ValueError(f"gw250114_super_extremal_spin: |chi|={abs(spin_chi)} > 1.0")
    return 8.0 * math.pi * (mass_msun * mass_msun) * (1.0 + math.sqrt(max(0.0, 1.0 - spin_chi * spin_chi)))


def geom_det_to_source_km2_scale(redshift_z: float) -> float:
    """Convert detector-frame geometric area `G^2 M_sun^2 / c^4` to physical source-frame `km^2`."""
    if not math.isfinite(redshift_z) or redshift_z < 0.0:
        raise ValueError(f"gw250114_invalid_redshift: z={redshift_z} must be finite non-negative")
    return (G_MSUN_OVER_C2_KM * G_MSUN_OVER_C2_KM) / ((1.0 + redshift_z) ** 2)


def validate_gw250114_spdx_surface(
    archive_id: str,
    *,
    target_surface: str,
    allow_pickle: bool = False,
) -> str:
    """Fail-closed Gate G0-SPDX + zero-unpickle guard for GPU-6 LVK archives."""
    if allow_pickle:
        raise ValueError("gw250114_pickle_forbidden: allow_pickle=True is strictly banned")
    if archive_id not in GW250114_ARCHIVES:
        raise ValueError(f"gw250114_unknown_archive: {archive_id!r} not in verified GPU-6 registry")
    rec = GW250114_ARCHIVES[archive_id]
    tier = classify_spdx_policy(
        rec["license_spdx"],
        dataset_id=archive_id,
        source_ref=rec["source_ref"],
    )
    if tier == SPDX_TIER_HARD_BLOCKED:
        raise ValueError(f"gw250114_spdx_hard_blocked: {archive_id!r}")
    if tier != SPDX_TIER_CC0 and target_surface in ("physproof_cc0", "r2_public"):
        raise ValueError(
            f"gw250114_non_cc0_surface_violation: {archive_id!r} (tier={tier}) forbidden on {target_surface!r}"
        )
    return tier


def assert_epistemic_grade_ceiling(
    epistemic_grade: str,
    *,
    trust_tier: str = GPU6_TRUST_TIER,
    kernel_authority: int = 0,
) -> None:
    """Fail-closed guard enforcing GW250114 grade <= E3.5 and strictly zero kernel authority."""
    if epistemic_grade not in GPU6_ALLOWED_EPISTEMIC_GRADES:
        raise ValueError(
            f"gw250114_grade_ceiling_exceeded: grade={epistemic_grade!r} exceeds ceiling "
            f"{GPU6_MAX_EPISTEMIC_GRADE!r} (allowed: {sorted(GPU6_ALLOWED_EPISTEMIC_GRADES)})"
        )
    if trust_tier != GPU6_TRUST_TIER or kernel_authority != 0:
        raise ValueError(
            f"gw250114_kernel_authority_violation: trust_tier={trust_tier!r}, "
            f"kernel_authority={kernel_authority} (must be {GPU6_TRUST_TIER!r} and 0)"
        )


def assert_nondegenerate_premerger_posterior(
    a_init: Sequence[float],
    *,
    min_samples: int = MIN_PREMERGER_POSTERIOR_SAMPLES,
    min_rel_std: float = MIN_PREMERGER_REL_STD,
) -> dict[str, float]:
    """Fail closed if pre-merger initial area is a fixed constant or degenerate shortcut.

    Directly prevents the retired `A_init = 237,223.1 km^2` zero-uncertainty shortcut from
    re-entering GW250114 area-increase intervals.
    """
    n = len(a_init)
    if n < min_samples:
        raise ValueError(
            f"gw250114_degenerate_premerger_posterior: n={n} < min_samples={min_samples}"
        )
    vals = [float(v) for v in a_init]
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError("gw250114_invalid_area_samples: all pre-merger areas must be finite positive")
    mean_v = sum(vals) / float(n)
    var_v = sum((v - mean_v) ** 2 for v in vals) / float(n)
    std_v = math.sqrt(max(0.0, var_v))
    rel_std = std_v / mean_v if mean_v > 0.0 else 0.0
    if rel_std < min_rel_std:
        raise ValueError(
            f"gw250114_degenerate_premerger_posterior: rel_std={rel_std:.3e} < {min_rel_std:.1e} "
            "(fixed-constant initial-area shortcuts without uncertainty are strictly rejected)"
        )
    return {"n": float(n), "mean": mean_v, "std": std_v, "rel_std": rel_std}


def validate_same_clock_disjoint_window(window: SameClockDisjointWindow) -> dict[str, Any]:
    """Fail-closed guard requiring identical clock frame and strict causal gap between windows.

    Catches mixed-clock bugs (e.g., comparing LIGO Hanford peak against geocenter ringdown t_0)
    as well as full-IMR mode labels and touching/overlapping time windows.
    Scope: verifies the time windows declared in code configuration only; it does not
    independently inspect timestamps inside raw LVK data files.
    """
    iclock = window.inspiral_clock_frame.strip()
    rclock = window.ringdown_clock_frame.strip()
    if iclock not in VALID_CLOCK_FRAMES or rclock not in VALID_CLOCK_FRAMES:
        raise ValueError(
            f"gw250114_invalid_clock_frame: inspiral={iclock!r}, ringdown={rclock!r} "
            f"(expected one of {sorted(VALID_CLOCK_FRAMES)})"
        )
    if iclock != rclock:
        raise ValueError(
            f"gw250114_mixed_clock_frame: inspiral clock {iclock!r} != ringdown clock {rclock!r} "
            "(cannot prove causal gap across unsynchronized detector vs geocenter clocks)"
        )
    imode = window.inspiral_mode.strip().lower()
    rmode = window.ringdown_mode.strip().lower()
    if imode in BANNED_GW250114_MODES or rmode in BANNED_GW250114_MODES:
        raise ValueError(
            f"gw250114_full_imr_mode_banned: inspiral={window.inspiral_mode!r}, ringdown={window.ringdown_mode!r}"
        )
    times = (
        window.inspiral_start_s,
        window.inspiral_end_s,
        window.ringdown_start_s,
        window.ringdown_end_s,
        window.required_gap_s,
    )
    if not all(math.isfinite(t) for t in times):
        raise ValueError("gw250114_nonfinite_window_time: all timestamps must be finite")
    if window.inspiral_start_s >= window.inspiral_end_s or window.ringdown_start_s >= window.ringdown_end_s:
        raise ValueError("gw250114_invalid_window_bounds: require start < end for both windows")
    if window.required_gap_s < 0.0:
        raise ValueError(f"gw250114_negative_required_gap: {window.required_gap_s} < 0")
    actual_gap_s = window.ringdown_start_s - window.inspiral_end_s
    if window.inspiral_end_s + window.required_gap_s >= window.ringdown_start_s:
        raise ValueError(
            f"gw250114_window_overlap_or_insufficient_gap: actual_gap_s={actual_gap_s:.6f} "
            f"<= required_gap_s={window.required_gap_s:.6f} on clock={iclock!r}"
        )
    return {
        "disjoint_verified": True,
        "verification_scope": "declared_code_config_only_not_raw_file_timestamps",
        "clock_frame": iclock,
        "inspiral_window_s": [window.inspiral_start_s, window.inspiral_end_s],
        "ringdown_window_s": [window.ringdown_start_s, window.ringdown_end_s],
        "required_gap_s": window.required_gap_s,
        "actual_gap_s": round(actual_gap_s, 9),
        "actual_gap_ms": round(actual_gap_s * 1000.0, 4),
        "inspiral_mode": window.inspiral_mode,
        "ringdown_mode": window.ringdown_mode,
    }


def make_gw250114_same_clock_window(
    *,
    t_lt_M: float,
    t_gt_Mf: float,
    clock_frame: str = "geocenter",
    inspiral_duration_s: float = 1.4,
    ringdown_duration_s: float = 0.6,
    required_gap_s: float = 0.0,
    inspiral_mode: str = "tdinf_premerger_truncated",
    ringdown_mode: str = "ringdown_postmerger_qnm",
) -> SameClockDisjointWindow:
    """Construct a same-clock disjoint window from Table-2 peak time and `(t_<, t_>)` offsets."""
    key_map = {
        "geocenter": "t_peak_geocenter_s",
        "H1": "t_peak_h1_s",
        "L1": "t_peak_l1_s",
    }
    if clock_frame not in key_map:
        raise ValueError(f"gw250114_invalid_clock_frame: {clock_frame!r}")
    t_peak = float(GW250114_REFERENCE_CLOCK[key_map[clock_frame]])
    t_end_insp = t_peak + t_lt_M * float(GW250114_REFERENCE_CLOCK["t_M_s"])
    t_start_rd = t_peak + t_gt_Mf * float(GW250114_REFERENCE_CLOCK["t_Mf_s"])
    return SameClockDisjointWindow(
        inspiral_clock_frame=clock_frame,
        ringdown_clock_frame=clock_frame,
        inspiral_start_s=t_end_insp - inspiral_duration_s,
        inspiral_end_s=t_end_insp,
        ringdown_start_s=t_start_rd,
        ringdown_end_s=t_start_rd + ringdown_duration_s,
        required_gap_s=required_gap_s,
        inspiral_mode=inspiral_mode,
        ringdown_mode=ringdown_mode,
    )


def validate_common_area_frame_and_units(
    *,
    inspiral_frame: str,
    ringdown_frame: str,
    inspiral_units: str,
    ringdown_units: str,
) -> dict[str, str]:
    """Fail closed if pre-merger and post-merger area arrays differ in frame or units."""
    if inspiral_frame not in VALID_AREA_FRAMES or ringdown_frame not in VALID_AREA_FRAMES:
        raise ValueError(
            f"gw250114_frame_or_unit_mismatch: invalid frame insp={inspiral_frame!r}, rd={ringdown_frame!r}"
        )
    if inspiral_units not in VALID_AREA_UNITS or ringdown_units not in VALID_AREA_UNITS:
        raise ValueError(
            f"gw250114_frame_or_unit_mismatch: invalid units insp={inspiral_units!r}, rd={ringdown_units!r}"
        )
    if inspiral_frame != ringdown_frame or inspiral_units != ringdown_units:
        raise ValueError(
            f"gw250114_frame_or_unit_mismatch: insp=({inspiral_frame}, {inspiral_units}) "
            f"!= rd=({ringdown_frame}, {ringdown_units})"
        )
    return {"frame": inspiral_frame, "units": inspiral_units}


def validate_fixed_decision_rule(rule: FixedDecisionRule) -> None:
    """Fail-closed sanity check protecting fixed decision-rule thresholds from silent weakening."""
    if rule.model_family not in MODEL_VALIDITY_ONSET_M:
        raise ValueError(f"gw250114_unknown_model_family: {rule.model_family!r}")
    min_onset = MODEL_VALIDITY_ONSET_M[rule.model_family]
    if not math.isfinite(rule.t0_valid_min_M) or rule.t0_valid_min_M < min_onset:
        raise ValueError(
            f"gw250114_decision_rule_weakened: t0_valid_min_M={rule.t0_valid_min_M} < "
            f"paper validity onset {min_onset} for {rule.model_family!r}"
        )
    if not (0.0 < rule.p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={rule.p_prior_grow}")
    if not (0.99 <= rule.strong_p_min < 1.0) or rule.strong_x_diff_min < 3.0 or rule.strong_bf_min < 100.0:
        raise ValueError("gw250114_decision_rule_weakened: STRONG_GROWTH thresholds below fixed floors")
    if not (0.90 <= rule.consistent_p_min < rule.strong_p_min) or rule.consistent_x_diff_min < 1.645:
        raise ValueError("gw250114_decision_rule_weakened: CONSISTENT_GROWTH thresholds below fixed floors")
    if not (0.0 < rule.tension_p_max <= 0.05):
        raise ValueError("gw250114_decision_rule_weakened: TENSION_DECREASE threshold invalid")


def validate_bootstrap_config(*, n_bootstrap: int, seed: int) -> None:
    """Fail-closed guard requiring deterministic non-negative integer seed and sufficient replicates."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < MIN_BOOTSTRAP_REPLICATES:
        raise ValueError(
            f"gw250114_invalid_bootstrap_replicates: n_bootstrap={n_bootstrap!r} < {MIN_BOOTSTRAP_REPLICATES}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            f"gw250114_invalid_bootstrap_seed: seed={seed!r} must be a non-negative integer"
        )


def onesided_gaussian_sigma_from_prob(p: float) -> float | None:
    """Return one-sided Gaussian tail equivalent Phi^{-1}(p), or None if p <= 0 or p >= 1."""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return None
    if p == 0.5:
        return 0.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if p > 0.5:
        target_tail = 1.0 - p
        lo, hi = 0.0, 12.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(mid * inv_sqrt2) > target_tail:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    target_tail = p
    lo, hi = 0.0, 12.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid * inv_sqrt2) > target_tail:
            lo = mid
        else:
            hi = mid
    return -0.5 * (lo + hi)


def compute_empirical_bf_grow(
    *,
    grow_pairs: int,
    n_init: int,
    n_final: int,
    p_prior_grow: float,
    n_eff_override: int | None = None,
) -> dict[str, Any]:
    """Compute prior-adjusted BF_grow with an honest smaller-sample scale on zero overlap.

    When zero pairs violate A_f > A_i, we NEVER treat N_i * N_f pairs as independent draws;
    instead we flag `no_overlap_in_samples = True` and report the smaller-sample lower-bound
    scale `n_eff / prior_odds` where `n_eff = min(N_i, N_f)` (or an explicit conservative
    effective sample size `n_eff_override <= min(N_i, N_f)`).
    """
    if n_init <= 0 or n_final <= 0:
        raise ValueError(f"gw250114_invalid_sample_counts: n_init={n_init}, n_final={n_final}")
    n_pairs = n_init * n_final
    if grow_pairs < 0 or grow_pairs > n_pairs:
        raise ValueError(f"gw250114_invalid_grow_pairs: grow_pairs={grow_pairs} outside [0, {n_pairs}]")
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")

    violating_pairs = n_pairs - grow_pairs
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)
    n_eff = min(n_init, n_final)
    if n_eff_override is not None:
        if n_eff_override <= 0 or n_eff_override > n_eff:
            raise ValueError(
                f"gw250114_invalid_n_eff_override: {n_eff_override} outside (0, {n_eff}]"
            )
        n_eff = int(n_eff_override)

    if violating_pairs == 0:
        # Honest smaller-sample scale (p_eff = n_eff / (n_eff + 1) => odds = n_eff), NEVER n_pairs!
        bf_lower = float(n_eff) / prior_odds
        return {
            "bf_grow": round(bf_lower, 4),
            "bf_is_lower_bound": True,
            "no_overlap_in_samples": True,
            "bf_bound_n_eff": int(n_eff),
            "bf_display": f"no overlap in the samples (>{bf_lower:.0f} at n_eff={n_eff})",
        }
    if grow_pairs == 0:
        return {
            "bf_grow": 0.0,
            "bf_is_lower_bound": False,
            "no_overlap_in_samples": False,
            "bf_bound_n_eff": None,
            "bf_display": "0.0",
        }
    p_grow = grow_pairs / float(n_pairs)
    bf = (p_grow / (1.0 - p_grow)) / prior_odds
    return {
        "bf_grow": round(bf, 4),
        "bf_is_lower_bound": False,
        "no_overlap_in_samples": False,
        "bf_bound_n_eff": None,
        "bf_display": f"{bf:.1f}",
    }


def _sorted_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("empty array for quantile")
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _count_diff_le(a_init_sorted: Sequence[float], a_final_sorted: Sequence[float], x: float) -> int:
    """Exact count of pairs `(a, b)` with `a_final[b] - a_init[a] <= x` in O(N_i + N_f)."""
    n_i = len(a_init_sorted)
    j = 0
    total = 0
    for af in a_final_sorted:
        thresh = af - x
        while j < n_i and a_init_sorted[j] < thresh:
            j += 1
        total += n_i - j
    return total


def _count_frac_le(a_init_sorted: Sequence[float], a_final_sorted: Sequence[float], r: float) -> int:
    """Exact count of pairs `(a, b)` with `(a_final[b] - a_init[a]) / a_init[a] <= r` in O(N_i + N_f)."""
    if r <= -1.0:
        return 0
    inv_one_plus_r = 1.0 / (1.0 + r)
    n_i = len(a_init_sorted)
    j = 0
    total = 0
    for af in a_final_sorted:
        thresh = af * inv_one_plus_r
        while j < n_i and a_init_sorted[j] < thresh:
            j += 1
        total += n_i - j
    return total


def _exact_order_stat_diff(
    a_init_sorted: Sequence[float],
    a_final_sorted: Sequence[float],
    rank_1based: int,
    *,
    n_iters: int = 60,
) -> float:
    """Exact `rank_1based`-th smallest value of `A_f - A_i` over all `N_i * N_f` pairs."""
    lo = a_final_sorted[0] - a_init_sorted[-1]
    hi = a_final_sorted[-1] - a_init_sorted[0]
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if _count_diff_le(a_init_sorted, a_final_sorted, mid) >= rank_1based:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _exact_pairwise_quantile_diff(
    a_init_sorted: Sequence[float],
    a_final_sorted: Sequence[float],
    q: float,
) -> float:
    """Exact linear-interpolated empirical quantile of `A_f - A_i` over all `N_i * N_f` pairs."""
    n_total = len(a_init_sorted) * len(a_final_sorted)
    pos = q * (n_total - 1)
    k_lo = int(math.floor(pos)) + 1
    k_hi = int(math.ceil(pos)) + 1
    v_lo = _exact_order_stat_diff(a_init_sorted, a_final_sorted, k_lo)
    if k_hi == k_lo:
        return v_lo
    v_hi = _exact_order_stat_diff(a_init_sorted, a_final_sorted, k_hi)
    frac = pos - math.floor(pos)
    return v_lo * (1.0 - frac) + v_hi * frac


def _exact_order_stat_frac(
    a_init_sorted: Sequence[float],
    a_final_sorted: Sequence[float],
    rank_1based: int,
    *,
    n_iters: int = 60,
) -> float:
    """Exact `rank_1based`-th smallest value of `(A_f - A_i) / A_i` over all `N_i * N_f` pairs."""
    lo = (a_final_sorted[0] / a_init_sorted[-1]) - 1.0
    hi = (a_final_sorted[-1] / a_init_sorted[0]) - 1.0
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if _count_frac_le(a_init_sorted, a_final_sorted, mid) >= rank_1based:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _exact_pairwise_quantile_frac(
    a_init_sorted: Sequence[float],
    a_final_sorted: Sequence[float],
    q: float,
) -> float:
    """Exact linear-interpolated empirical quantile of `(A_f - A_i) / A_i` over all `N_i * N_f` pairs."""
    n_total = len(a_init_sorted) * len(a_final_sorted)
    pos = q * (n_total - 1)
    k_lo = int(math.floor(pos)) + 1
    k_hi = int(math.ceil(pos)) + 1
    v_lo = _exact_order_stat_frac(a_init_sorted, a_final_sorted, k_lo)
    if k_hi == k_lo:
        return v_lo
    v_hi = _exact_order_stat_frac(a_init_sorted, a_final_sorted, k_hi)
    frac = pos - math.floor(pos)
    return v_lo * (1.0 - frac) + v_hi * frac


def _bootstrap_bf_quantile(sorted_bf: Sequence[float], q: float) -> float | None:
    """Return linear-interpolated quantile of bootstrap BF values, or None if infinite (no overlap)."""
    n = len(sorted_bf)
    if n == 0:
        raise ValueError("empty bootstrap array")
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    if math.isinf(sorted_bf[lo]) or math.isinf(sorted_bf[hi]):
        return None
    frac = pos - lo
    return round(float(sorted_bf[lo] * (1.0 - frac) + sorted_bf[hi] * frac), 4)


def compute_exact_pairwise_area_stats(
    a_init: Sequence[float],
    a_final: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    a_init_fixed_shortcut: float | None = None,
    min_premerger_samples: int = MIN_PREMERGER_POSTERIOR_SAMPLES,
    min_ringdown_samples: int = MIN_RINGDOWN_POSTERIOR_SAMPLES,
) -> dict[str, Any]:
    """Compute exact full Cartesian-product (`N_i * N_f`) statistics for independent `A_i` and `A_f`.

    Pure Python standard library (zero Monte Carlo pairing noise, deterministic to machine precision).
    Enforces `assert_nondegenerate_premerger_posterior` fail-closed.
    Note: `x_diff_sigma` and `x_frac_sigma` are mean/std ratios (Eq. 15 of arXiv:2509.08054),
    not one-sided Gaussian tail equivalents (`p_grow_gaussian_onesided_sigma`).
    """
    init_chk = assert_nondegenerate_premerger_posterior(
        a_init, min_samples=min_premerger_samples
    )
    n_f = len(a_final)
    if n_f < min_ringdown_samples:
        raise ValueError(
            f"gw250114_insufficient_ringdown_samples: n={n_f} < min={min_ringdown_samples}"
        )
    af_vals = [float(v) for v in a_final]
    if any((not math.isfinite(v)) or v <= 0.0 for v in af_vals):
        raise ValueError("gw250114_invalid_area_samples: all post-merger areas must be finite positive")
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")

    ai_sorted = sorted(float(v) for v in a_init)
    af_sorted = sorted(af_vals)
    n_i = len(ai_sorted)
    n_pairs = n_i * n_f

    mu_i = init_chk["mean"]
    std_i = init_chk["std"]
    mu_f = sum(af_sorted) / float(n_f)
    var_f = sum((v - mu_f) ** 2 for v in af_sorted) / float(n_f)
    std_f = math.sqrt(max(0.0, var_f))

    # Exact two-cumulant difference ratio X_diff = mean(Delta A) / std(Delta A)
    # (Eq. 15 of 2509.08054 / Eq. 10 of 2509.08099 — NOT a Gaussian tail probability equivalent)
    sigma_diff = math.sqrt(std_f * std_f + std_i * std_i)
    x_diff = (mu_f - mu_i) / sigma_diff if sigma_diff > 0.0 else 0.0

    # Exact two-cumulant fractional-difference ratio X_frac (2509.08099 Sec. .9)
    inv_ai = [1.0 / v for v in ai_sorted]
    mu_u = sum(inv_ai) / float(n_i)
    var_u = sum((u - mu_u) ** 2 for u in inv_ai) / float(n_i)
    mu_frac = mu_f * mu_u - 1.0
    var_frac = (var_f * var_u) + (var_f * mu_u * mu_u) + (mu_f * mu_f * var_u)
    std_frac = math.sqrt(max(0.0, var_frac))
    x_frac = mu_frac / std_frac if std_frac > 0.0 else 0.0

    # Exact count of pairs with A_f > A_i over all N_i * N_f pairs
    grow_pairs = 0
    for af in af_sorted:
        grow_pairs += bisect_left(ai_sorted, af)
    p_grow = grow_pairs / float(n_pairs)
    violating_pairs = n_pairs - grow_pairs

    # Overlap draw counts: how many individual draws sit in the overlap region?
    n_rd_below_max_pre = bisect_left(af_sorted, ai_sorted[-1])
    n_rd_le_max_pre = bisect_right(af_sorted, ai_sorted[-1])
    n_pre_above_min_rd = n_i - bisect_right(ai_sorted, af_sorted[0])

    bf_info = compute_empirical_bf_grow(
        grow_pairs=grow_pairs,
        n_init=n_i,
        n_final=n_f,
        p_prior_grow=p_prior_grow,
    )
    z_tail = onesided_gaussian_sigma_from_prob(p_grow)

    # Exact order-statistic quantiles over all N_i * N_f pairs
    da_q05 = _exact_pairwise_quantile_diff(ai_sorted, af_sorted, 0.05)
    da_q25 = _exact_pairwise_quantile_diff(ai_sorted, af_sorted, 0.25)
    da_q50 = _exact_pairwise_quantile_diff(ai_sorted, af_sorted, 0.50)
    da_q75 = _exact_pairwise_quantile_diff(ai_sorted, af_sorted, 0.75)
    da_q95 = _exact_pairwise_quantile_diff(ai_sorted, af_sorted, 0.95)

    r_q05 = _exact_pairwise_quantile_frac(ai_sorted, af_sorted, 0.05)
    r_q25 = _exact_pairwise_quantile_frac(ai_sorted, af_sorted, 0.25)
    r_q50 = _exact_pairwise_quantile_frac(ai_sorted, af_sorted, 0.50)
    r_q75 = _exact_pairwise_quantile_frac(ai_sorted, af_sorted, 0.75)
    r_q95 = _exact_pairwise_quantile_frac(ai_sorted, af_sorted, 0.95)

    af_q05 = _sorted_quantile(af_sorted, 0.05)
    af_q50 = _sorted_quantile(af_sorted, 0.50)
    af_q95 = _sorted_quantile(af_sorted, 0.95)
    ai_q05 = _sorted_quantile(ai_sorted, 0.05)
    ai_q50 = _sorted_quantile(ai_sorted, 0.50)
    ai_q95 = _sorted_quantile(ai_sorted, 0.95)

    # Direct comparison with the retired fixed-constant A_init shortcut (sigma_i = 0)
    fixed_ref = float(a_init_fixed_shortcut) if a_init_fixed_shortcut is not None else ai_q50
    da_fixed_lo90 = af_q05 - fixed_ref
    da_fixed_med = af_q50 - fixed_ref
    da_fixed_hi90 = af_q95 - fixed_ref
    width_full = da_q95 - da_q05
    width_fixed = da_fixed_hi90 - da_fixed_lo90
    width_inflation = (width_full / width_fixed) if width_fixed > 0.0 else 1.0
    x_diff_fixed = ((mu_f - fixed_ref) / std_f) if std_f > 0.0 else 0.0
    p_grow_fixed = (n_f - bisect_left(af_sorted, fixed_ref)) / float(n_f)

    return {
        "n_init": n_i,
        "n_final": n_f,
        "n_exact_pairs": n_pairs,
        "a_init_mean": round(mu_i, 4),
        "a_init_std": round(std_i, 4),
        "a_init_median": round(ai_q50, 4),
        "a_init_max": round(ai_sorted[-1], 4),
        "a_init_ci90": [round(ai_q05, 4), round(ai_q95, 4)],
        "a_final_mean": round(mu_f, 4),
        "a_final_std": round(std_f, 4),
        "a_final_median": round(af_q50, 4),
        "a_final_min": round(af_sorted[0], 4),
        "a_final_ci90": [round(af_q05, 4), round(af_q95, 4)],
        "delta_a_mean": round(mu_f - mu_i, 4),
        "delta_a_std": round(sigma_diff, 4),
        "delta_a_median": round(da_q50, 4),
        "delta_a_ci50": [round(da_q25, 4), round(da_q75, 4)],
        "delta_a_ci90": [round(da_q05, 4), round(da_q95, 4)],
        "frac_delta_a_mean": round(mu_frac, 6),
        "frac_delta_a_std": round(std_frac, 6),
        "frac_delta_a_median": round(r_q50, 6),
        "frac_delta_a_ci50": [round(r_q25, 6), round(r_q75, 6)],
        "frac_delta_a_ci90": [round(r_q05, 6), round(r_q95, 6)],
        "p_grow_exact": round(p_grow, 8),
        "p_grow_gaussian_onesided_sigma": round(z_tail, 4) if z_tail is not None else None,
        "violating_pairs": int(violating_pairs),
        "n_ringdown_below_max_premerger": int(n_rd_below_max_pre),
        "n_ringdown_le_max_premerger": int(n_rd_le_max_pre),
        "n_premerger_above_min_ringdown": int(n_pre_above_min_rd),
        "x_diff_sigma": round(x_diff, 4),
        "x_frac_sigma": round(x_frac, 4),
        "p_prior_grow": round(p_prior_grow, 6),
        "bf_grow": bf_info["bf_grow"],
        "bf_is_lower_bound": bf_info["bf_is_lower_bound"],
        "no_overlap_in_samples": bf_info["no_overlap_in_samples"],
        "bf_bound_n_eff": bf_info["bf_bound_n_eff"],
        "bf_display": bf_info["bf_display"],
        "shortcut_comparison": {
            "a_init_fixed_ref": round(fixed_ref, 4),
            "delta_a_fixed_median": round(da_fixed_med, 4),
            "delta_a_fixed_ci90": [round(da_fixed_lo90, 4), round(da_fixed_hi90, 4)],
            "ci90_width_full": round(width_full, 4),
            "ci90_width_fixed": round(width_fixed, 4),
            "ci90_width_inflation_ratio": round(width_inflation, 4),
            "x_diff_fixed_shortcut_sigma": round(x_diff_fixed, 4),
            "p_grow_fixed_shortcut": round(p_grow_fixed, 8),
            "shortcut_false_positive_ci90_flip": bool(da_fixed_lo90 > 0.0 and da_q05 <= 0.0),
        },
    }


def compute_pairwise_area_bootstrap(
    a_init: Sequence[float],
    a_final: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_premerger_samples: int = MIN_PREMERGER_POSTERIOR_SAMPLES,
    min_ringdown_samples: int = MIN_RINGDOWN_POSTERIOR_SAMPLES,
) -> dict[str, Any]:
    """Fixed-seed nonparametric bootstrap over BOTH posterior lists (`a_init` and `a_final`).

    Quantifies finite-sample sampling uncertainty on `P_grow`, `BF_grow`, and `X_diff`
    using exact prefix-sum pair counting on each bootstrap resample (zero external deps).
    """
    init_chk = assert_nondegenerate_premerger_posterior(
        a_init, min_samples=min_premerger_samples
    )
    validate_bootstrap_config(n_bootstrap=n_bootstrap, seed=seed)
    n_f = len(a_final)
    if n_f < min_ringdown_samples:
        raise ValueError(
            f"gw250114_insufficient_ringdown_samples: n={n_f} < min={min_ringdown_samples}"
        )
    af_vals = [float(v) for v in a_final]
    if any((not math.isfinite(v)) or v <= 0.0 for v in af_vals):
        raise ValueError("gw250114_invalid_area_samples: all post-merger areas must be finite positive")
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")

    ai_sorted = sorted(float(v) for v in a_init)
    af_sorted = sorted(af_vals)
    n_i = len(ai_sorted)
    n_pairs = n_i * n_f
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)

    mu_i0 = float(init_chk["mean"])
    mu_f0 = sum(af_sorted) / float(n_f)
    ai_c = [v - mu_i0 for v in ai_sorted]
    ai_c2 = [d * d for d in ai_c]
    af_c = [v - mu_f0 for v in af_sorted]
    af_c2 = [d * d for d in af_c]
    c_idx = [bisect_left(ai_sorted, af) for af in af_sorted]

    rng = random.Random(seed)
    p_boot: list[float] = []
    x_boot: list[float] = []
    bf_boot: list[float] = []
    n_no_overlap = 0

    for _ in range(n_bootstrap):
        w_i = [0] * n_i
        dm_i_sum = 0.0
        dm_i2_sum = 0.0
        for _ in range(n_i):
            idx = rng.randrange(n_i)
            w_i[idx] += 1
            dm_i_sum += ai_c[idx]
            dm_i2_sum += ai_c2[idx]
        prefix_i = [0] * (n_i + 1)
        acc = 0
        for j, mult in enumerate(w_i):
            acc += mult
            prefix_i[j + 1] = acc

        grow_b = 0
        dm_f_sum = 0.0
        dm_f2_sum = 0.0
        for _ in range(n_f):
            k = rng.randrange(n_f)
            grow_b += prefix_i[c_idx[k]]
            dm_f_sum += af_c[k]
            dm_f2_sum += af_c2[k]

        p_b = grow_b / float(n_pairs)
        p_boot.append(p_b)

        dm_i = dm_i_sum / float(n_i)
        var_i = max(0.0, dm_i2_sum / float(n_i) - dm_i * dm_i)
        dm_f = dm_f_sum / float(n_f)
        var_f = max(0.0, dm_f2_sum / float(n_f) - dm_f * dm_f)
        sig_b = math.sqrt(var_f + var_i)
        x_boot.append(((mu_f0 + dm_f) - (mu_i0 + dm_i)) / sig_b if sig_b > 0.0 else 0.0)

        if grow_b == n_pairs:
            bf_boot.append(math.inf)
            n_no_overlap += 1
        elif grow_b == 0:
            bf_boot.append(0.0)
        else:
            bf_boot.append((p_b / (1.0 - p_b)) / prior_odds)

    p_boot.sort()
    x_boot.sort()
    bf_boot.sort()

    p_mean = sum(p_boot) / float(n_bootstrap)
    p_std = math.sqrt(max(0.0, sum((v - p_mean) ** 2 for v in p_boot) / float(n_bootstrap)))
    x_mean = sum(x_boot) / float(n_bootstrap)
    x_std = math.sqrt(max(0.0, sum((v - x_mean) ** 2 for v in x_boot) / float(n_bootstrap)))

    bf_q025 = _bootstrap_bf_quantile(bf_boot, 0.025)
    bf_q05 = _bootstrap_bf_quantile(bf_boot, 0.05)
    bf_q50 = _bootstrap_bf_quantile(bf_boot, 0.50)
    bf_q95 = _bootstrap_bf_quantile(bf_boot, 0.95)
    bf_q975 = _bootstrap_bf_quantile(bf_boot, 0.975)
    n_eff = min(n_i, n_f)

    return {
        "method": "independent_nonparametric_bootstrap_both_lists",
        "rng_backend": "stdlib_mt19937",
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_init": n_i,
        "n_final": n_f,
        "p_grow_ci90": [round(_sorted_quantile(p_boot, 0.05), 8), round(_sorted_quantile(p_boot, 0.95), 8)],
        "p_grow_ci95": [round(_sorted_quantile(p_boot, 0.025), 8), round(_sorted_quantile(p_boot, 0.975), 8)],
        "p_grow_boot_std": round(p_std, 8),
        "x_diff_ci90": [round(_sorted_quantile(x_boot, 0.05), 4), round(_sorted_quantile(x_boot, 0.95), 4)],
        "x_diff_ci95": [round(_sorted_quantile(x_boot, 0.025), 4), round(_sorted_quantile(x_boot, 0.975), 4)],
        "x_diff_boot_std": round(x_std, 4),
        "bf_grow_median": bf_q50,
        "bf_grow_ci90": [bf_q05, bf_q95],
        "bf_grow_ci95": [bf_q025, bf_q975],
        "bf_ci90_lo_no_overlap": bf_q05 is None,
        "bf_ci90_hi_no_overlap": bf_q95 is None,
        "bf_ci95_lo_no_overlap": bf_q025 is None,
        "bf_ci95_hi_no_overlap": bf_q975 is None,
        "n_no_overlap_replicates": int(n_no_overlap),
        "frac_no_overlap_replicates": round(n_no_overlap / float(n_bootstrap), 6),
        "bf_smaller_sample_lower_bound": round(float(n_eff) / prior_odds, 4),
        "bf_smaller_sample_n_eff": int(n_eff),
    }


def _validate_weighted_components(
    components: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    min_ringdown_samples: int = MIN_RINGDOWN_POSTERIOR_SAMPLES,
) -> tuple[list[list[float]], list[float]]:
    if not components or len(components) != len(weights):
        raise ValueError(
            f"gw250114_invalid_mixture_weights: n_components={len(components)} != n_weights={len(weights)}"
        )
    w_list = [float(w) for w in weights]
    if any((not math.isfinite(w)) or w <= 0.0 for w in w_list):
        raise ValueError(f"gw250114_invalid_mixture_weights: all weights must be finite positive ({w_list})")
    if abs(sum(w_list) - 1.0) > 1e-9:
        raise ValueError(f"gw250114_invalid_mixture_weights: sum(weights)={sum(w_list):.12f} != 1.0")
    sorted_comps: list[list[float]] = []
    for idx, comp in enumerate(components):
        if len(comp) < min_ringdown_samples:
            raise ValueError(
                f"gw250114_insufficient_ringdown_samples: component[{idx}] n={len(comp)} < {min_ringdown_samples}"
            )
        vals = sorted(float(v) for v in comp)
        if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
            raise ValueError("gw250114_invalid_area_samples: all component areas must be finite positive")
        sorted_comps.append(vals)
    return sorted_comps, w_list


def compute_weighted_mixture_area_stats(
    a_init: Sequence[float],
    components: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    a_init_fixed_shortcut: float | None = None,
    min_premerger_samples: int = MIN_PREMERGER_POSTERIOR_SAMPLES,
    min_ringdown_samples: int = MIN_RINGDOWN_POSTERIOR_SAMPLES,
) -> dict[str, Any]:
    """Compute exact weighted-mixture statistics over multiple post-merger ensembles without duplication.

    For `ringdown (4,000 draws)` + `pyRing (2,000 draws)` at `weights=(0.5, 0.5)`, point estimates
    match equal-pipeline weighting without inflating sample count or distinct pair count.
    """
    init_chk = assert_nondegenerate_premerger_posterior(
        a_init, min_samples=min_premerger_samples
    )
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")
    sorted_comps, w_list = _validate_weighted_components(
        components, weights, min_ringdown_samples=min_ringdown_samples
    )
    ai_sorted = sorted(float(v) for v in a_init)
    n_i = len(ai_sorted)
    comp_sizes = [len(c) for c in sorted_comps]
    n_distinct_f = sum(comp_sizes)
    n_distinct_pairs = n_i * n_distinct_f

    mu_i = init_chk["mean"]
    std_i = init_chk["std"]
    comp_means = [sum(c) / float(len(c)) for c in sorted_comps]
    mu_f = sum(w * m for w, m in zip(w_list, comp_means))
    m2_f = sum(
        w * (sum((v - mu_f) ** 2 for v in c) / float(len(c)))
        for w, c in zip(w_list, sorted_comps)
    )
    var_f = max(0.0, m2_f)
    std_f = math.sqrt(var_f)

    sigma_diff = math.sqrt(std_f * std_f + std_i * std_i)
    x_diff = (mu_f - mu_i) / sigma_diff if sigma_diff > 0.0 else 0.0

    inv_ai = [1.0 / v for v in ai_sorted]
    mu_u = sum(inv_ai) / float(n_i)
    var_u = sum((u - mu_u) ** 2 for u in inv_ai) / float(n_i)
    mu_frac = mu_f * mu_u - 1.0
    var_frac = (var_f * var_u) + (var_f * mu_u * mu_u) + (mu_f * mu_f * var_u)
    std_frac = math.sqrt(max(0.0, var_frac))
    x_frac = mu_frac / std_frac if std_frac > 0.0 else 0.0

    p_grow = 0.0
    violating_distinct = 0
    grow_distinct = 0
    per_comp_below_max_pre: list[int] = []
    per_comp_le_max_pre: list[int] = []
    for w, c in zip(w_list, sorted_comps):
        gp = sum(bisect_left(ai_sorted, af) for af in c)
        np_c = n_i * len(c)
        p_grow += w * (gp / float(np_c))
        grow_distinct += gp
        violating_distinct += np_c - gp
        per_comp_below_max_pre.append(bisect_left(c, ai_sorted[-1]))
        per_comp_le_max_pre.append(bisect_right(c, ai_sorted[-1]))

    min_af_all = min(c[0] for c in sorted_comps)
    max_af_all = max(c[-1] for c in sorted_comps)
    n_pre_above_min_rd = n_i - bisect_right(ai_sorted, min_af_all)

    # Kish effective sample size for weighted mixture
    kish_n_eff_f = 1.0 / sum((w * w) / float(len(c)) for w, c in zip(w_list, sorted_comps))
    n_eff_mix = min(n_i, max(1, int(math.floor(kish_n_eff_f))))
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)
    if violating_distinct == 0:
        bf_lower = float(n_eff_mix) / prior_odds
        bf_grow = round(bf_lower, 4)
        bf_is_lower_bound = True
        no_overlap = True
        bf_bound_n_eff: int | None = int(n_eff_mix)
        bf_display = f"no overlap in the samples (>{bf_lower:.0f} at n_eff={n_eff_mix})"
    elif grow_distinct == 0:
        bf_grow = 0.0
        bf_is_lower_bound = False
        no_overlap = False
        bf_bound_n_eff = None
        bf_display = "0.0"
    else:
        bf_val = (p_grow / (1.0 - p_grow)) / prior_odds
        bf_grow = round(bf_val, 4)
        bf_is_lower_bound = False
        no_overlap = False
        bf_bound_n_eff = None
        bf_display = f"{bf_val:.1f}"

    z_tail = onesided_gaussian_sigma_from_prob(p_grow)

    def _mix_q_diff(q: float) -> float:
        lo = min_af_all - ai_sorted[-1]
        hi = max_af_all - ai_sorted[0]
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            cdf = sum(
                w * (_count_diff_le(ai_sorted, c, mid) / float(n_i * len(c)))
                for w, c in zip(w_list, sorted_comps)
            )
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _mix_q_frac(q: float) -> float:
        lo = (min_af_all / ai_sorted[-1]) - 1.0
        hi = (max_af_all / ai_sorted[0]) - 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            cdf = sum(
                w * (_count_frac_le(ai_sorted, c, mid) / float(n_i * len(c)))
                for w, c in zip(w_list, sorted_comps)
            )
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _mix_q_af(q: float) -> float:
        lo, hi = min_af_all, max_af_all
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            cdf = sum(w * (bisect_right(c, mid) / float(len(c))) for w, c in zip(w_list, sorted_comps))
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    da_q05, da_q25, da_q50, da_q75, da_q95 = (_mix_q_diff(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))
    r_q05, r_q25, r_q50, r_q75, r_q95 = (_mix_q_frac(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))
    af_q05, af_q50, af_q95 = (_mix_q_af(q) for q in (0.05, 0.50, 0.95))
    ai_q05, ai_q50, ai_q95 = (_sorted_quantile(ai_sorted, q) for q in (0.05, 0.50, 0.95))

    fixed_ref = float(a_init_fixed_shortcut) if a_init_fixed_shortcut is not None else ai_q50
    da_fixed_lo90 = af_q05 - fixed_ref
    da_fixed_med = af_q50 - fixed_ref
    da_fixed_hi90 = af_q95 - fixed_ref
    width_full = da_q95 - da_q05
    width_fixed = da_fixed_hi90 - da_fixed_lo90
    width_inflation = (width_full / width_fixed) if width_fixed > 0.0 else 1.0
    x_diff_fixed = ((mu_f - fixed_ref) / std_f) if std_f > 0.0 else 0.0
    p_grow_fixed = sum(
        w * ((len(c) - bisect_left(c, fixed_ref)) / float(len(c)))
        for w, c in zip(w_list, sorted_comps)
    )

    return {
        "n_init": n_i,
        "n_final": n_distinct_f,
        "n_exact_pairs": n_distinct_pairs,
        "mixture_component_sizes": comp_sizes,
        "mixture_component_weights": [round(w, 6) for w in w_list],
        "mixture_kish_n_eff_final": round(kish_n_eff_f, 2),
        "a_init_mean": round(mu_i, 4),
        "a_init_std": round(std_i, 4),
        "a_init_median": round(ai_q50, 4),
        "a_init_max": round(ai_sorted[-1], 4),
        "a_init_ci90": [round(ai_q05, 4), round(ai_q95, 4)],
        "a_final_mean": round(mu_f, 4),
        "a_final_std": round(std_f, 4),
        "a_final_median": round(af_q50, 4),
        "a_final_min": round(min_af_all, 4),
        "a_final_ci90": [round(af_q05, 4), round(af_q95, 4)],
        "delta_a_mean": round(mu_f - mu_i, 4),
        "delta_a_std": round(sigma_diff, 4),
        "delta_a_median": round(da_q50, 4),
        "delta_a_ci50": [round(da_q25, 4), round(da_q75, 4)],
        "delta_a_ci90": [round(da_q05, 4), round(da_q95, 4)],
        "frac_delta_a_mean": round(mu_frac, 6),
        "frac_delta_a_std": round(std_frac, 6),
        "frac_delta_a_median": round(r_q50, 6),
        "frac_delta_a_ci50": [round(r_q25, 6), round(r_q75, 6)],
        "frac_delta_a_ci90": [round(r_q05, 6), round(r_q95, 6)],
        "p_grow_exact": round(p_grow, 8),
        "p_grow_gaussian_onesided_sigma": round(z_tail, 4) if z_tail is not None else None,
        "violating_pairs_distinct": int(violating_distinct),
        "n_ringdown_below_max_premerger": int(sum(per_comp_below_max_pre)),
        "n_ringdown_below_max_premerger_per_component": per_comp_below_max_pre,
        "n_ringdown_le_max_premerger": int(sum(per_comp_le_max_pre)),
        "n_premerger_above_min_ringdown": int(n_pre_above_min_rd),
        "x_diff_sigma": round(x_diff, 4),
        "x_frac_sigma": round(x_frac, 4),
        "p_prior_grow": round(p_prior_grow, 6),
        "bf_grow": bf_grow,
        "bf_is_lower_bound": bf_is_lower_bound,
        "no_overlap_in_samples": no_overlap,
        "bf_bound_n_eff": bf_bound_n_eff,
        "bf_display": bf_display,
        "shortcut_comparison": {
            "a_init_fixed_ref": round(fixed_ref, 4),
            "delta_a_fixed_median": round(da_fixed_med, 4),
            "delta_a_fixed_ci90": [round(da_fixed_lo90, 4), round(da_fixed_hi90, 4)],
            "ci90_width_full": round(width_full, 4),
            "ci90_width_fixed": round(width_fixed, 4),
            "ci90_width_inflation_ratio": round(width_inflation, 4),
            "x_diff_fixed_shortcut_sigma": round(x_diff_fixed, 4),
            "p_grow_fixed_shortcut": round(p_grow_fixed, 8),
            "shortcut_false_positive_ci90_flip": bool(da_fixed_lo90 > 0.0 and da_q05 <= 0.0),
        },
    }


def compute_weighted_mixture_bootstrap(
    a_init: Sequence[float],
    components: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_premerger_samples: int = MIN_PREMERGER_POSTERIOR_SAMPLES,
    min_ringdown_samples: int = MIN_RINGDOWN_POSTERIOR_SAMPLES,
) -> dict[str, Any]:
    """Stratified fixed-seed bootstrap over `a_init` and each component at its true sample size."""
    init_chk = assert_nondegenerate_premerger_posterior(
        a_init, min_samples=min_premerger_samples
    )
    validate_bootstrap_config(n_bootstrap=n_bootstrap, seed=seed)
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")
    sorted_comps, w_list = _validate_weighted_components(
        components, weights, min_ringdown_samples=min_ringdown_samples
    )
    ai_sorted = sorted(float(v) for v in a_init)
    n_i = len(ai_sorted)
    comp_sizes = [len(c) for c in sorted_comps]
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)

    mu_i0 = float(init_chk["mean"])
    ai_c = [v - mu_i0 for v in ai_sorted]
    ai_c2 = [d * d for d in ai_c]
    mu_ref = sum(w * (sum(c) / float(len(c))) for w, c in zip(w_list, sorted_comps))
    comp_c = [[v - mu_ref for v in c] for c in sorted_comps]
    comp_c2 = [[d * d for d in dc] for dc in comp_c]
    comp_c_idx = [[bisect_left(ai_sorted, af) for af in c] for c in sorted_comps]

    rng = random.Random(seed)
    p_boot: list[float] = []
    x_boot: list[float] = []
    bf_boot: list[float] = []
    n_no_overlap = 0

    for _ in range(n_bootstrap):
        w_i = [0] * n_i
        dm_i_sum = 0.0
        dm_i2_sum = 0.0
        for _ in range(n_i):
            idx = rng.randrange(n_i)
            w_i[idx] += 1
            dm_i_sum += ai_c[idx]
            dm_i2_sum += ai_c2[idx]
        prefix_i = [0] * (n_i + 1)
        acc = 0
        for j, mult in enumerate(w_i):
            acc += mult
            prefix_i[j + 1] = acc

        p_b = 0.0
        dm_f = 0.0
        m2_f = 0.0
        all_grow = True
        none_grow = True
        for w, sz, dc, dc2, cidx in zip(w_list, comp_sizes, comp_c, comp_c2, comp_c_idx):
            gp = 0
            s1 = 0.0
            s2 = 0.0
            for _ in range(sz):
                k = rng.randrange(sz)
                gp += prefix_i[cidx[k]]
                s1 += dc[k]
                s2 += dc2[k]
            np_c = n_i * sz
            if gp < np_c:
                all_grow = False
            if gp > 0:
                none_grow = False
            p_b += w * (gp / float(np_c))
            dm_f += w * (s1 / float(sz))
            m2_f += w * (s2 / float(sz))

        p_boot.append(p_b)
        dm_i = dm_i_sum / float(n_i)
        var_i = max(0.0, dm_i2_sum / float(n_i) - dm_i * dm_i)
        var_f = max(0.0, m2_f - dm_f * dm_f)
        sig_b = math.sqrt(var_f + var_i)
        x_boot.append(((mu_ref + dm_f) - (mu_i0 + dm_i)) / sig_b if sig_b > 0.0 else 0.0)

        if all_grow:
            bf_boot.append(math.inf)
            n_no_overlap += 1
        elif none_grow:
            bf_boot.append(0.0)
        else:
            bf_boot.append((p_b / (1.0 - p_b)) / prior_odds)

    p_boot.sort()
    x_boot.sort()
    bf_boot.sort()

    p_mean = sum(p_boot) / float(n_bootstrap)
    p_std = math.sqrt(max(0.0, sum((v - p_mean) ** 2 for v in p_boot) / float(n_bootstrap)))
    x_mean = sum(x_boot) / float(n_bootstrap)
    x_std = math.sqrt(max(0.0, sum((v - x_mean) ** 2 for v in x_boot) / float(n_bootstrap)))

    bf_q025 = _bootstrap_bf_quantile(bf_boot, 0.025)
    bf_q05 = _bootstrap_bf_quantile(bf_boot, 0.05)
    bf_q50 = _bootstrap_bf_quantile(bf_boot, 0.50)
    bf_q95 = _bootstrap_bf_quantile(bf_boot, 0.95)
    bf_q975 = _bootstrap_bf_quantile(bf_boot, 0.975)
    kish_n_eff_f = 1.0 / sum((w * w) / float(sz) for w, sz in zip(w_list, comp_sizes))
    n_eff = min(n_i, max(1, int(math.floor(kish_n_eff_f))))

    return {
        "method": "stratified_nonparametric_bootstrap_weighted_mixture",
        "rng_backend": "stdlib_mt19937",
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_init": n_i,
        "component_sizes": comp_sizes,
        "component_weights": [round(w, 6) for w in w_list],
        "p_grow_ci90": [round(_sorted_quantile(p_boot, 0.05), 8), round(_sorted_quantile(p_boot, 0.95), 8)],
        "p_grow_ci95": [round(_sorted_quantile(p_boot, 0.025), 8), round(_sorted_quantile(p_boot, 0.975), 8)],
        "p_grow_boot_std": round(p_std, 8),
        "x_diff_ci90": [round(_sorted_quantile(x_boot, 0.05), 4), round(_sorted_quantile(x_boot, 0.95), 4)],
        "x_diff_ci95": [round(_sorted_quantile(x_boot, 0.025), 4), round(_sorted_quantile(x_boot, 0.975), 4)],
        "x_diff_boot_std": round(x_std, 4),
        "bf_grow_median": bf_q50,
        "bf_grow_ci90": [bf_q05, bf_q95],
        "bf_grow_ci95": [bf_q025, bf_q975],
        "bf_ci90_lo_no_overlap": bf_q05 is None,
        "bf_ci90_hi_no_overlap": bf_q95 is None,
        "bf_ci95_lo_no_overlap": bf_q025 is None,
        "bf_ci95_hi_no_overlap": bf_q975 is None,
        "n_no_overlap_replicates": int(n_no_overlap),
        "frac_no_overlap_replicates": round(n_no_overlap / float(n_bootstrap), 6),
        "bf_smaller_sample_lower_bound": round(float(n_eff) / prior_odds, 4),
        "bf_smaller_sample_n_eff": int(n_eff),
    }


def classify_area_growth_verdict(
    stats: dict[str, Any],
    *,
    t0_M: float,
    rule: FixedDecisionRule,
) -> dict[str, Any]:
    """Mechanically apply the fixed GW250114 'area grew' decision rule."""
    validate_fixed_decision_rule(rule)
    in_validity_regime = bool(t0_M >= rule.t0_valid_min_M)
    p_grow = float(stats["p_grow_exact"])
    x_diff = float(stats["x_diff_sigma"])
    bf_grow = float(stats["bf_grow"])
    lo90 = float(stats["delta_a_ci90"][0])
    hi90 = float(stats["delta_a_ci90"][1])

    if not in_validity_regime:
        verdict = "PRE_VALIDITY_TRANSIENT"
    elif (
        p_grow >= rule.strong_p_min
        and x_diff >= rule.strong_x_diff_min
        and lo90 > 0.0
        and bf_grow >= rule.strong_bf_min
    ):
        verdict = "STRONG_GROWTH"
    elif (
        p_grow >= rule.consistent_p_min
        and x_diff >= rule.consistent_x_diff_min
        and lo90 > 0.0
        and bf_grow >= rule.consistent_bf_min
    ):
        verdict = "CONSISTENT_GROWTH"
    elif p_grow <= rule.tension_p_max and hi90 < 0.0:
        verdict = "TENSION_DECREASE"
    else:
        verdict = "INCONCLUSIVE_BROAD"

    return {
        "verdict": verdict,
        "in_validity_regime": in_validity_regime,
        "t0_M": t0_M,
        "t0_valid_min_M": rule.t0_valid_min_M,
        "model_family": rule.model_family,
    }


def evaluate_disjoint_gw250114_pair(
    *,
    window: SameClockDisjointWindow,
    a_init: Sequence[float],
    a_final: Sequence[float],
    t0_M: float,
    rule: FixedDecisionRule,
    inspiral_frame: str = "detector_frame",
    ringdown_frame: str = "detector_frame",
    inspiral_units: str = "geom_msun2",
    ringdown_units: str = "geom_msun2",
    a_init_fixed_shortcut: float | None = None,
    aux_redshift_z: float | None = None,
    epistemic_grade: str = GPU6_MAX_EPISTEMIC_GRADE,
    include_bootstrap: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Full fail-closed single-point evaluation of GW250114 disjoint pre-merger vs ringdown area."""
    assert_epistemic_grade_ceiling(epistemic_grade)
    win_cert = validate_same_clock_disjoint_window(window)
    fu = validate_common_area_frame_and_units(
        inspiral_frame=inspiral_frame,
        ringdown_frame=ringdown_frame,
        inspiral_units=inspiral_units,
        ringdown_units=ringdown_units,
    )
    stats = compute_exact_pairwise_area_stats(
        a_init,
        a_final,
        p_prior_grow=rule.p_prior_grow,
        a_init_fixed_shortcut=a_init_fixed_shortcut,
    )
    decision = classify_area_growth_verdict(stats, t0_M=t0_M, rule=rule)

    out: dict[str, Any] = {
        "epistemic_grade": epistemic_grade,
        "trust_tier": GPU6_TRUST_TIER,
        "kernel_authority": 0,
        "frame": fu["frame"],
        "units": fu["units"],
        "disjoint_window": win_cert,
        "decision": decision,
        "stats": stats,
    }
    if include_bootstrap:
        out["bootstrap"] = compute_pairwise_area_bootstrap(
            a_init,
            a_final,
            p_prior_grow=rule.p_prior_grow,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
    if aux_redshift_z is not None and fu["frame"] == "detector_frame" and fu["units"] == "geom_msun2":
        scale = geom_det_to_source_km2_scale(aux_redshift_z)
        sc = stats["shortcut_comparison"]
        out["aux_source_km2"] = {
            "redshift_z_ref": round(aux_redshift_z, 6),
            "scale_km2_per_geom_det": round(scale, 6),
            "a_init_median_km2": round(stats["a_init_median"] * scale, 2),
            "a_init_std_km2": round(stats["a_init_std"] * scale, 2),
            "a_init_ci90_km2": [
                round(stats["a_init_ci90"][0] * scale, 2),
                round(stats["a_init_ci90"][1] * scale, 2),
            ],
            "a_final_median_km2": round(stats["a_final_median"] * scale, 2),
            "a_final_ci90_km2": [
                round(stats["a_final_ci90"][0] * scale, 2),
                round(stats["a_final_ci90"][1] * scale, 2),
            ],
            "delta_a_median_km2": round(stats["delta_a_median"] * scale, 2),
            "delta_a_ci90_km2": [
                round(stats["delta_a_ci90"][0] * scale, 2),
                round(stats["delta_a_ci90"][1] * scale, 2),
            ],
            "delta_a_fixed_shortcut_ci90_km2": [
                round(sc["delta_a_fixed_ci90"][0] * scale, 2),
                round(sc["delta_a_fixed_ci90"][1] * scale, 2),
            ],
        }
    return out


def build_gpu6_attribution_manifest(
    archive_checksums: dict[str, dict[str, Any]],
    *,
    generated_utc: str = "2026-12-30T23:55:00Z",
) -> dict[str, Any]:
    """Generate `GPU6_GW250114_ATTRIBUTION.json` pinning LVK/GWOSC licenses and checksums."""
    entries = []
    for aid in sorted(GW250114_ARCHIVES.keys()):
        meta = GW250114_ARCHIVES[aid]
        run = archive_checksums.get(aid, {})
        entries.append({
            "archive_id": aid,
            "doi": meta["doi"],
            "source_ref": meta["source_ref"],
            "primary_file": meta["primary_file"],
            "license_spdx": meta["license_spdx"],
            "spdx_tier": meta["spdx_tier"],
            "epistemic_grade_ceiling": meta["epistemic_grade"],
            "role": meta["role"],
            "fetch_status": "fetched_and_verified" if run.get("bytes", 0) > 0 else "registered_not_fetched_in_run",
            "verified_bytes": int(run.get("bytes", 0)),
            "verified_md5": str(run.get("md5", "")),
            "verified_sha256": str(run.get("sha256", "")),
            "zero_bytes_in_physproof_or_r2": True,
            "clean_room_no_cc_by_code_copied": True,
        })
    manifest = {
        "schema": "physproof-gpu6-attribution-v1",
        "lane_id": GPU6_LANE_ID,
        "generated_utc": generated_utc,
        "epistemic_grade_ceiling": GPU6_MAX_EPISTEMIC_GRADE,
        "zero_bundled_raw_data": True,
        "gpu_cu_spent": 0.0,
        "o4b_gr_concordance_disclosure": O4B_GR_CONCORDANCE_DISCLOSURE,
        "literature_references": LVK_PUBLISHED_BENCHMARKS,
        "archives": entries,
    }
    assert_zero_pii(json.dumps(manifest, sort_keys=True), context="gpu6_attribution_manifest")
    return manifest


def run_gpu6_negative_controls() -> dict[str, bool]:
    """Execute self-contained fail-closed negative controls for all GPU-6 guards."""
    controls: dict[str, bool] = {}

    # 1. Fixed-constant pre-merger area shortcut (237,223.1 km^2, zero uncertainty) MUST be rejected
    try:
        assert_nondegenerate_premerger_posterior([RETIRED_C2_FIXED_A_INIT_KM2] * 200)
        controls["fixed_constant_premerger_rejected"] = False
    except ValueError as exc:
        controls["fixed_constant_premerger_rejected"] = "gw250114_degenerate_premerger_posterior" in str(exc)

    # 2. Mixed-clock LHO vs geocenter window MUST be rejected
    try:
        validate_same_clock_disjoint_window(
            SameClockDisjointWindow(
                inspiral_clock_frame="H1",
                ringdown_clock_frame="geocenter",
                inspiral_start_s=1420878139.8,
                inspiral_end_s=1420878141.220459,
                ringdown_start_s=1420878141.235932,
                ringdown_end_s=1420878141.835932,
                required_gap_s=0.010,
            )
        )
        controls["mixed_clock_frame_rejected"] = False
    except ValueError as exc:
        controls["mixed_clock_frame_rejected"] = "gw250114_mixed_clock_frame" in str(exc)

    # 3. Overlapping same-clock window (t_<=0M vs t_>=0M) MUST be rejected
    try:
        validate_same_clock_disjoint_window(make_gw250114_same_clock_window(t_lt_M=0.0, t_gt_Mf=0.0))
        controls["touching_or_overlapping_window_rejected"] = False
    except ValueError as exc:
        controls["touching_or_overlapping_window_rejected"] = (
            "gw250114_window_overlap_or_insufficient_gap" in str(exc)
        )

    # 4. Frame/unit mismatch (detector geom_msun2 vs source km2) MUST be rejected
    try:
        validate_common_area_frame_and_units(
            inspiral_frame="source_frame",
            ringdown_frame="detector_frame",
            inspiral_units="km2",
            ringdown_units="geom_msun2",
        )
        controls["frame_unit_mismatch_rejected"] = False
    except ValueError as exc:
        controls["frame_unit_mismatch_rejected"] = "gw250114_frame_or_unit_mismatch" in str(exc)

    # 5. Non-CC0 Zenodo 16877102 on physproof_cc0 MUST be rejected, and allow_pickle=True rejected
    try:
        validate_gw250114_spdx_surface("zenodo_16877102", target_surface="physproof_cc0")
        controls["non_cc0_surface_rejected"] = False
    except ValueError as exc:
        controls["non_cc0_surface_rejected"] = "gw250114_non_cc0_surface_violation" in str(exc)
    try:
        validate_gw250114_spdx_surface("zenodo_17018009", target_surface="forge_runtime", allow_pickle=True)
        controls["pickle_loading_rejected"] = False
    except ValueError as exc:
        controls["pickle_loading_rejected"] = "gw250114_pickle_forbidden" in str(exc)

    # 6. Exceeding epistemic grade ceiling E3.5 (e.g. claiming E4) MUST be rejected
    try:
        assert_epistemic_grade_ceiling("E4")
        controls["grade_ceiling_e4_rejected"] = False
    except ValueError as exc:
        controls["grade_ceiling_e4_rejected"] = "gw250114_grade_ceiling_exceeded" in str(exc)

    # 7. Weakening fixed decision-rule validity onset MUST be rejected
    try:
        validate_fixed_decision_rule(FixedDecisionRule(model_family="220", t0_valid_min_M=0.0))
        controls["weakened_decision_rule_onset_rejected"] = False
    except ValueError as exc:
        controls["weakened_decision_rule_onset_rejected"] = "gw250114_decision_rule_weakened" in str(exc)

    # 8. Invalid bootstrap configuration (too few replicates or negative seed) MUST be rejected
    try:
        validate_bootstrap_config(n_bootstrap=10, seed=DEFAULT_BOOTSTRAP_SEED)
        controls["invalid_bootstrap_replicates_rejected"] = False
    except ValueError as exc:
        controls["invalid_bootstrap_replicates_rejected"] = "gw250114_invalid_bootstrap_replicates" in str(exc)

    # 9. Zero-overlap BF MUST use smaller-sample scale min(N_i, N_f), NEVER pair count N_i * N_f
    bf_zero = compute_empirical_bf_grow(
        grow_pairs=200 * 100,
        n_init=200,
        n_final=100,
        p_prior_grow=FIXED_COMPOSITE_PRIOR_P_GROW,
    )
    prior_odds_ref = FIXED_COMPOSITE_PRIOR_P_GROW / (1.0 - FIXED_COMPOSITE_PRIOR_P_GROW)
    controls["no_overlap_bf_uses_smaller_sample_not_pairs"] = bool(
        bf_zero["no_overlap_in_samples"]
        and bf_zero["bf_bound_n_eff"] == 100
        and bf_zero["bf_grow"] <= (100.0 / prior_odds_ref) + 1e-3
    )

    # 10. Invalid mixture weights (not summing to 1.0) MUST be rejected
    try:
        _validate_weighted_components([[100.0 + i for i in range(60)], [200.0 + i for i in range(60)]], [0.6, 0.6])
        controls["invalid_mixture_weights_rejected"] = False
    except ValueError as exc:
        controls["invalid_mixture_weights_rejected"] = "gw250114_invalid_mixture_weights" in str(exc)

    return controls


# ---------------------------------------------------------------------------
# Optional-extra runtime loaders (`h5py` + `numpy` imported strictly lazily)
# ---------------------------------------------------------------------------

def _hash_file(path: Path) -> dict[str, Any]:
    hmd5 = hashlib.md5()
    h256 = hashlib.sha256()
    sz = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            hmd5.update(buf)
            h256.update(buf)
    return {"bytes": sz, "md5": hmd5.hexdigest(), "sha256": h256.hexdigest()}


def _compute_exact_pairwise_fast(
    a_init: Sequence[float],
    a_final: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    a_init_fixed_shortcut: float | None = None,
) -> dict[str, Any]:
    """Exact N_i x N_f pairwise evaluator using numpy searchsorted when available, else stdlib.

    Guaranteed mathematically identical to `compute_exact_pairwise_area_stats` (tested in unit suite).
    """
    try:
        import numpy as np  # optional runtime extra
    except ImportError:
        return compute_exact_pairwise_area_stats(
            a_init,
            a_final,
            p_prior_grow=p_prior_grow,
            a_init_fixed_shortcut=a_init_fixed_shortcut,
        )

    init_chk = assert_nondegenerate_premerger_posterior(a_init)
    n_f = len(a_final)
    if n_f < MIN_RINGDOWN_POSTERIOR_SAMPLES:
        raise ValueError(
            f"gw250114_insufficient_ringdown_samples: n={n_f} < min={MIN_RINGDOWN_POSTERIOR_SAMPLES}"
        )
    ai = np.sort(np.asarray(a_init, dtype=np.float64))
    af = np.sort(np.asarray(a_final, dtype=np.float64))
    if not (np.all(np.isfinite(af)) and np.all(af > 0.0)):
        raise ValueError("gw250114_invalid_area_samples: all post-merger areas must be finite positive")
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")

    n_i = int(ai.size)
    n_pairs = n_i * n_f
    mu_i = float(init_chk["mean"])
    std_i = float(init_chk["std"])
    mu_f = float(np.mean(af))
    var_f = float(np.var(af, ddof=0))
    std_f = math.sqrt(max(0.0, var_f))

    sigma_diff = math.sqrt(std_f * std_f + std_i * std_i)
    x_diff = (mu_f - mu_i) / sigma_diff if sigma_diff > 0.0 else 0.0

    inv_ai = 1.0 / ai
    mu_u = float(np.mean(inv_ai))
    var_u = float(np.var(inv_ai, ddof=0))
    mu_frac = mu_f * mu_u - 1.0
    var_frac = (var_f * var_u) + (var_f * mu_u * mu_u) + (mu_f * mu_f * var_u)
    std_frac = math.sqrt(max(0.0, var_frac))
    x_frac = mu_frac / std_frac if std_frac > 0.0 else 0.0

    grow_pairs = int(np.sum(np.searchsorted(ai, af, side="left")))
    p_grow = grow_pairs / float(n_pairs)
    violating_pairs = n_pairs - grow_pairs

    n_rd_below_max_pre = int(np.searchsorted(af, ai[-1], side="left"))
    n_rd_le_max_pre = int(np.searchsorted(af, ai[-1], side="right"))
    n_pre_above_min_rd = int(n_i - np.searchsorted(ai, af[0], side="right"))

    bf_info = compute_empirical_bf_grow(
        grow_pairs=grow_pairs,
        n_init=n_i,
        n_final=n_f,
        p_prior_grow=p_prior_grow,
    )
    z_tail = onesided_gaussian_sigma_from_prob(p_grow)

    def _ord_diff(rank_1based: int) -> float:
        lo = float(af[0] - ai[-1])
        hi = float(af[-1] - ai[0])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cnt = int(n_pairs - np.sum(np.searchsorted(ai, af - mid, side="left")))
            if cnt >= rank_1based:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def q_diff(q: float) -> float:
        pos = q * (n_pairs - 1)
        k_lo = int(math.floor(pos)) + 1
        k_hi = int(math.ceil(pos)) + 1
        v_lo = _ord_diff(k_lo)
        if k_hi == k_lo:
            return v_lo
        v_hi = _ord_diff(k_hi)
        frac = pos - math.floor(pos)
        return v_lo * (1.0 - frac) + v_hi * frac

    def _ord_frac(rank_1based: int) -> float:
        lo = float(af[0] / ai[-1] - 1.0)
        hi = float(af[-1] / ai[0] - 1.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mid <= -1.0:
                cnt = 0
            else:
                cnt = int(n_pairs - np.sum(np.searchsorted(ai, af / (1.0 + mid), side="left")))
            if cnt >= rank_1based:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def q_frac(q: float) -> float:
        pos = q * (n_pairs - 1)
        k_lo = int(math.floor(pos)) + 1
        k_hi = int(math.ceil(pos)) + 1
        v_lo = _ord_frac(k_lo)
        if k_hi == k_lo:
            return v_lo
        v_hi = _ord_frac(k_hi)
        frac = pos - math.floor(pos)
        return v_lo * (1.0 - frac) + v_hi * frac

    da_q05, da_q25, da_q50, da_q75, da_q95 = (q_diff(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))
    r_q05, r_q25, r_q50, r_q75, r_q95 = (q_frac(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))

    ai_q05, ai_q50, ai_q95 = (float(x) for x in np.percentile(ai, [5.0, 50.0, 95.0]))
    af_q05, af_q50, af_q95 = (float(x) for x in np.percentile(af, [5.0, 50.0, 95.0]))

    fixed_ref = float(a_init_fixed_shortcut) if a_init_fixed_shortcut is not None else ai_q50
    da_fixed_lo90 = af_q05 - fixed_ref
    da_fixed_med = af_q50 - fixed_ref
    da_fixed_hi90 = af_q95 - fixed_ref
    width_full = da_q95 - da_q05
    width_fixed = da_fixed_hi90 - da_fixed_lo90
    width_inflation = (width_full / width_fixed) if width_fixed > 0.0 else 1.0
    x_diff_fixed = ((mu_f - fixed_ref) / std_f) if std_f > 0.0 else 0.0
    p_grow_fixed = float(np.mean(af > fixed_ref))

    return {
        "n_init": n_i,
        "n_final": n_f,
        "n_exact_pairs": n_pairs,
        "a_init_mean": round(mu_i, 4),
        "a_init_std": round(std_i, 4),
        "a_init_median": round(ai_q50, 4),
        "a_init_max": round(float(ai[-1]), 4),
        "a_init_ci90": [round(ai_q05, 4), round(ai_q95, 4)],
        "a_final_mean": round(mu_f, 4),
        "a_final_std": round(std_f, 4),
        "a_final_median": round(af_q50, 4),
        "a_final_min": round(float(af[0]), 4),
        "a_final_ci90": [round(af_q05, 4), round(af_q95, 4)],
        "delta_a_mean": round(mu_f - mu_i, 4),
        "delta_a_std": round(sigma_diff, 4),
        "delta_a_median": round(da_q50, 4),
        "delta_a_ci50": [round(da_q25, 4), round(da_q75, 4)],
        "delta_a_ci90": [round(da_q05, 4), round(da_q95, 4)],
        "frac_delta_a_mean": round(mu_frac, 6),
        "frac_delta_a_std": round(std_frac, 6),
        "frac_delta_a_median": round(r_q50, 6),
        "frac_delta_a_ci50": [round(r_q25, 6), round(r_q75, 6)],
        "frac_delta_a_ci90": [round(r_q05, 6), round(r_q95, 6)],
        "p_grow_exact": round(p_grow, 8),
        "p_grow_gaussian_onesided_sigma": round(z_tail, 4) if z_tail is not None else None,
        "violating_pairs": int(violating_pairs),
        "n_ringdown_below_max_premerger": n_rd_below_max_pre,
        "n_ringdown_le_max_premerger": n_rd_le_max_pre,
        "n_premerger_above_min_ringdown": n_pre_above_min_rd,
        "x_diff_sigma": round(x_diff, 4),
        "x_frac_sigma": round(x_frac, 4),
        "p_prior_grow": round(p_prior_grow, 6),
        "bf_grow": bf_info["bf_grow"],
        "bf_is_lower_bound": bf_info["bf_is_lower_bound"],
        "no_overlap_in_samples": bf_info["no_overlap_in_samples"],
        "bf_bound_n_eff": bf_info["bf_bound_n_eff"],
        "bf_display": bf_info["bf_display"],
        "shortcut_comparison": {
            "a_init_fixed_ref": round(fixed_ref, 4),
            "delta_a_fixed_median": round(da_fixed_med, 4),
            "delta_a_fixed_ci90": [round(da_fixed_lo90, 4), round(da_fixed_hi90, 4)],
            "ci90_width_full": round(width_full, 4),
            "ci90_width_fixed": round(width_fixed, 4),
            "ci90_width_inflation_ratio": round(width_inflation, 4),
            "x_diff_fixed_shortcut_sigma": round(x_diff_fixed, 4),
            "p_grow_fixed_shortcut": round(p_grow_fixed, 8),
            "shortcut_false_positive_ci90_flip": bool(da_fixed_lo90 > 0.0 and da_q05 <= 0.0),
        },
    }


def _compute_pairwise_area_bootstrap_fast(
    a_init: Sequence[float],
    a_final: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Fixed-seed nonparametric bootstrap over BOTH posterior lists using NumPy prefix sums."""
    try:
        import numpy as np  # optional runtime extra
    except ImportError:
        return compute_pairwise_area_bootstrap(
            a_init,
            a_final,
            p_prior_grow=p_prior_grow,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    assert_nondegenerate_premerger_posterior(a_init)
    validate_bootstrap_config(n_bootstrap=n_bootstrap, seed=seed)
    ai = np.sort(np.asarray(a_init, dtype=np.float64))
    af = np.sort(np.asarray(a_final, dtype=np.float64))
    n_i = int(ai.size)
    n_f = int(af.size)
    if n_f < MIN_RINGDOWN_POSTERIOR_SAMPLES:
        raise ValueError(
            f"gw250114_insufficient_ringdown_samples: n={n_f} < min={MIN_RINGDOWN_POSTERIOR_SAMPLES}"
        )
    if not (np.all(np.isfinite(af)) and np.all(af > 0.0)):
        raise ValueError("gw250114_invalid_area_samples: all post-merger areas must be finite positive")
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")

    n_pairs = n_i * n_f
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)
    c_idx = np.searchsorted(ai, af, side="left")
    mu_i0 = float(np.mean(ai))
    mu_f0 = float(np.mean(af))
    ai_c = ai - mu_i0
    ai_c2 = ai_c * ai_c
    af_c = af - mu_f0
    af_c2 = af_c * af_c

    rng = np.random.default_rng(seed)
    p_boot = np.empty(n_bootstrap, dtype=np.float64)
    x_boot = np.empty(n_bootstrap, dtype=np.float64)
    bf_boot: list[float] = []
    n_no_overlap = 0

    prefix_i = np.empty(n_i + 1, dtype=np.int64)
    prefix_i[0] = 0
    for b in range(n_bootstrap):
        w_i = np.bincount(rng.integers(0, n_i, size=n_i), minlength=n_i).astype(np.int64, copy=False)
        w_f = np.bincount(rng.integers(0, n_f, size=n_f), minlength=n_f).astype(np.int64, copy=False)
        np.cumsum(w_i, out=prefix_i[1:])
        grow_b = int(np.sum(w_f * prefix_i[c_idx]))
        p_b = grow_b / float(n_pairs)
        p_boot[b] = p_b

        dm_i = float(np.sum(w_i * ai_c)) / float(n_i)
        var_i = max(0.0, float(np.sum(w_i * ai_c2)) / float(n_i) - dm_i * dm_i)
        dm_f = float(np.sum(w_f * af_c)) / float(n_f)
        var_f = max(0.0, float(np.sum(w_f * af_c2)) / float(n_f) - dm_f * dm_f)
        sig_b = math.sqrt(var_f + var_i)
        x_boot[b] = ((mu_f0 + dm_f) - (mu_i0 + dm_i)) / sig_b if sig_b > 0.0 else 0.0

        if grow_b == n_pairs:
            bf_boot.append(math.inf)
            n_no_overlap += 1
        elif grow_b == 0:
            bf_boot.append(0.0)
        else:
            bf_boot.append((p_b / (1.0 - p_b)) / prior_odds)

    p_sorted = [float(v) for v in np.sort(p_boot)]
    x_sorted = [float(v) for v in np.sort(x_boot)]
    bf_boot.sort()

    bf_q025 = _bootstrap_bf_quantile(bf_boot, 0.025)
    bf_q05 = _bootstrap_bf_quantile(bf_boot, 0.05)
    bf_q50 = _bootstrap_bf_quantile(bf_boot, 0.50)
    bf_q95 = _bootstrap_bf_quantile(bf_boot, 0.95)
    bf_q975 = _bootstrap_bf_quantile(bf_boot, 0.975)
    n_eff = min(n_i, n_f)

    return {
        "method": "independent_nonparametric_bootstrap_both_lists",
        "rng_backend": "numpy_pcg64",
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_init": n_i,
        "n_final": n_f,
        "p_grow_ci90": [round(_sorted_quantile(p_sorted, 0.05), 8), round(_sorted_quantile(p_sorted, 0.95), 8)],
        "p_grow_ci95": [round(_sorted_quantile(p_sorted, 0.025), 8), round(_sorted_quantile(p_sorted, 0.975), 8)],
        "p_grow_boot_std": round(float(np.std(p_boot, ddof=0)), 8),
        "x_diff_ci90": [round(_sorted_quantile(x_sorted, 0.05), 4), round(_sorted_quantile(x_sorted, 0.95), 4)],
        "x_diff_ci95": [round(_sorted_quantile(x_sorted, 0.025), 4), round(_sorted_quantile(x_sorted, 0.975), 4)],
        "x_diff_boot_std": round(float(np.std(x_boot, ddof=0)), 4),
        "bf_grow_median": bf_q50,
        "bf_grow_ci90": [bf_q05, bf_q95],
        "bf_grow_ci95": [bf_q025, bf_q975],
        "bf_ci90_lo_no_overlap": bf_q05 is None,
        "bf_ci90_hi_no_overlap": bf_q95 is None,
        "bf_ci95_lo_no_overlap": bf_q025 is None,
        "bf_ci95_hi_no_overlap": bf_q975 is None,
        "n_no_overlap_replicates": int(n_no_overlap),
        "frac_no_overlap_replicates": round(n_no_overlap / float(n_bootstrap), 6),
        "bf_smaller_sample_lower_bound": round(float(n_eff) / prior_odds, 4),
        "bf_smaller_sample_n_eff": int(n_eff),
    }


def _compute_weighted_mixture_area_stats_fast(
    a_init: Sequence[float],
    components: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    a_init_fixed_shortcut: float | None = None,
) -> dict[str, Any]:
    """Fast NumPy implementation of exact weighted-mixture statistics without draw duplication."""
    try:
        import numpy as np  # optional runtime extra
    except ImportError:
        return compute_weighted_mixture_area_stats(
            a_init,
            components,
            weights,
            p_prior_grow=p_prior_grow,
            a_init_fixed_shortcut=a_init_fixed_shortcut,
        )

    init_chk = assert_nondegenerate_premerger_posterior(a_init)
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")
    sorted_comps_py, w_list = _validate_weighted_components(components, weights)
    ai = np.sort(np.asarray(a_init, dtype=np.float64))
    comps = [np.asarray(c, dtype=np.float64) for c in sorted_comps_py]
    n_i = int(ai.size)
    comp_sizes = [int(c.size) for c in comps]
    n_distinct_f = sum(comp_sizes)
    n_distinct_pairs = n_i * n_distinct_f

    mu_i = float(init_chk["mean"])
    std_i = float(init_chk["std"])
    mu_f = sum(w * float(np.mean(c)) for w, c in zip(w_list, comps))
    var_f = max(0.0, sum(w * float(np.mean((c - mu_f) ** 2)) for w, c in zip(w_list, comps)))
    std_f = math.sqrt(var_f)

    sigma_diff = math.sqrt(std_f * std_f + std_i * std_i)
    x_diff = (mu_f - mu_i) / sigma_diff if sigma_diff > 0.0 else 0.0

    inv_ai = 1.0 / ai
    mu_u = float(np.mean(inv_ai))
    var_u = float(np.var(inv_ai, ddof=0))
    mu_frac = mu_f * mu_u - 1.0
    var_frac = (var_f * var_u) + (var_f * mu_u * mu_u) + (mu_f * mu_f * var_u)
    std_frac = math.sqrt(max(0.0, var_frac))
    x_frac = mu_frac / std_frac if std_frac > 0.0 else 0.0

    p_grow = 0.0
    violating_distinct = 0
    grow_distinct = 0
    per_comp_below_max_pre: list[int] = []
    per_comp_le_max_pre: list[int] = []
    for w, c in zip(w_list, comps):
        gp = int(np.sum(np.searchsorted(ai, c, side="left")))
        np_c = n_i * int(c.size)
        p_grow += w * (gp / float(np_c))
        grow_distinct += gp
        violating_distinct += np_c - gp
        per_comp_below_max_pre.append(int(np.searchsorted(c, ai[-1], side="left")))
        per_comp_le_max_pre.append(int(np.searchsorted(c, ai[-1], side="right")))

    min_af_all = min(float(c[0]) for c in comps)
    max_af_all = max(float(c[-1]) for c in comps)
    n_pre_above_min_rd = int(n_i - np.searchsorted(ai, min_af_all, side="right"))

    kish_n_eff_f = 1.0 / sum((w * w) / float(sz) for w, sz in zip(w_list, comp_sizes))
    n_eff_mix = min(n_i, max(1, int(math.floor(kish_n_eff_f))))
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)
    if violating_distinct == 0:
        bf_lower = float(n_eff_mix) / prior_odds
        bf_grow = round(bf_lower, 4)
        bf_is_lower_bound = True
        no_overlap = True
        bf_bound_n_eff: int | None = int(n_eff_mix)
        bf_display = f"no overlap in the samples (>{bf_lower:.0f} at n_eff={n_eff_mix})"
    elif grow_distinct == 0:
        bf_grow = 0.0
        bf_is_lower_bound = False
        no_overlap = False
        bf_bound_n_eff = None
        bf_display = "0.0"
    else:
        bf_val = (p_grow / (1.0 - p_grow)) / prior_odds
        bf_grow = round(bf_val, 4)
        bf_is_lower_bound = False
        no_overlap = False
        bf_bound_n_eff = None
        bf_display = f"{bf_val:.1f}"

    z_tail = onesided_gaussian_sigma_from_prob(p_grow)

    def _mix_q_diff(q: float) -> float:
        lo = min_af_all - float(ai[-1])
        hi = max_af_all - float(ai[0])
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            cdf = sum(
                w * (float(n_i * c.size - np.sum(np.searchsorted(ai, c - mid, side="left"))) / float(n_i * c.size))
                for w, c in zip(w_list, comps)
            )
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _mix_q_frac(q: float) -> float:
        lo = (min_af_all / float(ai[-1])) - 1.0
        hi = (max_af_all / float(ai[0])) - 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if mid <= -1.0:
                cdf = 0.0
            else:
                cdf = sum(
                    w * (float(n_i * c.size - np.sum(np.searchsorted(ai, c / (1.0 + mid), side="left"))) / float(n_i * c.size))
                    for w, c in zip(w_list, comps)
                )
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _mix_q_af(q: float) -> float:
        lo, hi = min_af_all, max_af_all
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            cdf = sum(w * (float(np.searchsorted(c, mid, side="right")) / float(c.size)) for w, c in zip(w_list, comps))
            if cdf >= q:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    da_q05, da_q25, da_q50, da_q75, da_q95 = (_mix_q_diff(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))
    r_q05, r_q25, r_q50, r_q75, r_q95 = (_mix_q_frac(q) for q in (0.05, 0.25, 0.50, 0.75, 0.95))
    af_q05, af_q50, af_q95 = (_mix_q_af(q) for q in (0.05, 0.50, 0.95))
    ai_q05, ai_q50, ai_q95 = (float(x) for x in np.percentile(ai, [5.0, 50.0, 95.0]))

    fixed_ref = float(a_init_fixed_shortcut) if a_init_fixed_shortcut is not None else ai_q50
    da_fixed_lo90 = af_q05 - fixed_ref
    da_fixed_med = af_q50 - fixed_ref
    da_fixed_hi90 = af_q95 - fixed_ref
    width_full = da_q95 - da_q05
    width_fixed = da_fixed_hi90 - da_fixed_lo90
    width_inflation = (width_full / width_fixed) if width_fixed > 0.0 else 1.0
    x_diff_fixed = ((mu_f - fixed_ref) / std_f) if std_f > 0.0 else 0.0
    p_grow_fixed = sum(w * float(np.mean(c > fixed_ref)) for w, c in zip(w_list, comps))

    return {
        "n_init": n_i,
        "n_final": n_distinct_f,
        "n_exact_pairs": n_distinct_pairs,
        "mixture_component_sizes": comp_sizes,
        "mixture_component_weights": [round(w, 6) for w in w_list],
        "mixture_kish_n_eff_final": round(kish_n_eff_f, 2),
        "a_init_mean": round(mu_i, 4),
        "a_init_std": round(std_i, 4),
        "a_init_median": round(ai_q50, 4),
        "a_init_max": round(float(ai[-1]), 4),
        "a_init_ci90": [round(ai_q05, 4), round(ai_q95, 4)],
        "a_final_mean": round(mu_f, 4),
        "a_final_std": round(std_f, 4),
        "a_final_median": round(af_q50, 4),
        "a_final_min": round(min_af_all, 4),
        "a_final_ci90": [round(af_q05, 4), round(af_q95, 4)],
        "delta_a_mean": round(mu_f - mu_i, 4),
        "delta_a_std": round(sigma_diff, 4),
        "delta_a_median": round(da_q50, 4),
        "delta_a_ci50": [round(da_q25, 4), round(da_q75, 4)],
        "delta_a_ci90": [round(da_q05, 4), round(da_q95, 4)],
        "frac_delta_a_mean": round(mu_frac, 6),
        "frac_delta_a_std": round(std_frac, 6),
        "frac_delta_a_median": round(r_q50, 6),
        "frac_delta_a_ci50": [round(r_q25, 6), round(r_q75, 6)],
        "frac_delta_a_ci90": [round(r_q05, 6), round(r_q95, 6)],
        "p_grow_exact": round(p_grow, 8),
        "p_grow_gaussian_onesided_sigma": round(z_tail, 4) if z_tail is not None else None,
        "violating_pairs_distinct": int(violating_distinct),
        "n_ringdown_below_max_premerger": int(sum(per_comp_below_max_pre)),
        "n_ringdown_below_max_premerger_per_component": per_comp_below_max_pre,
        "n_ringdown_le_max_premerger": int(sum(per_comp_le_max_pre)),
        "n_premerger_above_min_ringdown": n_pre_above_min_rd,
        "x_diff_sigma": round(x_diff, 4),
        "x_frac_sigma": round(x_frac, 4),
        "p_prior_grow": round(p_prior_grow, 6),
        "bf_grow": bf_grow,
        "bf_is_lower_bound": bf_is_lower_bound,
        "no_overlap_in_samples": no_overlap,
        "bf_bound_n_eff": bf_bound_n_eff,
        "bf_display": bf_display,
        "shortcut_comparison": {
            "a_init_fixed_ref": round(fixed_ref, 4),
            "delta_a_fixed_median": round(da_fixed_med, 4),
            "delta_a_fixed_ci90": [round(da_fixed_lo90, 4), round(da_fixed_hi90, 4)],
            "ci90_width_full": round(width_full, 4),
            "ci90_width_fixed": round(width_fixed, 4),
            "ci90_width_inflation_ratio": round(width_inflation, 4),
            "x_diff_fixed_shortcut_sigma": round(x_diff_fixed, 4),
            "p_grow_fixed_shortcut": round(p_grow_fixed, 8),
            "shortcut_false_positive_ci90_flip": bool(da_fixed_lo90 > 0.0 and da_q05 <= 0.0),
        },
    }


def _compute_weighted_mixture_bootstrap_fast(
    a_init: Sequence[float],
    components: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    p_prior_grow: float = FIXED_COMPOSITE_PRIOR_P_GROW,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Stratified NumPy bootstrap over `a_init` and each component at its true draw count."""
    try:
        import numpy as np  # optional runtime extra
    except ImportError:
        return compute_weighted_mixture_bootstrap(
            a_init,
            components,
            weights,
            p_prior_grow=p_prior_grow,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    assert_nondegenerate_premerger_posterior(a_init)
    validate_bootstrap_config(n_bootstrap=n_bootstrap, seed=seed)
    if not (0.0 < p_prior_grow < 1.0):
        raise ValueError(f"gw250114_invalid_prior_prob: p_prior_grow={p_prior_grow}")
    sorted_comps_py, w_list = _validate_weighted_components(components, weights)
    ai = np.sort(np.asarray(a_init, dtype=np.float64))
    comps = [np.asarray(c, dtype=np.float64) for c in sorted_comps_py]
    n_i = int(ai.size)
    comp_sizes = [int(c.size) for c in comps]
    prior_odds = p_prior_grow / (1.0 - p_prior_grow)

    mu_i0 = float(np.mean(ai))
    ai_c = ai - mu_i0
    ai_c2 = ai_c * ai_c
    mu_ref = sum(w * float(np.mean(c)) for w, c in zip(w_list, comps))
    comp_c = [c - mu_ref for c in comps]
    comp_c2 = [dc * dc for dc in comp_c]
    comp_c_idx = [np.searchsorted(ai, c, side="left") for c in comps]

    rng = np.random.default_rng(seed)
    p_boot = np.empty(n_bootstrap, dtype=np.float64)
    x_boot = np.empty(n_bootstrap, dtype=np.float64)
    bf_boot: list[float] = []
    n_no_overlap = 0

    prefix_i = np.empty(n_i + 1, dtype=np.int64)
    prefix_i[0] = 0
    for b in range(n_bootstrap):
        w_i = np.bincount(rng.integers(0, n_i, size=n_i), minlength=n_i).astype(np.int64, copy=False)
        np.cumsum(w_i, out=prefix_i[1:])

        p_b = 0.0
        dm_f = 0.0
        m2_f = 0.0
        all_grow = True
        none_grow = True
        for w, sz, dc, dc2, cidx in zip(w_list, comp_sizes, comp_c, comp_c2, comp_c_idx):
            w_m = np.bincount(rng.integers(0, sz, size=sz), minlength=sz).astype(np.int64, copy=False)
            gp = int(np.sum(w_m * prefix_i[cidx]))
            np_c = n_i * sz
            if gp < np_c:
                all_grow = False
            if gp > 0:
                none_grow = False
            p_b += w * (gp / float(np_c))
            dm_f += w * (float(np.sum(w_m * dc)) / float(sz))
            m2_f += w * (float(np.sum(w_m * dc2)) / float(sz))

        p_boot[b] = p_b
        dm_i = float(np.sum(w_i * ai_c)) / float(n_i)
        var_i = max(0.0, float(np.sum(w_i * ai_c2)) / float(n_i) - dm_i * dm_i)
        var_f = max(0.0, m2_f - dm_f * dm_f)
        sig_b = math.sqrt(var_f + var_i)
        x_boot[b] = ((mu_ref + dm_f) - (mu_i0 + dm_i)) / sig_b if sig_b > 0.0 else 0.0

        if all_grow:
            bf_boot.append(math.inf)
            n_no_overlap += 1
        elif none_grow:
            bf_boot.append(0.0)
        else:
            bf_boot.append((p_b / (1.0 - p_b)) / prior_odds)

    p_sorted = [float(v) for v in np.sort(p_boot)]
    x_sorted = [float(v) for v in np.sort(x_boot)]
    bf_boot.sort()

    bf_q025 = _bootstrap_bf_quantile(bf_boot, 0.025)
    bf_q05 = _bootstrap_bf_quantile(bf_boot, 0.05)
    bf_q50 = _bootstrap_bf_quantile(bf_boot, 0.50)
    bf_q95 = _bootstrap_bf_quantile(bf_boot, 0.95)
    bf_q975 = _bootstrap_bf_quantile(bf_boot, 0.975)
    kish_n_eff_f = 1.0 / sum((w * w) / float(sz) for w, sz in zip(w_list, comp_sizes))
    n_eff = min(n_i, max(1, int(math.floor(kish_n_eff_f))))

    return {
        "method": "stratified_nonparametric_bootstrap_weighted_mixture",
        "rng_backend": "numpy_pcg64",
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_init": n_i,
        "component_sizes": comp_sizes,
        "component_weights": [round(w, 6) for w in w_list],
        "p_grow_ci90": [round(_sorted_quantile(p_sorted, 0.05), 8), round(_sorted_quantile(p_sorted, 0.95), 8)],
        "p_grow_ci95": [round(_sorted_quantile(p_sorted, 0.025), 8), round(_sorted_quantile(p_sorted, 0.975), 8)],
        "p_grow_boot_std": round(float(np.std(p_boot, ddof=0)), 8),
        "x_diff_ci90": [round(_sorted_quantile(x_sorted, 0.05), 4), round(_sorted_quantile(x_sorted, 0.95), 4)],
        "x_diff_ci95": [round(_sorted_quantile(x_sorted, 0.025), 4), round(_sorted_quantile(x_sorted, 0.975), 4)],
        "x_diff_boot_std": round(float(np.std(x_boot, ddof=0)), 4),
        "bf_grow_median": bf_q50,
        "bf_grow_ci90": [bf_q05, bf_q95],
        "bf_grow_ci95": [bf_q025, bf_q975],
        "bf_ci90_lo_no_overlap": bf_q05 is None,
        "bf_ci90_hi_no_overlap": bf_q95 is None,
        "bf_ci95_lo_no_overlap": bf_q025 is None,
        "bf_ci95_hi_no_overlap": bf_q975 is None,
        "n_no_overlap_replicates": int(n_no_overlap),
        "frac_no_overlap_replicates": round(n_no_overlap / float(n_bootstrap), 6),
        "bf_smaller_sample_lower_bound": round(float(n_eff) / prior_odds, 4),
        "bf_smaller_sample_n_eff": int(n_eff),
    }


def run_gw250114_full_sweep(
    *,
    z16877102_dir: Path,
    z16877102_tar: Path | None = None,
    z17018009_dir: Path | None = None,
    z17018009_tar: Path | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the complete GW250114 disjoint-area sweep across Zenodo 16877102 & 17018009.

    Decision rule fixed in code; linear-QNM start times taken from arXiv:2509.08054 & 2509.08099.
    Requires optional `h5py` + `numpy`. Never unpickles any file (`allow_pickle=False`).
    Returns `(receipt, attribution_manifest)` with zero PII and zero raw data.
    """
    import h5py  # optional runtime extra
    import numpy as np  # optional runtime extra

    t0_wall = time.monotonic()
    validate_bootstrap_config(n_bootstrap=n_bootstrap, seed=bootstrap_seed)
    validate_gw250114_spdx_surface("zenodo_16877102", target_surface="forge_runtime", allow_pickle=False)
    validate_gw250114_spdx_surface("zenodo_17018009", target_surface="forge_runtime", allow_pickle=False)

    neg_controls = run_gpu6_negative_controls()
    if not all(neg_controls.values()):
        failed = sorted(k for k, v in neg_controls.items() if not v)
        raise ValueError(f"gw250114_negative_control_failed: {failed}")

    checksums: dict[str, dict[str, Any]] = {}
    if z16877102_tar is not None and z16877102_tar.is_file():
        h168 = _hash_file(z16877102_tar)
        exp_md5 = GW250114_ARCHIVES["zenodo_16877102"]["expected_md5"]
        if h168["md5"] != exp_md5:
            raise ValueError(f"gw250114_md5_mismatch: zenodo_16877102 {h168['md5']} != {exp_md5}")
        checksums["zenodo_16877102"] = h168
    if z17018009_tar is not None and z17018009_tar.is_file():
        h170 = _hash_file(z17018009_tar)
        exp_md5 = GW250114_ARCHIVES["zenodo_17018009"]["expected_md5"]
        if h170["md5"] != exp_md5:
            raise ValueError(f"gw250114_md5_mismatch: zenodo_17018009 {h170['md5']} != {exp_md5}")
        checksums["zenodo_17018009"] = h170
    # Include verified GWOSC CC0 strain provenance from C2_ATTRIBUTION.json
    checksums["gw250114_gwosc_strain"] = {
        "bytes": 81_639_827,
        "md5": "",
        "sha256": "0d5b4d04cbba860ec368cc18f907a921d47ba4599b2f61d5f2dad011319ea4c6",
    }

    data_168 = z16877102_dir / "data"
    if not data_168.is_dir():
        raise FileNotFoundError(f"Missing Zenodo 16877102 data directory under {z16877102_dir.name}")

    def kerr_geom_np(m: Any, chi: Any) -> Any:
        return 8.0 * np.pi * (m ** 2) * (1.0 + np.sqrt(np.maximum(0.0, 1.0 - chi ** 2)))

    # 1. Load composite prior density (data/area_change_prior.dat)
    pr_arr = np.loadtxt(data_168 / "area_change_prior.dat", dtype=np.float64)
    pr_x, pr_y = pr_arr[0], pr_arr[1]
    p_prior_live = float(np.trapezoid(pr_y[pr_x > 0.0], pr_x[pr_x > 0.0]) / np.trapezoid(pr_y, pr_x))

    # 2. Load 16 time-domain truncated pre-merger TDInf ensembles & cross-check pre_-40M_with_lnL_cut.dat
    insp_by_t_M: dict[float, Any] = {}
    insp_snr_med: dict[float, float] = {}
    with h5py.File(data_168 / "area_law_inspiral_data.hdf5", "r") as f:
        times_arr = f["times"][:]
        for idx, t_val in enumerate(times_arr):
            t_f = float(t_val)
            insp_by_t_M[t_f] = np.asarray(f[f"area_insp_{idx}"][:], dtype=np.float64)
            insp_snr_med[t_f] = float(np.median(f[f"SNRs_{idx}"][:]))

    p40_lines = (data_168 / "pre_-40M_with_lnL_cut.dat").read_text(encoding="utf-8").splitlines()
    p40_hdr = p40_lines[0].lstrip("#").split()
    p40_arr = np.loadtxt(p40_lines[1:], dtype=np.float64)
    p40_idx = {h: i for i, h in enumerate(p40_hdr)}
    a_init_40_from_mchi = kerr_geom_np(p40_arr[:, p40_idx["mass_1"]], p40_arr[:, p40_idx["spin1_magnitude"]]) + \
        kerr_geom_np(p40_arr[:, p40_idx["mass_2"]], p40_arr[:, p40_idx["spin2_magnitude"]])
    a_init_40_h5 = insp_by_t_M[-40.0]
    pre40_parity_rel = float(np.max(np.abs(a_init_40_from_mchi - a_init_40_h5) / a_init_40_h5))
    if pre40_parity_rel > 1e-12:
        raise ValueError(f"gw250114_pre40_kerr_parity_failed: rel_diff={pre40_parity_rel:.3e}")

    # Auxiliary redshift distribution (strictly for km^2 display scaling & redshift-sensitivity check!)
    z_ref = float(GW250114_REFERENCE_CLOCK["ref_redshift_median_aux"])
    z_samples_aux = None
    bilby_h5 = data_168 / "bilby-NRSur7dq4_prod_data0_1420878141-222656_analysis_H1L1_merge_result.hdf5"
    if bilby_h5.is_file():
        with h5py.File(bilby_h5, "r") as bf:
            if "posterior" in bf and "redshift" in bf["posterior"]:
                z_samples_aux = np.asarray(bf["posterior"]["redshift"][:], dtype=np.float64)
                z_ref = float(np.median(z_samples_aux))
    km2_scale = geom_det_to_source_km2_scale(z_ref)
    retired_c2_geom_equiv = RETIRED_C2_FIXED_A_INIT_KM2 / km2_scale

    # Decision rule fixed in code; linear-QNM start times taken from arXiv:2509.08054 & 2509.08099
    rule_220 = FixedDecisionRule(
        model_family="220",
        t0_valid_min_M=MODEL_VALIDITY_ONSET_M["220"],
        p_prior_grow=p_prior_live,
    )
    rule_220_221 = FixedDecisionRule(
        model_family="220+221",
        t0_valid_min_M=MODEL_VALIDITY_ONSET_M["220+221"],
        p_prior_grow=p_prior_live,
    )
    rule_pyring = FixedDecisionRule(
        model_family="pyring_220",
        t0_valid_min_M=MODEL_VALIDITY_ONSET_M["pyring_220"],
        p_prior_grow=p_prior_live,
    )

    def _aux_km2_block(stats: dict[str, Any]) -> dict[str, Any]:
        sc = stats["shortcut_comparison"]
        return {
            "a_init_median_km2": round(stats["a_init_median"] * km2_scale, 2),
            "a_init_std_km2": round(stats["a_init_std"] * km2_scale, 2),
            "a_init_ci90_km2": [
                round(stats["a_init_ci90"][0] * km2_scale, 2),
                round(stats["a_init_ci90"][1] * km2_scale, 2),
            ],
            "a_final_median_km2": round(stats["a_final_median"] * km2_scale, 2),
            "a_final_ci90_km2": [
                round(stats["a_final_ci90"][0] * km2_scale, 2),
                round(stats["a_final_ci90"][1] * km2_scale, 2),
            ],
            "delta_a_median_km2": round(stats["delta_a_median"] * km2_scale, 2),
            "delta_a_ci90_km2": [
                round(stats["delta_a_ci90"][0] * km2_scale, 2),
                round(stats["delta_a_ci90"][1] * km2_scale, 2),
            ],
            "delta_a_fixed_shortcut_ci90_km2": [
                round(sc["delta_a_fixed_ci90"][0] * km2_scale, 2),
                round(sc["delta_a_fixed_ci90"][1] * km2_scale, 2),
            ],
        }

    def eval_row(
        *,
        source: str,
        model: str,
        t_lt_M: float,
        t_gt_Mf: float,
        a_init_arr: Any,
        a_final_arr: Any,
        rule: FixedDecisionRule,
        mf_med: float | None = None,
        cf_med: float | None = None,
        ringdown_duration_s: float = 0.6,
        ringdown_mode: str = "ringdown_postmerger_qnm",
    ) -> dict[str, Any]:
        win = make_gw250114_same_clock_window(
            t_lt_M=t_lt_M,
            t_gt_Mf=t_gt_Mf,
            clock_frame="geocenter",
            ringdown_duration_s=ringdown_duration_s,
            ringdown_mode=ringdown_mode,
        )
        # Flag touching windows (t_lt=0, t_gt=0) transparently instead of crashing full sweep
        if win.inspiral_end_s >= win.ringdown_start_s:
            win_cert: dict[str, Any] = {
                "disjoint_verified": False,
                "verification_scope": "declared_code_config_only_not_raw_file_timestamps",
                "clock_frame": "geocenter",
                "actual_gap_ms": round((win.ringdown_start_s - win.inspiral_end_s) * 1000.0, 4),
                "warning": "touching_or_overlapping_excluded_from_disjoint_claims",
            }
        else:
            win_cert = validate_same_clock_disjoint_window(win)

        stats = _compute_exact_pairwise_fast(
            a_init_arr,
            a_final_arr,
            p_prior_grow=rule.p_prior_grow,
            a_init_fixed_shortcut=retired_c2_geom_equiv,
        )
        boot = _compute_pairwise_area_bootstrap_fast(
            a_init_arr,
            a_final_arr,
            p_prior_grow=rule.p_prior_grow,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        decision = classify_area_growth_verdict(stats, t0_M=t_gt_Mf, rule=rule)
        row: dict[str, Any] = {
            "source": source,
            "model_family": model,
            "t_lt_M": t_lt_M,
            "t_gt_Mf": t_gt_Mf,
            "disjoint_window": win_cert,
            "decision": decision,
            "mf_det_median_msun": round(mf_med, 4) if mf_med is not None else None,
            "mf_src_median_msun": round(mf_med / (1.0 + z_ref), 4) if mf_med is not None else None,
            "chif_median": round(cf_med, 5) if cf_med is not None else None,
            "stats_geom_det": stats,
            "bootstrap": boot,
            "aux_source_km2": _aux_km2_block(stats),
        }
        return row

    # 3. Sweep A: Zenodo 16877102 full ringdown_areas/ (220 and 220+221, 6M..20M) + early 4-6M (220+221)
    rd_dir = data_168 / "ringdown_areas"
    sweep_168_220: list[dict[str, Any]] = []
    sweep_168_220_221: list[dict[str, Any]] = []
    rd_168_cache: dict[tuple[str, float], Any] = {}
    pat_rd = re.compile(r"^(220\+221|220)_([0-9]+(?:\.[0-9]+)?)M_final_mass_spin_area\.hdf5$")

    parsed_files: list[tuple[str, float, Path]] = []
    for p in sorted(rd_dir.glob("*.hdf5")):
        m = pat_rd.match(p.name)
        if m:
            parsed_files.append((m.group(1), float(m.group(2)), p))
    parsed_files.sort(key=lambda x: (x[0], x[1]))

    # Also parse early 4M..5.5M (220+221) from 220+221_4-6M@0.5M_samples.hdf5
    early_46 = data_168 / "220+221_4-6M@0.5M_samples.hdf5"
    if early_46.is_file():
        with h5py.File(early_46, "r") as ef:
            ecols = [c.decode() for c in ef["samples/axis0"][:]]
            evals = ef["samples/block0_values"][:]
            im, ic, ir = ecols.index("m"), ecols.index("chi"), ecols.index("run")
            t_peak_geo = float(GW250114_REFERENCE_CLOCK["t_peak_geocenter_s"])
            t_mf = float(GW250114_REFERENCE_CLOCK["t_Mf_s"])
            for r_val in sorted(np.unique(evals[:, ir])):
                t0_est = round((float(r_val) - t_peak_geo) / t_mf * 2.0) / 2.0
                if t0_est < 6.0:
                    mask = evals[:, ir] == r_val
                    mf_e = evals[mask, im]
                    cf_e = evals[mask, ic]
                    af_e = kerr_geom_np(mf_e, cf_e)
                    sweep_168_220_221.append(
                        eval_row(
                            source="zenodo_16877102/220+221_4-6M@0.5M_samples.hdf5",
                            model="220+221",
                            t_lt_M=-40.0,
                            t_gt_Mf=t0_est,
                            a_init_arr=a_init_40_h5,
                            a_final_arr=af_e,
                            rule=rule_220_221,
                            mf_med=float(np.median(mf_e)),
                            cf_med=float(np.median(cf_e)),
                        )
                    )

    for model, t_gt, p in parsed_files:
        with h5py.File(p, "r") as f:
            mf = np.asarray(f["M_f"][:], dtype=np.float64)
            cf = np.asarray(f["chi_f"][:], dtype=np.float64)
            af = np.asarray(f["Area_f"][:], dtype=np.float64)
            rel_err = float(np.max(np.abs(kerr_geom_np(mf, cf) - af) / af))
            if rel_err > 1e-12:
                raise ValueError(f"gw250114_ringdown_kerr_parity_failed: {p.name} rel_diff={rel_err:.3e}")
        rd_168_cache[(model, t_gt)] = af
        row = eval_row(
            source=f"zenodo_16877102/ringdown_areas/{p.name}",
            model=model,
            t_lt_M=-40.0,
            t_gt_Mf=t_gt,
            a_init_arr=a_init_40_h5,
            a_final_arr=af,
            rule=rule_220 if model == "220" else rule_220_221,
            mf_med=float(np.median(mf)),
            cf_med=float(np.median(cf)),
        )
        if model == "220":
            sweep_168_220.append(row)
        else:
            sweep_168_220_221.append(row)

    # 4. Sweep B: Cross-pipeline pyRing (2,2,0) & combined ringdown(10.5M) + pyRing(10M reweighted)
    sweep_168_pyring: list[dict[str, Any]] = []
    pyring_specs = [
        ("remnant_area_pyring_8M.npy", 8.0, "pyring_220_8M"),
        ("remnant_area_pyring_9M.npy", 9.0, "pyring_220_9M"),
        ("remnant_area_pyring_10M.npy", 10.0, "pyring_220_10M"),
        ("remnant_area_pyring.npy", 10.0, "pyring_220_default_10M"),
        ("remnant_area_pyring_reweighted.npy", 10.0, "pyring_220_reweighted_flat_A_eps_10M"),
    ]
    pyring_rew_arr = None
    for fname, t_gt, label in pyring_specs:
        fp = data_168 / fname
        if fp.is_file():
            af_p = np.asarray(np.load(fp, allow_pickle=False), dtype=np.float64)
            if "reweighted" in fname:
                pyring_rew_arr = af_p
            row = eval_row(
                source=f"zenodo_16877102/{fname}",
                model="pyring_220",
                t_lt_M=-40.0,
                t_gt_Mf=t_gt,
                a_init_arr=a_init_40_h5,
                a_final_arr=af_p,
                rule=rule_pyring,
                ringdown_duration_s=0.2,
                ringdown_mode="pyring_postmerger_qnm",
            )
            row["label"] = label
            sweep_168_pyring.append(row)

    # Combined 2509.08054 Fig. 5 comparison: report BOTH
    # (a) 50/50 equal-pipeline weighted mixture (4,000 ringdown + 2,000 pyRing weighted 0.5/0.5;
    #     same point estimates as duplicating the 2,000 pyRing draws, while preserving 49.05M
    #     distinct pairs and stratified bootstrap at true [4000, 2000] sample sizes), AND
    # (b) unweighted 6,000-draw pool (4,000 ringdown + 2,000 pyRing concatenated once: 2/3 vs 1/3).
    combined_50_50_weighted = None
    combined_unweighted_6000 = None
    if ("220", 10.5) in rd_168_cache and pyring_rew_arr is not None:
        rd_105 = rd_168_cache[("220", 10.5)]
        win_comb = make_gw250114_same_clock_window(
            t_lt_M=-40.0,
            t_gt_Mf=10.5,
            clock_frame="geocenter",
            ringdown_duration_s=0.6,
            ringdown_mode="ringdown_plus_pyring_postmerger_qnm",
        )
        win_comb_cert = validate_same_clock_disjoint_window(win_comb)
        mix_stats = _compute_weighted_mixture_area_stats_fast(
            a_init_40_h5,
            [rd_105, pyring_rew_arr],
            [0.5, 0.5],
            p_prior_grow=rule_220.p_prior_grow,
            a_init_fixed_shortcut=retired_c2_geom_equiv,
        )
        mix_boot = _compute_weighted_mixture_bootstrap_fast(
            a_init_40_h5,
            [rd_105, pyring_rew_arr],
            [0.5, 0.5],
            p_prior_grow=rule_220.p_prior_grow,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        combined_50_50_weighted = {
            "source": "zenodo_16877102/ringdown_10.5M_4000_plus_pyring_10M_rew_2000_50_50_weighted",
            "model_family": "220",
            "weighting_note": (
                "Equal 50/50 pipeline weighting across 4,000 ringdown (10.5M) draws and 2,000 pyRing "
                "(10M reweighted) draws (49,050,000 distinct pairs; point estimates equal duplicating "
                "the 2,000 pyRing draws, while stratified bootstrap resamples 4,000 and 2,000 draws)."
            ),
            "t_lt_M": -40.0,
            "t_gt_Mf": 10.5,
            "disjoint_window": win_comb_cert,
            "decision": classify_area_growth_verdict(mix_stats, t0_M=10.5, rule=rule_220),
            "mf_det_median_msun": None,
            "mf_src_median_msun": None,
            "chif_median": None,
            "stats_geom_det": mix_stats,
            "bootstrap": mix_boot,
            "aux_source_km2": _aux_km2_block(mix_stats),
        }
        comb_unweighted_af = np.concatenate([rd_105, pyring_rew_arr])
        combined_unweighted_6000 = eval_row(
            source="zenodo_16877102/ringdown_10.5M_4000_plus_pyring_10M_rew_2000_unweighted_6000",
            model="220",
            t_lt_M=-40.0,
            t_gt_Mf=10.5,
            a_init_arr=a_init_40_h5,
            a_final_arr=comb_unweighted_af,
            rule=rule_220,
            ringdown_mode="ringdown_plus_pyring_postmerger_qnm",
        )
        combined_unweighted_6000["weighting_note"] = (
            "Unweighted concatenation of 4,000 ringdown (10.5M) draws + 2,000 pyRing (10M reweighted) "
            "draws (6,000 distinct draws, 49,050,000 pairs; 2/3 ringdown weight, 1/3 pyRing weight)."
        )

    # 5. Sweep C: Full pre-merger truncation sweep t_< in [-250M .. 0M] against primary 220 (10.5M) & 220+221 (6M)
    premerger_sweep_220_105: list[dict[str, Any]] = []
    premerger_sweep_220_221_6: list[dict[str, Any]] = []
    for t_lt in sorted(insp_by_t_M.keys()):
        ai_t = insp_by_t_M[t_lt]
        if ("220", 10.5) in rd_168_cache:
            r1 = eval_row(
                source="zenodo_16877102/area_law_inspiral_data.hdf5_vs_220_10.5M",
                model="220",
                t_lt_M=t_lt,
                t_gt_Mf=10.5,
                a_init_arr=ai_t,
                a_final_arr=rd_168_cache[("220", 10.5)],
                rule=rule_220,
            )
            r1["premerger_snr_median"] = round(insp_snr_med[t_lt], 3)
            premerger_sweep_220_105.append(r1)
        if ("220+221", 6.0) in rd_168_cache:
            r2 = eval_row(
                source="zenodo_16877102/area_law_inspiral_data.hdf5_vs_220+221_6M",
                model="220+221",
                t_lt_M=t_lt,
                t_gt_Mf=6.0,
                a_init_arr=ai_t,
                a_final_arr=rd_168_cache[("220+221", 6.0)],
                rule=rule_220_221,
            )
            r2["premerger_snr_median"] = round(insp_snr_med[t_lt], 3)
            premerger_sweep_220_221_6.append(r2)

    # 6. Sweep D: Extended COMPLETE Zenodo 17018009 sweeps (0M..30M for 220; 0M..20M for 220+221)
    sweep_170_220: list[dict[str, Any]] = []
    sweep_170_220_221: list[dict[str, Any]] = []
    imrct_170_summary: dict[str, Any] = {}
    if z17018009_dir is not None and z17018009_dir.is_dir():
        for js_f in sorted(z17018009_dir.rglob("imrct_gw250114_summary.json")):
            imrct_170_summary = json.loads(js_f.read_text(encoding="utf-8"))
            break

        t_peak_geo = float(GW250114_REFERENCE_CLOCK["t_peak_geocenter_s"])
        t_mf = float(GW250114_REFERENCE_CLOCK["t_Mf_s"])
        for model_key, subdir_pat, target_list, rule_use in (
            ("220", "gw250114_ringdown_results/results/220/start0M_stop30M_step1M_T0.6s_ds4_PSDsrate4kHz/engine", sweep_170_220, rule_220),
            ("220+221", "gw250114_ringdown_results/results/220+221/start0M_stop20M_step1M_T0.6s_ds4_PSDsrate4kHz/engine", sweep_170_220_221, rule_220_221),
        ):
            base_matches = list(z17018009_dir.rglob(subdir_pat))
            if not base_matches:
                continue
            eng_dir = base_matches[0]
            nc_files = sorted(eng_dir.glob("*/result.nc"), key=lambda p: float(p.parent.name))
            for idx, ncp in enumerate(nc_files):
                t_dir = float(ncp.parent.name)
                t0_M = float(round((t_dir - t_peak_geo) / t_mf))
                with h5py.File(ncp, "r") as nf:
                    m_arr = np.asarray(nf["posterior/m"][:], dtype=np.float64).reshape(-1)
                    c_arr = np.asarray(nf["posterior/chi"][:], dtype=np.float64).reshape(-1)
                af_nc = kerr_geom_np(m_arr, c_arr)
                target_list.append(
                    eval_row(
                        source=f"zenodo_17018009/ringdown/{model_key}/t0_{int(t0_M)}M",
                        model=model_key,
                        t_lt_M=-40.0,
                        t_gt_Mf=t0_M,
                        a_init_arr=a_init_40_h5,
                        a_final_arr=af_nc,
                        rule=rule_use,
                        mf_med=float(np.median(m_arr)),
                        cf_med=float(np.median(c_arr)),
                    )
                )

    # 7. Auxiliary redshift-propagation sensitivity check (does marginalizing z change Delta A > 0?)
    redshift_sensitivity: dict[str, Any] = {
        "detector_frame_sign_and_ratio_exact_redshift_invariant": True,
        "z_median_aux": round(z_ref, 6),
    }
    if z_samples_aux is not None and ("220", 10.5) in rd_168_cache:
        rng_z = np.random.default_rng(20261230)
        n_mc = 100_000
        ai_mc = rng_z.choice(a_init_40_h5, size=n_mc, replace=True)
        af_mc = rng_z.choice(rd_168_cache[("220", 10.5)], size=n_mc, replace=True)
        z_mc = rng_z.choice(z_samples_aux, size=n_mc, replace=True)
        scale_mc = (G_MSUN_OVER_C2_KM ** 2) / ((1.0 + z_mc) ** 2)
        da_src_fixed_z = (af_mc - ai_mc) * km2_scale
        da_src_marg_z = (af_mc - ai_mc) * scale_mc
        redshift_sensitivity.update({
            "n_mc_check": n_mc,
            "delta_a_km2_fixed_z_ci90": [
                round(float(np.percentile(da_src_fixed_z, 5.0)), 2),
                round(float(np.percentile(da_src_fixed_z, 95.0)), 2),
            ],
            "delta_a_km2_marginalized_z_ci90": [
                round(float(np.percentile(da_src_marg_z, 5.0)), 2),
                round(float(np.percentile(da_src_marg_z, 95.0)), 2),
            ],
            "p_grow_fixed_z": round(float(np.mean(da_src_fixed_z > 0.0)), 8),
            "p_grow_marginalized_z": round(float(np.mean(da_src_marg_z > 0.0)), 8),
            "exact_sign_identity_verified": bool(np.array_equal(da_src_fixed_z > 0.0, da_src_marg_z > 0.0)),
        })

    # Summarize start-time sensitivity transition points
    def _summarize_sweep_transitions(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        valid_rows = [r for r in rows if r["decision"]["in_validity_regime"]]
        strong = [r["t_gt_Mf"] for r in valid_rows if r["decision"]["verdict"] == "STRONG_GROWTH"]
        consistent = [r["t_gt_Mf"] for r in valid_rows if r["decision"]["verdict"] == "CONSISTENT_GROWTH"]
        inconclusive = [r["t_gt_Mf"] for r in valid_rows if r["decision"]["verdict"] == "INCONCLUSIVE_BROAD"]
        tension = [r["t_gt_Mf"] for r in valid_rows if r["decision"]["verdict"] == "TENSION_DECREASE"]
        flips = [
            r["t_gt_Mf"]
            for r in rows
            if r["stats_geom_det"]["shortcut_comparison"]["shortcut_false_positive_ci90_flip"]
        ]
        inflations = [
            r["stats_geom_det"]["shortcut_comparison"]["ci90_width_inflation_ratio"]
            for r in valid_rows
        ]
        return {
            "n_total_start_times": len(rows),
            "n_in_validity_regime": len(valid_rows),
            "strong_growth_t0_M": strong,
            "consistent_growth_t0_M": consistent,
            "inconclusive_broad_t0_M": inconclusive,
            "tension_decrease_t0_M": tension,
            "shortcut_false_positive_ci90_flip_t0_M": flips,
            "min_ci90_width_inflation_ratio": round(min(inflations), 4) if inflations else None,
            "max_ci90_width_inflation_ratio": round(max(inflations), 4) if inflations else None,
        }

    # Extract primary headline rows
    prim_220_105 = next((r for r in sweep_168_220 if r["t_gt_Mf"] == 10.5), None)
    prim_220_221_6 = next((r for r in sweep_168_220_221 if r["t_gt_Mf"] == 6.0), None)
    prim_pyring_rew = next(
        (r for r in sweep_168_pyring if r.get("label") == "pyring_220_reweighted_flat_A_eps_10M"),
        None,
    )

    receipt: dict[str, Any] = {
        "schema": GPU6_SCHEMA_VERSION,
        "lane_id": GPU6_LANE_ID,
        "epistemic_grade": GPU6_MAX_EPISTEMIC_GRADE,
        "trust_tier": GPU6_TRUST_TIER,
        "kernel_authority": 0,
        "gpu_required": False,
        "gpu_cu_spent": 0.0,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.monotonic() - t0_wall, 3),
        "zero_bundled_raw_data": True,
        "sigma_definition_note": SIGMA_DEFINITION_NOTE,
        "disjointness_scope_note": DISJOINTNESS_SCOPE_NOTE,
        "decision_rule_provenance_note": DECISION_RULE_PROVENANCE_NOTE,
        "bootstrap_config": {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "method": "independent_nonparametric_bootstrap_both_lists",
        },
        "reference_clock": GW250114_REFERENCE_CLOCK,
        "pre_40M_kerr_formula_max_rel_diff": pre40_parity_rel,
        "composite_prior_p_grow": round(p_prior_live, 6),
        "retired_c2_fixed_a_init_km2": RETIRED_C2_FIXED_A_INIT_KM2,
        "retired_c2_fixed_a_init_geom_det_equiv": round(retired_c2_geom_equiv, 2),
        "negative_controls": neg_controls,
        "archive_checksums": checksums,
        "primary_headlines": {
            "tdinf_neg40M_vs_ringdown_220_10.5M": prim_220_105,
            "tdinf_neg40M_vs_combined_ringdown_pyring_50_50_weighted": combined_50_50_weighted,
            "tdinf_neg40M_vs_combined_ringdown_pyring_unweighted_6000": combined_unweighted_6000,
            "tdinf_neg40M_vs_pyring_220_10M_reweighted": prim_pyring_rew,
            "tdinf_neg40M_vs_ringdown_220_221_6M": prim_220_221_6,
        },
        "sweep_summaries": {
            "z16877102_220_6M_to_20M": _summarize_sweep_transitions(sweep_168_220),
            "z16877102_220_221_4M_to_20M": _summarize_sweep_transitions(sweep_168_220_221),
            "z16877102_pyring_220": _summarize_sweep_transitions(sweep_168_pyring),
            "z17018009_220_0M_to_30M": _summarize_sweep_transitions(sweep_170_220),
            "z17018009_220_221_0M_to_20M": _summarize_sweep_transitions(sweep_170_220_221),
        },
        "sweeps": {
            "z16877102_220_6M_to_20M": sweep_168_220,
            "z16877102_220_221_4M_to_20M": sweep_168_220_221,
            "z16877102_pyring_220": sweep_168_pyring,
            "z16877102_premerger_t_lt_vs_220_10.5M": premerger_sweep_220_105,
            "z16877102_premerger_t_lt_vs_220_221_6M": premerger_sweep_220_221_6,
            "z17018009_220_0M_to_30M": sweep_170_220,
            "z17018009_220_221_0M_to_20M": sweep_170_220_221,
        },
        "redshift_sensitivity_check": redshift_sensitivity,
        "literature_comparison": {
            "published_benchmarks": LVK_PUBLISHED_BENCHMARKS,
            "z17018009_imrct_gw250114_summary": imrct_170_summary,
        },
        "o4b_gr_concordance_disclosure": O4B_GR_CONCORDANCE_DISCLOSURE,
    }

    assert_epistemic_grade_ceiling(
        receipt["epistemic_grade"],
        trust_tier=receipt["trust_tier"],
        kernel_authority=receipt["kernel_authority"],
    )
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="gpu6_gw250114_receipt")

    attribution = build_gpu6_attribution_manifest(
        checksums, generated_utc=receipt["generated_utc"]
    )
    return receipt, attribution


def extract_archive_no_pickles(tar_path: Path, dst_dir: Path) -> int:
    """Safely extract a `.tar.gz` release archive skipping all `.pickle`/`.pkl` files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            low = member.name.lower()
            if low.endswith(".pickle") or low.endswith(".pkl"):
                continue
            if ".." in Path(member.name).parts or member.name.startswith("/"):
                raise ValueError(f"gw250114_unsafe_tar_member: {member.name!r}")
            tf.extract(member, dst_dir, filter="data")
            extracted += 1
    return extracted


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GPU-6: GW250114 Disjoint Pre-Merger vs. Ringdown Spinning Kerr Area Analysis"
    )
    parser.add_argument("--z16877102-dir", type=Path, required=True, help="Extracted Zenodo 16877102 scratch dir")
    parser.add_argument("--z16877102-tar", type=Path, default=None, help="Optional Zenodo 16877102 tar.gz for hash pin")
    parser.add_argument("--z17018009-dir", type=Path, default=None, help="Optional extracted Zenodo 17018009 scratch dir")
    parser.add_argument("--z17018009-tar", type=Path, default=None, help="Optional Zenodo 17018009 tar.gz for hash pin")
    parser.add_argument("--out-receipt", type=Path, required=True, help="Output JSON receipt path (outside repo or scratch)")
    parser.add_argument("--out-attribution", type=Path, default=None, help="Optional attribution JSON output path")
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help=f"Fixed-seed nonparametric bootstrap replicates over both lists (default: {DEFAULT_BOOTSTRAP_REPLICATES})",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Deterministic integer RNG seed for bootstrap (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    args = parser.parse_args(argv)

    receipt, attribution = run_gw250114_full_sweep(
        z16877102_dir=args.z16877102_dir,
        z16877102_tar=args.z16877102_tar,
        z17018009_dir=args.z17018009_dir,
        z17018009_tar=args.z17018009_tar,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_attribution is not None:
        args.out_attribution.parent.mkdir(parents=True, exist_ok=True)
        args.out_attribution.write_text(
            json.dumps(attribution, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(f"GPU-6 COMPLETE (0.00 CU, wall={receipt['wall_s']}s): wrote {args.out_receipt.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
