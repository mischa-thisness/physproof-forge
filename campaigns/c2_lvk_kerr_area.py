"""Campaign C2: LVK GW250114 & GWTC-4.0 Spinning Kerr Area Law & Malmquist Reweighting.

Pure-stdlib, zero-dependency orchestration & verification module (`etier=4` for CC0
GWOSC strain integrity checks / `etier=5` for off-kernel PE & ringdown inference,
`<= 4.50 CU` split CPU staging + FP64 A100/H100 `JAX_ENABLE_X64=1` execution):
- Exact spinning Kerr horizon area `A_Kerr(M, chi) = 8*pi*(G*M/c^2)^2*(1 + sqrt(1 - chi^2))`
  matching `PhysProof.Holography.KerrAreaSpinBridge` (`kerrAreaPhysical`) with exact
  rational brackets, super-extremal `|chi| > 1` rejection, and explicit counterexample
  exposing Schwarzschild `M^2` proxy failures (`M1=M2=1, chi1=chi2=0, Mf=1.5, chif=1.0`).
- Fail-closed `DisjointInspiralRingdownGate` strictly enforcing
  `t_inspiral_end + post_transient_gap_s < t_ringdown_start` across `t_0`-swept
  post-transient ringdown windows, rejecting planted full-IMR tautology / overlapping
  windows (`c2_full_imr_tautology_overlap`, `c2_full_imr_mode_banned`).
- Fail-closed Malmquist selection-bias reweighting `w_i = raw_w_i / P_det(theta_i)`
  (`Zenodo 16740117` `CC-BY-4.0` runtime-only) rejecting blind-region `P_det <= 0`
  mutants (`c2_malmquist_blind_region_pdet`).
- Mandatory `Zenodo 24860081` O4b GR concordance disclosure (`76.9%-79.8%` quantile,
  90% CI `[-0.043, +0.122]` across 14 O4b events) and fail-closed planted `Delta A < 0`
  Hawking area-theorem violation detector (`c2_hawking_area_violation`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from campaigns.colab_runner import (
    DEFAULT_LEDGER_PATH,
    CampaignRunSpec,
    CliColabBackend,
    LaneBCampaignRunner,
    open_lane_b_ledger,
)
from campaigns.paid_session import exit_on_sigterm
from guards.pple_receipt import assert_zero_pii
from guards.spdx_audit import (
    SPDX_TIER_CC0,
    SPDX_TIER_CC_BY_4,
    SPDX_TIER_HARD_BLOCKED,
    SPDX_TIER_PERMISSIVE,
    classify_spdx_policy,
)

C2_CAMPAIGN_ID = "C2"
C2_STRAIN_ETIER = 4
C2_PE_ETIER = 5
C2_MAX_BUDGET_CU = 4.50

# IAU 2015 exact nominal solar gravitational radius GM_sun / c^2 in kilometers:
# GM_sun = 1.3271244e20 m^3 s^-2, c = 299792458 m s^-1 -> 1.476625038050125 km
G_MSUN_OVER_C2_KM: float = 1.3271244e20 / ((299_792_458.0 ** 2) * 1000.0)

# Mandatory O4b GR concordance disclosure (Zenodo 24860081 / 20918160, DR-20261214-CE6C #17)
O4B_GR_CONCORDANCE_DISCLOSURE: dict[str, Any] = {
    "zenodo_id": 24860081,
    "companion_zenodo_id": 20918160,
    "doi": "10.5281/zenodo.24860081",
    "n_o4b_events": 14,
    "gr_quantile_range_pct": [76.9, 79.8],
    "delta_f220_ci90": [-0.043, 0.122],
    "summary": (
        "Chronological O4b pSEOBNR ringdown population test (14 events) agrees with "
        "General Relativity at the 76.9%-79.8% quantile (90% CI [-0.043, +0.122]); "
        "C2 tests Kerr area consistency strictly on disjoint windows without claiming GR deviations."
    ),
}

# Verified LVK/GWOSC Campaign C2 archive registry (DR-20261214-CE6C #13-#17)
C2_LVK_ARCHIVES: dict[str, dict[str, Any]] = {
    "gw250114_gwosc_strain": {
        "archive_id": "gw250114_gwosc_strain",
        "event": "GW250114_082203-v1",
        "gps_time": 1420878141.2,
        "source_ref": "https://gwosc.org/api/v2/event-versions/GW250114_082203-v1",
        "license_spdx": "CC0-1.0",
        "spdx_tier": SPDX_TIER_CC0,
        "etier": C2_STRAIN_ETIER,
        "role": "CC0 raw strain time-series integrity & peak-time window anchor",
    },
    "zenodo_17018009": {
        "archive_id": "zenodo_17018009",
        "zenodo_id": 17018009,
        "doi": "10.5281/zenodo.17018009",
        "source_ref": "https://zenodo.org/records/17018009",
        "primary_file": "TGR_companion_S250114ax_results.tar.gz",
        "expected_size_bytes": 1_671_497_822,
        "license_spdx": "MIT",
        "spdx_tier": SPDX_TIER_PERMISSIVE,
        "etier": C2_PE_ETIER,
        "role": "LVK GW250114 black hole spectroscopy & TGR disjoint inspiral/ringdown posteriors",
    },
    "zenodo_17602505": {
        "archive_id": "zenodo_17602505",
        "zenodo_id": 17602505,
        "doi": "10.5281/zenodo.17602505",
        "source_ref": "https://zenodo.org/records/17602505",
        "license_spdx": "CC-BY-4.0",
        "spdx_tier": SPDX_TIER_CC_BY_4,
        "etier": C2_PE_ETIER,
        "role": "LVK GWTC-4.0 pesummary parameter estimation release (runtime /tmp only, ATTRIBUTION.json)",
    },
    "zenodo_16740117": {
        "archive_id": "zenodo_16740117",
        "zenodo_id": 16740117,
        "doi": "10.5281/zenodo.16740117",
        "source_ref": "https://zenodo.org/records/16740117",
        "license_spdx": "CC-BY-4.0",
        "spdx_tier": SPDX_TIER_CC_BY_4,
        "etier": C2_PE_ETIER,
        "role": "LVK O4a search sensitivity injections P_det(theta) for Malmquist reweighting (runtime /tmp only)",
    },
}

BANNED_IMR_WAVEFORM_MODES: frozenset[str] = frozenset({
    "full_imr",
    "imr_shared",
    "imr_full_waveform",
    "joint_imr",
})


def validate_c2_archive_surface(archive_id: str, *, target_surface: str) -> str:
    """Fail-closed Gate G0-SPDX surface guard for Campaign C2 LVK archives."""
    if archive_id not in C2_LVK_ARCHIVES:
        raise ValueError(f"c2_unknown_archive: {archive_id!r} not in verified C2 LVK registry")
    rec = C2_LVK_ARCHIVES[archive_id]
    tier = classify_spdx_policy(
        dataset_id=archive_id,
        spdx=rec["license_spdx"],
        source_ref=rec["source_ref"],
    )
    if tier == SPDX_TIER_HARD_BLOCKED:
        raise ValueError(f"c2_spdx_hard_blocked: {archive_id!r} hard-blocked by G0-SPDX")
    if tier != SPDX_TIER_CC0 and target_surface in ("physproof_cc0", "r2_public"):
        raise ValueError(
            f"c2_non_cc0_surface_violation: {archive_id!r} (tier={tier}) forbidden on {target_surface!r}"
        )
    return tier


def convert_detector_to_source_mass(mass_det_msun: float, redshift_z: float) -> float:
    """Unconditionally convert detector-frame redshifted BH mass `M_det = (1 + z) M_src` to source frame.

    The LVK `ringdown` package (`Zenodo 17018009`, `posterior/m`) always parameterizes QNM
    frequencies in detector-frame mass; thresholding on mass (e.g. `> 65 M_sun`) causes
    silent mixed-frame jumps at late `t_0 >= 12M..15M`. Fail closed on invalid `z` or `M_det`.
    """
    if not math.isfinite(mass_det_msun) or mass_det_msun <= 0.0:
        raise ValueError(f"c2_invalid_bh_mass: mass_det_msun={mass_det_msun} must be finite positive")
    if not math.isfinite(redshift_z) or redshift_z < 0.0:
        raise ValueError(f"c2_invalid_redshift: redshift_z={redshift_z} must be finite non-negative")
    return mass_det_msun / (1.0 + redshift_z)


def assert_consistent_source_frame(ringdown_files: Sequence[dict[str, Any]]) -> None:
    """Fail closed if ringdown `t_0` sweeps mix detector-frame and source-frame conventions."""
    frames = {str(r.get("frame") or "") for r in ringdown_files}
    if len(frames) > 1 or any(f == "detector" or f == "" for f in frames):
        raise ValueError(
            f"c2_mixed_mass_frame_violation: inconsistent or unconverted mass frames {sorted(frames)} "
            "(all LVK ringdown `posterior/m` sweeps must unconditionally divide by 1 + z)"
        )


def kerr_area_physical_km2(mass_msun: float, spin_chi: float) -> float:
    """Exact spinning Kerr horizon area `A_Kerr(M, chi) = 8*pi*(GM/c^2)^2*(1 + sqrt(1 - chi^2))` [km^2].

    Mirrors `PhysProof.Holography.KerrAreaSpinBridge.kerrAreaPhysical` in exact physical units.
    Rejects non-positive mass and super-extremal `|chi| > 1` fail-closed.
    """
    if not math.isfinite(mass_msun) or mass_msun <= 0.0:
        raise ValueError(f"c2_invalid_bh_mass: mass_msun={mass_msun} must be finite positive")
    if not math.isfinite(spin_chi) or abs(spin_chi) > 1.0:
        raise ValueError(f"c2_super_extremal_spin: |chi|={abs(spin_chi)} > 1.0 violates Kerr bound")
    rg_km = G_MSUN_OVER_C2_KM * mass_msun
    return 8.0 * math.pi * (rg_km * rg_km) * (1.0 + math.sqrt(max(0.0, 1.0 - spin_chi * spin_chi)))


def kerr_area_delta_km2(
    m1_msun: float,
    chi1: float,
    m2_msun: float,
    chi2: float,
    mf_msun: float,
    chif: float,
) -> float:
    """Exact spinning Kerr horizon area change `Delta A = A_Kerr(Mf, chif) - (A_Kerr(M1, chi1) + A_Kerr(M2, chi2))`."""
    a_init = kerr_area_physical_km2(m1_msun, chi1) + kerr_area_physical_km2(m2_msun, chi2)
    a_final = kerr_area_physical_km2(mf_msun, chif)
    return a_final - a_init


def kerr_area_dimensionless_factor_rat_bracket(spin_chi: Fraction, *, prec_den: int = 10_000) -> tuple[Fraction, Fraction]:
    """Conservative rational bracket `[lo, hi]` for `1 + sqrt(1 - chi^2)` (exact integer sqrt)."""
    if abs(spin_chi) > 1:
        raise ValueError(f"c2_super_extremal_spin: |chi|={abs(spin_chi)} > 1")
    rad = Fraction(1, 1) - spin_chi * spin_chi
    # Find floor and ceil of sqrt(rad) * prec_den in exact integer arithmetic
    scaled = (rad.numerator * (prec_den * prec_den)) // rad.denominator
    isq = math.isqrt(scaled)
    lo_sq = Fraction(isq, prec_den)
    hi_sq = lo_sq if (lo_sq * lo_sq == rad) else Fraction(isq + 1, prec_den)
    return (Fraction(1, 1) + lo_sq, Fraction(1, 1) + hi_sq)


@dataclass(frozen=True)
class DisjointInspiralRingdownGate:
    """Exact mirror of `PhysProof.Holography.KerrAreaSpinBridge.DisjointInspiralRingdownGate`."""

    inspiral_start_s: float
    inspiral_end_s: float
    ringdown_start_s: float
    ringdown_end_s: float
    post_transient_gap_s: float
    inspiral_mode: str = "inspiral_only_pre_peak"
    ringdown_mode: str = "ringdown_only_post_t0"


def validate_disjoint_inspiral_ringdown_gate(gate: DisjointInspiralRingdownGate) -> dict[str, Any]:
    """Fail-closed gate proving ZERO shared time-domain samples between inspiral and ringdown.

    Rejects:
    - Any full-IMR / joint-IMR waveform label (`c2_full_imr_mode_banned`).
    - Invalid time ordering or negative post-transient gap.
    - Overlapping or touching windows (`inspiral_end_s + post_transient_gap_s >= ringdown_start_s`,
      `c2_full_imr_tautology_overlap`), preventing circular full-IMR area-theorem tautologies.
    """
    imode = gate.inspiral_mode.strip().lower()
    rmode = gate.ringdown_mode.strip().lower()
    if imode in BANNED_IMR_WAVEFORM_MODES or rmode in BANNED_IMR_WAVEFORM_MODES:
        raise ValueError(
            f"c2_full_imr_mode_banned: inspiral={gate.inspiral_mode!r}, ringdown={gate.ringdown_mode!r} "
            "(full-IMR models assume GR remnant formulas and cannot test Hawking's area theorem)"
        )
    if not (
        math.isfinite(gate.inspiral_start_s)
        and math.isfinite(gate.inspiral_end_s)
        and math.isfinite(gate.ringdown_start_s)
        and math.isfinite(gate.ringdown_end_s)
        and math.isfinite(gate.post_transient_gap_s)
    ):
        raise ValueError("c2_nonfinite_gate_time: all gate timestamps must be finite")
    if gate.inspiral_start_s >= gate.inspiral_end_s or gate.ringdown_start_s >= gate.ringdown_end_s:
        raise ValueError("c2_invalid_time_window: require start < end for both inspiral and ringdown")
    if gate.post_transient_gap_s < 0.0:
        raise ValueError(f"c2_negative_gap: post_transient_gap_s={gate.post_transient_gap_s} < 0")
    if gate.inspiral_end_s + gate.post_transient_gap_s >= gate.ringdown_start_s:
        raise ValueError(
            f"c2_full_imr_tautology_overlap: inspiral_end ({gate.inspiral_end_s}) + "
            f"gap ({gate.post_transient_gap_s}) >= ringdown_start ({gate.ringdown_start_s}); "
            "disjoint time windows strictly required"
        )
    return {
        "disjoint_verified": True,
        "inspiral_window_s": [gate.inspiral_start_s, gate.inspiral_end_s],
        "ringdown_window_s": [gate.ringdown_start_s, gate.ringdown_end_s],
        "post_transient_gap_s": gate.post_transient_gap_s,
        "actual_separation_s": round(gate.ringdown_start_s - gate.inspiral_end_s, 6),
        "inspiral_mode": gate.inspiral_mode,
        "ringdown_mode": gate.ringdown_mode,
    }


def compute_malmquist_weights(
    raw_weights: Sequence[float],
    p_det: Sequence[float],
) -> dict[str, Any]:
    """Compute Malmquist selection-bias reweighting `w_i = raw_weights[i] / p_det[i]`.

    Mirrors `KerrAreaSpinBridge.malmquistPosterior`: fails closed on any blind-region
    `p_det <= 0` or unphysical `p_det > 1` (`c2_malmquist_blind_region_pdet`).
    """
    if len(raw_weights) == 0 or len(raw_weights) != len(p_det):
        raise ValueError("c2_malmquist_length_mismatch: raw_weights and p_det must have equal positive length")
    unnorm: list[float] = []
    for idx, (rw, pd) in enumerate(zip(raw_weights, p_det)):
        if not math.isfinite(rw) or rw < 0.0:
            raise ValueError(f"c2_invalid_raw_weight: raw_weights[{idx}]={rw}")
        if not math.isfinite(pd) or pd <= 0.0 or pd > 1.0:
            raise ValueError(
                f"c2_malmquist_blind_region_pdet: p_det[{idx}]={pd} outside (0, 1] "
                "(blind-region 1/0 selection singularity blocked fail-closed)"
            )
        unnorm.append(rw / pd)
    denom = sum(unnorm)
    if denom <= 0.0:
        raise ValueError("c2_malmquist_zero_total_weight: sum of reweighted probabilities is zero")
    norm_w = [u / denom for u in unnorm]
    w2_sum = sum(w * w for w in norm_w)
    n_eff = (1.0 / w2_sum) if w2_sum > 0.0 else 0.0
    return {
        "normalized_weights": norm_w,
        "n_samples": len(norm_w),
        "effective_sample_size": round(n_eff, 3),
        "min_p_det": min(p_det),
        "max_p_det": max(p_det),
    }


def _weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    pairs = sorted(zip(values, weights), key=lambda t: t[0])
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= q:
            return float(val)
    return float(pairs[-1][0])


def evaluate_kerr_area_posterior(
    *,
    gate: DisjointInspiralRingdownGate,
    inspiral_samples: Sequence[tuple[float, float, float, float]],
    ringdown_samples: Sequence[tuple[float, float]],
    p_det: Sequence[float] | None = None,
    require_area_theorem_pass: bool = False,
) -> dict[str, Any]:
    """Evaluate disjoint inspiral-vs-ringdown spinning Kerr area increase with Malmquist weights.

    - Enforces `validate_disjoint_inspiral_ringdown_gate(gate)` fail-closed.
    - Computes exact `Delta A_i = A_Kerr(Mf_i, chif_i) - (A_Kerr(M1_i, chi1_i) + A_Kerr(M2_i, chi2_i))`
      and fractional increase `Delta A_i / A_init_i`.
    - Applies Malmquist `1 / P_det` reweighting (fail-closed on `P_det <= 0`).
    - Flags `area_theorem_consistent = (p_delta_a_gt_0 >= 0.95 and median_delta_a > 0)` and
      raises `c2_hawking_area_violation` when `require_area_theorem_pass=True` on any
      planted `Delta A < 0` mutant.
    """
    gate_cert = validate_disjoint_inspiral_ringdown_gate(gate)
    n = min(len(inspiral_samples), len(ringdown_samples))
    if n <= 0:
        raise ValueError("c2_empty_posterior_samples: require >= 1 disjoint sample pair")
    raw_w = [1.0] * n
    p_det_vec = list(p_det[:n]) if p_det is not None else [1.0] * n
    malm = compute_malmquist_weights(raw_w, p_det_vec)
    weights = malm["normalized_weights"]

    deltas: list[float] = []
    frac_deltas: list[float] = []
    a_inits: list[float] = []
    a_finals: list[float] = []
    for i in range(n):
        m1, c1, m2, c2 = inspiral_samples[i]
        mf, cf = ringdown_samples[i]
        ai = kerr_area_physical_km2(m1, c1) + kerr_area_physical_km2(m2, c2)
        af = kerr_area_physical_km2(mf, cf)
        da = af - ai
        a_inits.append(ai)
        a_finals.append(af)
        deltas.append(da)
        frac_deltas.append(da / ai)

    p_pos_unweighted = sum(1 for da in deltas if da > 0.0) / float(n)
    p_pos_weighted = sum(w for da, w in zip(deltas, weights) if da > 0.0)
    med_da = _weighted_quantile(deltas, weights, 0.50)
    lo90_da = _weighted_quantile(deltas, weights, 0.05)
    hi90_da = _weighted_quantile(deltas, weights, 0.95)
    med_frac = _weighted_quantile(frac_deltas, weights, 0.50)

    area_violated = not (p_pos_weighted >= 0.95 and med_da > 0.0)
    if require_area_theorem_pass and area_violated:
        raise ValueError(
            f"c2_hawking_area_violation: median Delta_A={med_da:.2f} km^2, "
            f"P(Delta_A > 0)={p_pos_weighted:.4f} is not consistent with the Hawking area theorem "
            "(needs a median above 0 and P >= 0.95)"
        )

    return {
        "schema": "physproof-c2-kerr-area-v1",
        "campaign_id": C2_CAMPAIGN_ID,
        "etier": C2_PE_ETIER,
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "causal_status": "RetrospectiveCanonical",
        "disjoint_gate": gate_cert,
        "n_samples": n,
        "malmquist_n_eff": malm["effective_sample_size"],
        "a_init_median_km2": round(_weighted_quantile(a_inits, weights, 0.50), 2),
        "a_final_median_km2": round(_weighted_quantile(a_finals, weights, 0.50), 2),
        "delta_a_median_km2": round(med_da, 2),
        "delta_a_ci90_km2": [round(lo90_da, 2), round(hi90_da, 2)],
        "fractional_delta_a_median": round(med_frac, 4),
        "p_delta_a_positive_unweighted": round(p_pos_unweighted, 6),
        "p_delta_a_positive_malmquist": round(p_pos_weighted, 6),
        "area_theorem_consistent": not area_violated,
        "o4b_gr_concordance_disclosure": O4B_GR_CONCORDANCE_DISCLOSURE,
    }


def build_c2_attribution_manifest(
    archive_checksums: dict[str, dict[str, Any]],
    *,
    generated_utc: str = "2026-12-14T10:00:00Z",
) -> dict[str, Any]:
    """Generate `C2_ATTRIBUTION.json` pinning LVK/GWOSC licenses and verified checksums."""
    entries = []
    for aid in sorted(C2_LVK_ARCHIVES.keys()):
        meta = C2_LVK_ARCHIVES[aid]
        run = archive_checksums.get(aid, {})
        entries.append({
            "archive_id": aid,
            "doi": meta.get("doi", ""),
            "source_ref": meta["source_ref"],
            "license_spdx": meta["license_spdx"],
            "spdx_tier": meta["spdx_tier"],
            "etier": meta["etier"],
            "fetch_status": "fetched_and_verified" if run.get("bytes", 0) > 0 else "registered_not_fetched_in_run",
            "verified_sha256": run.get("sha256", ""),
            "verified_bytes": run.get("bytes", 0),
            "zero_bytes_in_physproof_or_r2": True,
        })
    return {
        "schema": "physproof-c2-attribution-v1",
        "campaign_id": C2_CAMPAIGN_ID,
        "generated_utc": generated_utc,
        "zero_bundled_raw_data": True,
        "o4b_gr_concordance_disclosure": O4B_GR_CONCORDANCE_DISCLOSURE,
        "archives": entries,
    }


def build_c2_cpu_staging_script(
    *,
    stage_dir: str = "/tmp/c2_lvk_stage",
    handoff_tar: str = "/tmp/c2_gpu_handoff.tar.gz",
) -> str:
    """Build Stage 1 CPU-only WAN staging script for GWOSC CC0 strain + Zenodo 17018009 + 16740117 (0 GPUs)."""
    return f"""set -euo pipefail
mkdir -p {stage_dir}
python3 -c 'import h5py, numpy, scipy' 2>/dev/null || pip -q install h5py numpy scipy
python3 - <<'PY'
import csv, hashlib, json, math, os, re, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path
import h5py
import numpy as np
import scipy.signal

STAGE = Path({stage_dir!r})
HANDOFF = Path({handoff_tar!r})

def http_json(url, timeout=30):
    last_exc = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers={{'User-Agent': 'PhysProof-Forge/1.0'}})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as exc:
            last_exc = exc
            time.sleep(attempt * 2)
    raise last_exc

def fetch_hashes(url, dst):
    # Fast 8-stream parallel HTTP Range download for large Zenodo archives (fallback to resumable curl)
    import concurrent.futures
    dst = Path(dst)
    try:
        head_req = urllib.request.Request(url, method='HEAD', headers={{'User-Agent': 'PhysProof-Forge/1.0'}})
        with urllib.request.urlopen(head_req, timeout=20) as hr:
            cl = int(hr.headers.get('Content-Length') or 0)
            ar = str(hr.headers.get('Accept-Ranges') or '').lower()
        if cl >= 16 * 1024 * 1024 and 'bytes' in ar:
            n_parts = 8
            chunk = (cl + n_parts - 1) // n_parts
            part_files = [dst.with_suffix(dst.suffix + f'.part{{i}}') for i in range(n_parts)]
            def dl_part(idx):
                lo = idx * chunk
                hi = min(cl - 1, (idx + 1) * chunk - 1)
                if lo > hi:
                    part_files[idx].write_bytes(b'')
                    return
                for att in range(1, 5):
                    r = subprocess.run(
                        ['curl', '-fSL', '-r', f'{{lo}}-{{hi}}', '--retry', '3', '--retry-delay', '2', '--retry-all-errors', '--speed-limit', '10000', '--speed-time', '30', '-o', str(part_files[idx]), url],
                        capture_output=True, text=True,
                    )
                    if r.returncode == 0 and part_files[idx].exists() and part_files[idx].stat().st_size == (hi - lo + 1):
                        return
                    time.sleep(att * 2)
                raise RuntimeError(f'part {{idx}} failed')
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_parts) as ex:
                list(ex.map(dl_part, range(n_parts)))
            with dst.open('wb') as out_f:
                for pf in part_files:
                    with pf.open('rb') as in_f:
                        shutil.copyfileobj(in_f, out_f, 4 * 1024 * 1024)
                    pf.unlink(missing_ok=True)
            assert dst.stat().st_size == cl, f'parallel size mismatch {{dst.stat().st_size}} != {{cl}}'
        else:
            raise RuntimeError('use_curl_single')
    except Exception:
        for pf in dst.parent.glob(dst.name + '.part*'):
            pf.unlink(missing_ok=True)
        last_err = None
        for attempt in range(1, 7):
            res = subprocess.run(
                ['curl', '-fSL', '-C', '-', '--retry', '3', '--retry-delay', '2', '--retry-all-errors', '--speed-limit', '10000', '--speed-time', '30', '-o', str(dst), url],
                capture_output=True, text=True,
            )
            if res.returncode == 0:
                last_err = None
                break
            last_err = f'attempt {{attempt}} rc={{res.returncode}} stderr={{(res.stderr or "")[-200:]}}'
            if res.returncode == 33:
                dst.unlink(missing_ok=True)
            time.sleep(min(10, attempt * 2))
        if last_err is not None:
            raise RuntimeError(f'fetch_hashes failed for {{url}}: {{last_err}}')
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    sz = 0
    with dst.open('rb') as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            h256.update(buf)
            hmd5.update(buf)
    return {{'bytes': sz, 'sha256': h256.hexdigest(), 'md5': hmd5.hexdigest()}}

manifest = {{
    'staged_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'archives': {{}},
    'gwosc_strain_e4': {{}},
    'zenodo_17018009_inventory': {{}},
    'zenodo_16740117_malmquist': {{}},
    'disjoint_posteriors_extracted': {{}},
}}
arrays = {{}}

try:
    # 1. CC0-1.0 GWOSC GW250114_082203 raw strain integrity & peak-time anchor (etier=4)
    print('[C2-STAGE1] Querying GWOSC API for CC0-1.0 GW250114_082203 H1/L1 strain...', flush=True)
    try:
        sf_list = []
        t_gps_event = 1420878141.2
        # Try GWOSC v1 eventapi (canonical strain list) + v2 v2/v1 fallback
        for api_u in (
            'https://gwosc.org/eventapi/json/event/GW250114_082203',
            'https://gwosc.org/api/v2/event-versions/GW250114_082203-v2/strain-files',
            'https://gwosc.org/api/v2/event-versions/GW250114_082203-v1/strain-files',
        ):
            try:
                resp_j = http_json(api_u, timeout=20)
                if isinstance(resp_j, dict) and 'events' in resp_j:
                    for ev_k, ev_v in resp_j['events'].items():
                        t_gps_event = float(ev_v.get('GPS') or t_gps_event)
                        if ev_v.get('strain'):
                            sf_list.extend(ev_v['strain'])
                elif isinstance(resp_j, dict) and resp_j.get('results'):
                    sf_list.extend(resp_j['results'])
                elif isinstance(resp_j, list):
                    sf_list.extend(resp_j)
                if sf_list:
                    break
            except Exception:
                continue
        strain_rec = {{'event': 'GW250114_082203', 'gps_event': t_gps_event, 'n_strain_files_api': len(sf_list), 'detectors': {{}}}}
        total_strain_bytes = 0
        sha_combo = hashlib.sha256()
        for det in ('H1', 'L1'):
            cands = []
            for f in sf_list:
                f_det = str(f.get('detector') or f.get('ifo') or f.get('detector_name') or '').upper()
                dl_u = str(f.get('download_url') or f.get('url') or f.get('hdf5_url') or '')
                f_fmt = str(f.get('file_format') or f.get('format') or '').lower()
                if not f_det and f'{{det}}' in dl_u:
                    f_det = det
                is_h5 = ('hdf' in f_fmt) or ('h5' in f_fmt) or dl_u.lower().endswith(('.hdf5', '.h5'))
                if f_det == det and is_h5 and dl_u:
                    cands.append((int(f.get('duration') or 99999), int(f.get('sampling_rate') or f.get('sample_rate') or 99999), f, dl_u))
            if cands:
                cands.sort(key=lambda x: (0 if x[0] == 32 else 1, 0 if x[1] == 4096 else 1, x[0], x[1]))
                _, _, chosen, dl_url = cands[0]
                dst_h5 = STAGE / f'GW250114_{{det}}.hdf5'
                hh = fetch_hashes(dl_url, dst_h5)
                total_strain_bytes += hh['bytes']
                sha_combo.update(hh['sha256'].encode('ascii'))
                with h5py.File(dst_h5, 'r') as f:
                    st = np.asarray(f['strain']['Strain'][:], dtype=np.float64)
                    t0_gps = float(f['strain']['Strain'].attrs.get('Xstart', chosen.get('gps_start', t_gps_event - 16.0)))
                    dt_s = float(f['strain']['Strain'].attrs.get('Xspacing', 1.0 / float(chosen.get('sampling_rate', 4096))))
                fs = 1.0 / dt_s
                n_nan = int(np.sum(~np.isfinite(st)))
                # Bandpass [30, 450] Hz to locate peak strain amplitude within +-0.25 s of catalog GPS
                st_clean = np.nan_to_num(st, nan=0.0)
                sos = scipy.signal.butter(4, [30.0, 450.0], btype='bandpass', fs=fs, output='sos')
                bp = scipy.signal.sosfiltfilt(sos, st_clean)
                env = np.abs(scipy.signal.hilbert(bp))
                t_arr = t0_gps + np.arange(len(st), dtype=np.float64) * dt_s
                win = np.abs(t_arr - t_gps_event) <= 0.25
                idx_win = np.where(win)[0]
                peak_idx = int(idx_win[int(np.argmax(env[idx_win]))]) if len(idx_win) else 0
                t_peak_gps = float(t_arr[peak_idx])
                # Estimate off-source noise RMS in [-10, -2] s
                bg = (t_arr >= t_gps_event - 10.0) & (t_arr <= t_gps_event - 2.0)
                rms_bg = float(np.std(bp[bg])) if np.any(bg) else 1.0
                peak_snr_bp = float(env[peak_idx] / max(rms_bg, 1e-30))
                strain_rec['detectors'][det] = {{
                    'bytes': hh['bytes'], 'sha256': hh['sha256'], 'md5': hh['md5'],
                    'n_samples': int(len(st)), 'fs_hz': round(fs, 2), 'n_nonfinite': n_nan,
                    'gps_start': round(t0_gps, 4), 't_peak_gps': round(t_peak_gps, 6),
                    't_peak_offset_from_catalog_ms': round((t_peak_gps - t_gps_event) * 1000.0, 3),
                    'bandpassed_peak_env_over_rms': round(peak_snr_bp, 2),
                }}
                dst_h5.unlink(missing_ok=True)
        manifest['gwosc_strain_e4'] = strain_rec
        manifest['archives']['gw250114_gwosc_strain'] = {{
            'bytes': total_strain_bytes,
            'sha256': sha_combo.hexdigest(),
            'detectors': sorted(strain_rec['detectors'].keys()),
        }}
        print('[C2-STAGE1] CC0 GWOSC GW250114 strain verified:', strain_rec, flush=True)
    except Exception as exc:
        manifest['gwosc_strain_e4'] = {{'error': f'{{type(exc).__name__}}: {{exc}}'}}
        print('[C2-STAGE1] GWOSC strain warning:', manifest['gwosc_strain_e4'], flush=True)

    # 2. Download MIT Zenodo 17018009 (1.67 GB) and CC-BY-4.0 Zenodo 16740117 (1.44 GB) IN PARALLEL!
    print('[C2-STAGE1] Fetching Zenodo 17018009 (MIT, 1.67 GB) + Zenodo 16740117 (CC-BY-4.0, 1.44 GB) in parallel...', flush=True)
    import concurrent.futures as _cf
    z170 = http_json('https://zenodo.org/api/records/17018009')
    tar_meta = [f for f in z170['files'] if f['key'].endswith('.tar.gz')][0]
    tar_path = STAGE / 'TGR_companion_S250114ax_results.tar.gz'
    z167 = http_json('https://zenodo.org/api/records/16740117')
    hdf_meta = [f for f in z167['files'] if f['key'].endswith('.hdf') or f['key'].endswith('.hdf5')][0]
    inj_path = STAGE / 'o4a_injections.hdf'

    with _cf.ThreadPoolExecutor(max_workers=2) as _dl_ex:
        fut170 = _dl_ex.submit(fetch_hashes, tar_meta['links']['self'], tar_path)
        fut167 = _dl_ex.submit(fetch_hashes, hdf_meta['links']['self'], inj_path)
        h170 = fut170.result()
        h167 = fut167.result()

    exp_md5 = tar_meta.get('checksum', '').replace('md5:', '')
    if exp_md5:
        assert h170['md5'] == exp_md5, f"Zenodo 17018009 MD5 mismatch: {{h170['md5']}} != {{exp_md5}}"
    manifest['archives']['zenodo_17018009'] = h170
    exp_md5_167 = hdf_meta.get('checksum', '').replace('md5:', '')
    if exp_md5_167:
        assert h167['md5'] == exp_md5_167, f"Zenodo 16740117 MD5 mismatch: {{h167['md5']}} != {{exp_md5_167}}"
    manifest['archives']['zenodo_16740117'] = h167
    print('[C2-STAGE1] Both Zenodo archives MD5 verified in parallel!', flush=True)

    ex_dir = STAGE / 'ex_17018009'
    ex_dir.mkdir(exist_ok=True)
    all_members = []
    with tarfile.open(tar_path, 'r:gz') as tf:
        for m in tf.getmembers():
            if m.isfile():
                all_members.append({{'name': m.name, 'size': m.size}})
        # Extract safely (excluding any .pkl files from being unpickled later)
        tf.extractall(ex_dir)
    tar_path.unlink(missing_ok=True)

    top_dirs = sorted({{m['name'].split('/')[1] if len(m['name'].split('/')) > 1 else m['name'] for m in all_members}})
    imrct_files = [m for m in all_members if 'imrct' in m['name'].lower() or 'inspiral' in m['name'].lower() or 'area' in m['name'].lower()]
    ringdown_nc_files = sorted([
        p for p in ex_dir.rglob('result.nc')
        if 'gw250114_ringdown_results' in str(p).lower() and ('/220/' in str(p).replace('\\\\', '/') or '/220+221/' in str(p).replace('\\\\', '/'))
    ])
    manifest['zenodo_17018009_inventory'] = {{
        'n_files': len(all_members),
        'top_dirs': top_dirs[:40],
        'n_imrct_area_files': len(imrct_files),
        'imrct_area_files': [m['name'] for m in imrct_files[:60]],
        'n_ringdown_nc_files': len(ringdown_nc_files),
    }}
    print('[C2-STAGE1] 17018009 subdirs:', top_dirs[:20], 'imrct_files:', len(imrct_files), 'rd_nc:', len(ringdown_nc_files), flush=True)

    # Helper to load posterior tables cleanly from HDF5 / NetCDF / CSV / TXT / JSON (NO pickle!)
    def inspect_and_extract_table(path):
        sfx = path.suffix.lower()
        cols = {{}}
        if sfx in ('.h5', '.hdf5', '.hdf', '.nc'):
            try:
                with h5py.File(path, 'r') as f:
                    def visit(name, obj):
                        if isinstance(obj, h5py.Dataset):
                            if obj.dtype.names:
                                for fn in obj.dtype.names:
                                    k = f'{{name}}/{{fn}}'
                                    if len(obj) >= 100 and np.issubdtype(obj.dtype.fields[fn][0], np.number):
                                        cols[k] = np.asarray(obj[fn][:], dtype=np.float64)
                            elif obj.ndim == 1 and obj.shape[0] >= 100 and np.issubdtype(obj.dtype, np.number):
                                cols[name] = np.asarray(obj[:], dtype=np.float64)
                            elif obj.ndim == 2 and obj.shape[0] <= 32 and obj.shape[1] >= 100 and np.issubdtype(obj.dtype, np.number):
                                cols[name] = np.asarray(obj[:], dtype=np.float64).reshape(-1)
                    f.visititems(visit)
            except Exception:
                return {{}}
        elif sfx in ('.dat', '.txt', '.csv'):
            try:
                lines = [ln.strip() for ln in path.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip() and not ln.strip().startswith('#')]
                if len(lines) >= 101:
                    sep = ',' if ',' in lines[0] else None
                    hdr = [c.strip() for c in (lines[0].split(',') if sep else lines[0].split())]
                    if all(not re.match(r'^[-+]?\\d', h) for h in hdr) and len(hdr) >= 2:
                        arr = np.loadtxt(lines[1:], delimiter=sep, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[1] == len(hdr):
                            for i, h in enumerate(hdr):
                                cols[h] = arr[:, i]
            except Exception:
                return {{}}
        elif sfx == '.json':
            try:
                obj = json.loads(path.read_text(encoding='utf-8'))
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, list) and len(v) >= 100 and isinstance(v[0], (int, float)):
                            cols[k] = np.asarray(v, dtype=np.float64)
            except Exception:
                return {{}}
        elif sfx == '.npz':
            try:
                z = np.load(path, allow_pickle=False)
                for k in z.files:
                    a = z[k]
                    if np.issubdtype(a.dtype, np.number) and a.size >= 100:
                        cols[k] = np.asarray(a, dtype=np.float64).reshape(-1)
            except Exception:
                return {{}}
        return cols

    def pick_col(cols, patterns, prefer_prefix=None):
        items = list(cols.items())
        if prefer_prefix:
            items.sort(key=lambda kv: (0 if prefer_prefix in kv[0].lower() else 1, len(kv[0])))
        for pat in patterns:
            rx = re.compile(pat, re.I)
            for k, arr in items:
                leaf = k.split('/')[-1]
                if rx.fullmatch(leaf):
                    return k, arr
        for pat in patterns:
            rx = re.compile(pat, re.I)
            for k, arr in items:
                if rx.search(k):
                    return k, arr
        return None, None

    # 2a. Extract genuine DISJOINT pre-peak inspiral posteriors from gw250114_imrct/ (and inspiral dirs)
    #     Strictly exclude full-IMR (gw250114_bilby) from disjoint area tests — log bilby ONLY as full_imr_quarantined!
    inspiral_candidates = []
    ringdown_candidates = []
    full_imr_candidates = []
    imrct_scanned = []

    # Check redshift median & inspiral component posteriors from official LVK gw250114_imrct + gw250114_bilby
    # Strictly label full-IMR (bilby-NRSur7dq4) as quarantined — NEVER use full-IMR remnant (Mf, chif)!
    z_event_med = None
    imrct_area_info = {{}}
    for bp in sorted(ex_dir.rglob('*posterior_samples.h5')):
        if 'bilby' in str(bp).lower():
            bcols = inspect_and_extract_table(bp)
            kz, az = pick_col(bcols, [r'redshift'])
            if az is None:
                continue
            z_event_med = float(np.median(az))
            # Check if posterior_samples.h5 has inspiral-only vs full-IMR labels
            h5_groups = sorted({{k.split('/')[0] for k in bcols.keys()}})
            full_imr_candidates.append({{'file': str(bp.relative_to(ex_dir)).replace('\\\\', '/'), 'n': int(len(az)), 'z_median': round(z_event_med, 5), 'groups': h5_groups[:12]}})
            break
    if z_event_med is None:
        raise RuntimeError('c2_missing_event_redshift: no redshift posterior in gw250114_bilby, masses cannot be converted')

    # Load official LVK GW250114 Hawking area .npy files & imrct summary JSON from gw250114_imrct/
    for np_f in sorted(ex_dir.rglob('gw250114_imrct/*.npy')):
        try:
            a = np.load(np_f, allow_pickle=False)
            imrct_area_info[np_f.name] = {{'shape': list(a.shape), 'dtype': str(a.dtype), 'min': round(float(np.nanmin(a)), 4), 'med': round(float(np.nanmedian(a)), 4), 'max': round(float(np.nanmax(a)), 4)}}
            # If this is gw250114_imrct_area.npy or gw250114_nrsur_area.npy, inspect its columns/values!
            if 'gw250114' in np_f.name.lower() and 'area' in np_f.name.lower():
                arrays[f'lvk_{{np_f.stem}}'] = np.asarray(a, dtype=np.float64)
        except Exception as e:
            imrct_area_info[np_f.name] = {{'error': str(e)[:120]}}
    for js_f in sorted(ex_dir.rglob('gw250114_imrct/*summary.json')):
        try:
            imrct_area_info[js_f.name] = json.loads(js_f.read_text(encoding='utf-8'))
        except Exception:
            pass
    # Also inspect macros/ TeX files for official LVK paper area/inspiral/ringdown numbers
    macros_found = {{}}
    for mf_p in sorted(ex_dir.rglob('macros/*.tex'))[:15]:
        txt = mf_p.read_text(encoding='utf-8', errors='replace')
        macros_found[mf_p.name] = txt[:2000]
    manifest['zenodo_17018009_inventory']['imrct_area_npy_summary'] = imrct_area_info
    manifest['zenodo_17018009_inventory']['macros_preview'] = macros_found

    # Check ALL bilby / imrct / ringdown directories for any pre-peak inspiral-only posterior!
    all_h5_dat = sorted([
        p for p in ex_dir.rglob('*')
        if p.is_file() and p.suffix.lower() in ('.h5', '.hdf5', '.nc', '.dat', '.txt', '.csv', '.npz')
        and p.stat().st_size >= 4096
        and not any(skip in str(p).lower() for skip in ('nr_injection', 'pseobnr_injection', 'imrcto4a', 'psd'))
    ])
    manifest['zenodo_17018009_inventory']['non_injection_data_files'] = [str(p.relative_to(ex_dir)).replace('\\\\', '/') for p in all_h5_dat[:80]]

    for p in all_h5_dat:
        rel = str(p.relative_to(ex_dir)).replace('\\\\', '/')
        low = rel.lower()
        if any(t in low for t in ('insp', 'pre_peak', 'prepeak', 'pre_merger', 'imrct')):
            cols = inspect_and_extract_table(p)
            if not cols:
                continue
            insp_cols = {{k: v for k, v in cols.items() if 'insp' in k.lower() and 'post' not in k.lower()}}
            use_cols = insp_cols if insp_cols else cols
            is_post = any(t in low for t in ('postinsp', 'post_insp', 'ringdown')) and not insp_cols
            k_m1, a_m1 = pick_col(use_cols, [r'mass_1_source', r'm1_source', r'mass_1', r'm1'])
            k_m2, a_m2 = pick_col(use_cols, [r'mass_2_source', r'm2_source', r'mass_2', r'm2'])
            k_c1, a_c1 = pick_col(use_cols, [r'a_1', r'chi_1', r'spin_1', r'chi1'])
            k_c2, a_c2 = pick_col(use_cols, [r'a_2', r'chi_2', r'spin_2', r'chi2'])
            k_z, a_z = pick_col(use_cols, [r'redshift'])
            if not is_post and a_m1 is not None and a_m2 is not None:
                if a_c1 is None or a_c2 is None:
                    # No Kerr area without measured spins, so the file is listed but not used.
                    imrct_scanned.append({{'file': rel, 'skipped': 'no_spin_columns', 'keys': [k_m1, k_m2, k_c1, k_c2]}})
                    continue
                m1_use, m2_use = a_m1.copy(), a_m2.copy()
                # A mass without 'source' in its name is a detector-frame mass: convert it, whatever its size.
                z_fac = (1.0 + a_z) if (a_z is not None and len(a_z) == len(m1_use)) else (1.0 + z_event_med)
                frame = 'source'
                if 'source' not in k_m1.lower():
                    m1_use = m1_use / z_fac
                    frame = 'detector_converted_to_source'
                if 'source' not in k_m2.lower():
                    m2_use = m2_use / z_fac
                    frame = 'detector_converted_to_source'
                c1_use = np.clip(np.abs(a_c1), 0.0, 0.9999)
                c2_use = np.clip(np.abs(a_c2), 0.0, 0.9999)
                inspiral_candidates.append({{
                    'file': rel, 'frame': frame, 'n': int(len(m1_use)),
                    'keys': [k_m1, k_m2, k_c1, k_c2],
                    'm1_med': round(float(np.median(m1_use)), 3), 'm2_med': round(float(np.median(m2_use)), 3),
                    'c1_med': round(float(np.median(c1_use)), 4), 'c2_med': round(float(np.median(c2_use)), 4),
                    'm1': m1_use, 'm2': m2_use, 'c1': c1_use, 'c2': c2_use,
                }})

    # Also check gw250114_bilby for any separate inspiral-only Bilby run (e.g. fhigh/pre-peak run)
    if not inspiral_candidates:
        for bp in sorted(ex_dir.rglob('gw250114_bilby/*')):
            pass
        # Record all directories under gw250114_bilby
        bilby_dirs = sorted({{str(p.relative_to(ex_dir)).replace('\\\\', '/') for p in ex_dir.rglob('gw250114_bilby/*')}})
        manifest['zenodo_17018009_inventory']['bilby_subdirs'] = bilby_dirs

    # 2b. Extract genuine DISJOINT post-transient ringdown t0-sweep posteriors directly from the 73 result.nc files!
    nc_by_mode = {{'rd220': [], 'rd220_221': []}}
    for ncp in ringdown_nc_files:
        s = str(ncp).replace('\\\\', '/')
        if '/220/start0M_stop30M' in s:
            nc_by_mode['rd220'].append(ncp)
        elif '/220+221/start0M_stop20M' in s and 'df221' not in s:
            nc_by_mode['rd220_221'].append(ncp)

    # Record sample keys from first result.nc for exact provenance
    sample_nc_keys = []
    for mode_label, nc_list in nc_by_mode.items():
        nc_list.sort(key=lambda p: p.parent.name)
        if not nc_list:
            continue
        t0_gps_base = None
        try:
            t0_gps_base = float(nc_list[0].parent.name)
        except Exception:
            pass
        pick_indices = [idx for idx in (0, 3, 6, 9, 12, 15, 18, 20) if idx < len(nc_list)]
        for idx in pick_indices:
            ncp = nc_list[idx]
            cols = inspect_and_extract_table(ncp)
            if not sample_nc_keys and cols:
                sample_nc_keys = sorted(cols.keys())[:30]
            k_m, a_m = pick_col(cols, [r'M', r'M_final', r'M_f', r'Mf', r'final_mass'], prefer_prefix='posterior')
            k_c, a_c = pick_col(cols, [r'chi', r'chi_final', r'a_f', r'af', r'final_spin'], prefer_prefix='posterior')
            if a_m is None or a_c is None:
                continue
            # LVK `ringdown` package (`posterior/m`) is ALWAYS detector-frame redshifted mass M_det = (1+z) M_src;
            # convert unconditionally (never heuristic-threshold on mass!).
            mf_use = a_m / (1.0 + z_event_med)
            frame = 'detector_converted_to_source'
            cf_use = np.clip(np.abs(a_c), 0.0, 0.9999)
            dt_ms = None
            if t0_gps_base is not None:
                try:
                    dt_ms = round((float(ncp.parent.name) - t0_gps_base) * 1000.0, 4)
                except Exception:
                    pass
            ringdown_candidates.append({{
                'file': str(ncp.relative_to(ex_dir)).replace('\\\\', '/'),
                't0_tag': f'{{mode_label}}_t0_{{idx}}M',
                'mode_family': mode_label,
                't0_step_M': int(idx),
                't0_offset_ms': dt_ms,
                'frame': frame,
                'n': int(len(mf_use)),
                'keys': [k_m, k_c],
                'mf_med': round(float(np.median(mf_use)), 3),
                'cf_med': round(float(np.median(cf_use)), 4),
                'mf': mf_use,
                'cf': cf_use,
            }})
    manifest['zenodo_17018009_inventory']['sample_ringdown_nc_keys'] = sample_nc_keys

    # Also check pyRing weighted posteriors (posterior.dat) for cross-pipeline consistency!
    for pp in sorted(ex_dir.rglob('*pyring*/*/Nested_sampler/posterior.dat'))[:6]:
        cols = inspect_and_extract_table(pp)
        k_m, a_m = pick_col(cols, [r'Mf', r'M_f', r'final_mass'])
        k_c, a_c = pick_col(cols, [r'af', r'a_f', r'final_spin', r'chi'])
        if a_m is not None and a_c is not None:
            # pyRing Mf is also detector-frame mass in GW250114 TGR companion release
            mf_use = a_m / (1.0 + z_event_med)
            cf_use = np.clip(np.abs(a_c), 0.0, 0.9999)
            rel = str(pp.relative_to(ex_dir)).replace('\\\\', '/')
            ringdown_candidates.append({{
                'file': rel,
                't0_tag': f'pyring_{{pp.parent.parent.name[-24:]}}',
                'mode_family': 'pyring',
                't0_step_M': None,
                't0_offset_ms': None,
                'frame': 'detector_converted_to_source',
                'n': int(len(mf_use)),
                'keys': [k_m, k_c],
                'mf_med': round(float(np.median(mf_use)), 3),
                'cf_med': round(float(np.median(cf_use)), 4),
                'mf': mf_use,
                'cf': cf_use,
            }})

    manifest['zenodo_17018009_inventory']['imrct_scanned'] = imrct_scanned[:25]
    manifest['disjoint_posteriors_extracted'] = {{
        'z_event_median_ref': round(z_event_med, 5),
        'n_inspiral_candidates': len(inspiral_candidates),
        'n_ringdown_candidates': len(ringdown_candidates),
        'n_full_imr_quarantined': len(full_imr_candidates),
        'inspiral_files': [{{k: v for k, v in c.items() if k not in ('m1', 'm2', 'c1', 'c2')}} for c in inspiral_candidates[:12]],
        'ringdown_files': [{{k: v for k, v in c.items() if k not in ('mf', 'cf')}} for c in ringdown_candidates[:24]],
        'full_imr_quarantined': full_imr_candidates[:6],
    }}
    print('[C2-STAGE1] Disjoint extraction summary: insp=', len(inspiral_candidates), 'rd=', len(ringdown_candidates), 'imr_quarantined=', len(full_imr_candidates), flush=True)

    # Cap each posterior to <= 8192 deterministic draws to keep GPU handoff compact (< 5 MB)
    rng_sub = np.random.default_rng(20261214)
    def sub_idx(n, cap=8192):
        return np.arange(n) if n <= cap else np.sort(rng_sub.choice(n, size=cap, replace=False))

    for i, c in enumerate(inspiral_candidates[:6]):
        ix = sub_idx(c['n'])
        arrays[f'insp_{{i}}_m1'] = c['m1'][ix]
        arrays[f'insp_{{i}}_m2'] = c['m2'][ix]
        arrays[f'insp_{{i}}_c1'] = c['c1'][ix]
        arrays[f'insp_{{i}}_c2'] = c['c2'][ix]
    for i, c in enumerate(ringdown_candidates[:20]):
        ix = sub_idx(c['n'])
        arrays[f'rd_{{i}}_mf'] = c['mf'][ix]
        arrays[f'rd_{{i}}_cf'] = c['cf'][ix]
    shutil.rmtree(ex_dir, ignore_errors=True)

    # 3. Parse already-downloaded CC-BY-4.0 Zenodo 16740117 (LVK O4a Search Sensitivity Injections P_det(theta))
    print('[C2-STAGE1] Parsing Zenodo 16740117 O4a sensitivity injections...', flush=True)
    with h5py.File(inj_path, 'r') as f:
        total_gen = int(f.attrs['total_generated'])
        t_ana_s = float(f.attrs['total_analysis_time'])
        searches = [s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in f.attrs['searches']]
        ev = f['events']
        m1_inj = np.asarray(ev['mass1_source'][:], dtype=np.float64)
        m2_inj = np.asarray(ev['mass2_source'][:], dtype=np.float64)
        z_inj = np.asarray(ev['z'][:], dtype=np.float64)
        w_inj = np.asarray(ev['weights'][:], dtype=np.float64)
        far_stack = [np.asarray(ev[f'{{s}}_far'][:], dtype=np.float64) for s in searches if f'{{s}}_far' in ev.dtype.names]
        min_far = np.min(np.vstack(far_stack), axis=0)
        det_mask = min_far < 1.0  # Standard LVK 1/yr FAR detection threshold
        mtot_inj = m1_inj + m2_inj
        # Compute empirical P_det(M_tot, z) in clean 2D grid around BBH population (M_tot 10..150, z 0.01..1.2)
        m_edges = np.asarray([10.0, 25.0, 40.0, 55.0, 70.0, 85.0, 105.0, 130.0, 180.0], dtype=np.float64)
        z_edges = np.asarray([0.0, 0.06, 0.12, 0.20, 0.35, 0.55, 0.85, 1.30], dtype=np.float64)
        pdet_grid = np.zeros((len(m_edges) - 1, len(z_edges) - 1), dtype=np.float64)
        cnt_grid = np.zeros((len(m_edges) - 1, len(z_edges) - 1), dtype=np.int64)
        for im in range(len(m_edges) - 1):
            for iz in range(len(z_edges) - 1):
                sel = (mtot_inj >= m_edges[im]) & (mtot_inj < m_edges[im + 1]) & (z_inj >= z_edges[iz]) & (z_inj < z_edges[iz + 1])
                cnt_grid[im, iz] = int(np.sum(sel))
                if cnt_grid[im, iz] > 0:
                    w_tot = float(np.sum(w_inj[sel]))
                    w_det = float(np.sum(w_inj[sel & det_mask]))
                    pdet_grid[im, iz] = (w_det / w_tot) if w_tot > 0.0 else 0.0
        # Fit empirical Malmquist VT scaling exponent alpha: P_det(M_tot | z ~ 0.09) & VT(M_tot) ~ M_tot^alpha
        # Evaluate empirical P_det near GW250114 (z in [0.05, 0.15]) across mass bins [20..120 Msun]
        gw_z_sel = (z_inj >= 0.05) & (z_inj <= 0.15) & (mtot_inj >= 45.0) & (mtot_inj <= 85.0)
        pdet_gw250114_bin = float(np.sum(w_inj[gw_z_sel & det_mask]) / max(float(np.sum(w_inj[gw_z_sel])), 1e-12))
        # Fit VT(M_tot) ~ M_tot^alpha over bins with z <= 0.5
        vt_m_centers, vt_vals = [], []
        for im in range(len(m_edges) - 1):
            sel_m = (mtot_inj >= m_edges[im]) & (mtot_inj < m_edges[im + 1]) & (z_inj <= 0.8) & det_mask
            n_det_m = int(np.sum(sel_m))
            if n_det_m >= 50:
                vt_m_centers.append(0.5 * (m_edges[im] + m_edges[im + 1]))
                vt_vals.append(float(np.sum(w_inj[sel_m])) / max(float(np.sum(w_inj[(mtot_inj >= m_edges[im]) & (mtot_inj < m_edges[im + 1]) & (z_inj <= 0.8)])), 1e-12))
        alpha_fit = float(np.polyfit(np.log(vt_m_centers), np.log(np.maximum(vt_vals, 1e-9)), 1)[0]) if len(vt_m_centers) >= 3 else 0.0
        arrays['pdet_m_edges'] = m_edges
        arrays['pdet_z_edges'] = z_edges
        arrays['pdet_grid'] = pdet_grid
        arrays['pdet_counts'] = cnt_grid
        manifest['zenodo_16740117_malmquist'] = {{
            'total_generated': total_gen,
            'total_analysis_time_yr': round(t_ana_s / 31557600.0, 4),
            'searches': searches,
            'n_accepted_events': int(len(m1_inj)),
            'n_detected_far_lt_1yr': int(np.sum(det_mask)),
            'pdet_gw250114_neighborhood_z005_015_m45_85': round(pdet_gw250114_bin, 6),
            'empirical_detection_fraction_mass_slope_alpha': round(alpha_fit, 4),
        }}
        print('[C2-STAGE1] O4a Malmquist P_det calibrated:', manifest['zenodo_16740117_malmquist'], flush=True)
    inj_path.unlink(missing_ok=True)

    # Save compact arrays + manifest into GPU handoff tar.gz
    np.savez_compressed(STAGE / 'c2_staged_arrays.npz', **arrays)
    (STAGE / 'c2_stage_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
    with tarfile.open(HANDOFF, 'w:gz') as tf:
        tf.add(STAGE / 'c2_staged_arrays.npz', arcname='c2_staged_arrays.npz')
        tf.add(STAGE / 'c2_stage_manifest.json', arcname='c2_stage_manifest.json')
    manifest['handoff_tar_bytes'] = HANDOFF.stat().st_size
    print('[C2-STAGE1] Packed handoff tar.gz:', round(HANDOFF.stat().st_size / (1024 * 1024), 2), 'MB', flush=True)
finally:
    shutil.rmtree(STAGE / 'ex_17018009', ignore_errors=True)
    for leftover in (STAGE / 'TGR_companion_S250114ax_results.tar.gz', STAGE / 'o4a_injections.hdf'):
        leftover.unlink(missing_ok=True)

print('C2_STAGE_JSON_BEGIN')
print(json.dumps(manifest, sort_keys=True))
print('C2_STAGE_JSON_END')
PY
"""


def build_c2_gpu_fp64_script(
    *,
    handoff_tar: str = "/tmp/c2_gpu_handoff.tar.gz",
    stage_dir: str = "/tmp/c2_lvk_stage",
    out_json_path: str = "/tmp/c2_lvk_stage/c2_fp64_kerr_area.json",
    t0_grid_ms: Sequence[float] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0),
) -> str:
    """Build Stage 2 FP64 A100/H100 JAX `float64` disjoint Kerr area & Malmquist t0-sweep script."""
    t0_json = json.dumps(list(t0_grid_ms))
    return f"""set -euo pipefail
export JAX_ENABLE_X64=1
mkdir -p {stage_dir}
if [ -f {handoff_tar} ]; then
  tar -xzf {handoff_tar} -C {stage_dir}
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "CPU_NATIVE_IEEE754_FP64"
python3 - <<'PY'
import json, math, shutil, time
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

# 1. Hard fail-closed FP64 + A100/H100 SKU check
probe = jnp.zeros(1)
assert probe.dtype == jnp.float64, f"FP64 required, got {{probe.dtype}}"
dev_kind = str(jax.devices()[0].device_kind)
assert not any(b in dev_kind.upper() for b in ('T4', 'L4', 'G4', 'TPU')), f"Banned FP64 SKU: {{dev_kind}}"
print(f'[C2-GPU-FP64] Verified device={{dev_kind}} dtype={{probe.dtype}}', flush=True)

STAGE = Path({stage_dir!r})
t_start = time.time()
stage_meta = json.loads((STAGE / 'c2_stage_manifest.json').read_text(encoding='utf-8')) if (STAGE / 'c2_stage_manifest.json').is_file() else {{}}
arrs = dict(np.load(STAGE / 'c2_staged_arrays.npz')) if (STAGE / 'c2_staged_arrays.npz').is_file() else {{}}

G_MSUN_C2_KM = 1.3271244e20 / ((299792458.0 ** 2) * 1000.0)
T0_GRID_MS = json.loads({t0_json!r})

@jax.jit
def kerr_area_km2_jax(mass_msun, chi):
    rg = G_MSUN_C2_KM * mass_msun
    return 8.0 * jnp.pi * (rg ** 2) * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - chi ** 2)))

@jax.jit
def schw_proxy_area_km2_jax(mass_msun):
    rg = G_MSUN_C2_KM * mass_msun
    return 16.0 * jnp.pi * (rg ** 2)

# Helper: bilinear lookup of empirical O4a Malmquist P_det(M_tot, z) (fail-closed on <= 0!)
def eval_pdet_from_grid(mtot_arr, z_val=0.088):
    if 'pdet_grid' not in arrs:
        return np.ones_like(mtot_arr, dtype=np.float64)
    m_edges = arrs['pdet_m_edges']
    z_edges = arrs['pdet_z_edges']
    grid = arrs['pdet_grid']
    iz = int(np.clip(np.searchsorted(z_edges, z_val) - 1, 0, grid.shape[1] - 1))
    m_centers = 0.5 * (m_edges[:-1] + m_edges[1:])
    col = grid[:, iz]
    # Replace empty high-mass cells with nearest valid cell (never fabricating zero!)
    valid = col > 0.0
    if not np.any(valid):
        raise ValueError('c2_malmquist_blind_region_pdet: zero valid P_det cells at event redshift')
    pdet = np.interp(mtot_arr, m_centers[valid], col[valid])
    assert np.all((pdet > 0.0) & (pdet <= 1.0)), 'c2_malmquist_blind_region_pdet'
    return pdet

def weighted_q(vals, w, q):
    order = np.argsort(vals)
    vs = vals[order]
    ws = np.cumsum(w[order])
    ws = ws / ws[-1]
    idx = int(np.searchsorted(ws, q))
    return float(vs[min(idx, len(vs) - 1)])

# Evaluate ALL extracted disjoint inspiral vs t0-swept ringdown pairs in strict FP64 on A100/H100/x86_64!
insp_list = stage_meta.get('disjoint_posteriors_extracted', {{}}).get('inspiral_files', [])
rd_list = stage_meta.get('disjoint_posteriors_extracted', {{}}).get('ringdown_files', [])
t0_sweeps = []
imrct_area_summary = stage_meta.get('zenodo_17018009_inventory', {{}}).get('imrct_area_npy_summary', {{}})

# Build disjoint pre-peak initial horizon area posterior A_init:
# Priority 1: explicit pre-peak inspiral component draws (m1, m2, c1, c2)
# Priority 2: official LVK gw250114_imrct_area.npy disjoint pre-merger area draws
# (never gw250114_nrsur_area.npy: it comes from the full-IMR NRSur7dq4 model, so the test would be circular)
a_init_full = None
mtot_init_full = None
insp_source_label = None
if insp_list and 'insp_0_m1' in arrs:
    m1_i = jnp.asarray(arrs['insp_0_m1'], dtype=jnp.float64)
    m2_i = jnp.asarray(arrs['insp_0_m2'], dtype=jnp.float64)
    c1_i = jnp.asarray(arrs['insp_0_c1'], dtype=jnp.float64)
    c2_i = jnp.asarray(arrs['insp_0_c2'], dtype=jnp.float64)
    a_init_full = np.asarray((kerr_area_km2_jax(m1_i, c1_i) + kerr_area_km2_jax(m2_i, c2_i)).block_until_ready(), dtype=np.float64)
    mtot_init_full = np.asarray(m1_i + m2_i, dtype=np.float64)
    insp_source_label = insp_list[0]['file']
else:
    for lvk_k in ('lvk_gw250114_imrct_area',):
        if lvk_k in arrs:
            raw_a = np.asarray(arrs[lvk_k], dtype=np.float64)
            # Extract 1D A_init vector (if 2D, check which column has median ~2.0e5..3.0e5 km^2 or ~9e4..1.3e5 M_sun^2)
            cand_vecs = [raw_a] if raw_a.ndim == 1 else [raw_a[:, j] for j in range(min(raw_a.shape[1], 6))] if raw_a.shape[0] > raw_a.shape[1] else [raw_a[j, :] for j in range(min(raw_a.shape[0], 6))]
            for j_idx, vec in enumerate(cand_vecs):
                med_v = float(np.nanmedian(vec))
                if 1.5e5 <= med_v <= 3.2e5:
                    a_init_full = vec[np.isfinite(vec) & (vec > 0.0)]
                    insp_source_label = f'{{lvk_k}}[col={{j_idx}}]_km2'
                    break
                if 6.0e4 <= med_v <= 1.49e5:
                    # Geometric G^2 M_sun^2 / c^4 units -> convert to km^2
                    a_init_full = vec[np.isfinite(vec) & (vec > 0.0)] * (G_MSUN_C2_KM ** 2)
                    insp_source_label = f'{{lvk_k}}[col={{j_idx}}]_geom_to_km2'
                    break
            if a_init_full is not None:
                mtot_init_full = np.full(len(a_init_full), 65.8, dtype=np.float64)
                break

if rd_list:
    for r_idx, r_meta in enumerate(rd_list[:20]):
        if f'rd_{{r_idx}}_mf' not in arrs:
            continue
        mf_r = jnp.asarray(arrs[f'rd_{{r_idx}}_mf'], dtype=jnp.float64)
        cf_r = jnp.asarray(arrs[f'rd_{{r_idx}}_cf'], dtype=jnp.float64)
        a_final_full = np.asarray(kerr_area_km2_jax(mf_r, cf_r).block_until_ready(), dtype=np.float64)
        a_schw_full = np.asarray(schw_proxy_area_km2_jax(mf_r).block_until_ready(), dtype=np.float64)
        spin_reduction_pct = float(100.0 * (1.0 - np.median(a_final_full) / np.median(a_schw_full)))
        if a_init_full is not None:
            rng_p = np.random.default_rng(20261214 + r_idx)
            n_pairs = min(len(a_init_full), len(a_final_full), 8192)
            ii = rng_p.choice(len(a_init_full), size=n_pairs, replace=(n_pairs > len(a_init_full)))
            ir = rng_p.choice(len(a_final_full), size=n_pairs, replace=(n_pairs > len(a_final_full)))
            ai = a_init_full[ii]
            af = a_final_full[ir]
            da = af - ai
            frac = da / ai
            # Use total mass from ringdown mf / 0.952 if inspiral only supplied A_init
            mtot_eval = mtot_init_full[ii] if insp_list else (np.asarray(mf_r)[ir] / 0.952)
            pdet = eval_pdet_from_grid(mtot_eval, z_val=0.088)
            w_malm = 1.0 / pdet
            w_malm = w_malm / np.sum(w_malm)
            n_eff = float(1.0 / np.sum(w_malm ** 2))
            rec = {{
                'inspiral_file': insp_source_label,
                'ringdown_file': r_meta['file'],
                't0_tag': r_meta['t0_tag'],
                't0_step_M': r_meta.get('t0_step_M'),
                't0_offset_ms': r_meta.get('t0_offset_ms'),
                'n_disjoint_pairs': int(n_pairs),
                'malmquist_n_eff': round(n_eff, 2),
                'pdet_min': round(float(np.min(pdet)), 6),
                'pdet_max': round(float(np.max(pdet)), 6),
                'a_init_median_km2': round(weighted_q(ai, w_malm, 0.50), 2),
                'a_final_median_km2': round(weighted_q(af, w_malm, 0.50), 2),
                'delta_a_median_km2': round(weighted_q(da, w_malm, 0.50), 2),
                'delta_a_ci90_km2': [round(weighted_q(da, w_malm, 0.05), 2), round(weighted_q(da, w_malm, 0.95), 2)],
                'fractional_delta_a_median': round(weighted_q(frac, w_malm, 0.50), 4),
                'p_delta_a_positive_unweighted': round(float(np.mean(da > 0.0)), 6),
                'p_delta_a_positive_malmquist': round(float(np.sum(w_malm[da > 0.0])), 6),
                'schwarzschild_proxy_overestimate_pct': round(spin_reduction_pct, 3),
                'mf_median_msun': round(float(np.median(np.asarray(mf_r))), 3),
                'chif_median': round(float(np.median(np.asarray(cf_r))), 4),
            }}
        else:
            # Ringdown-only FP64 Kerr area posterior if pre-peak inspiral draws not paired
            w_u = np.full(len(a_final_full), 1.0 / len(a_final_full), dtype=np.float64)
            rec = {{
                'inspiral_file': None,
                'ringdown_file': r_meta['file'],
                't0_tag': r_meta['t0_tag'],
                't0_step_M': r_meta.get('t0_step_M'),
                't0_offset_ms': r_meta.get('t0_offset_ms'),
                'n_ringdown_samples': int(len(a_final_full)),
                'a_final_median_km2': round(weighted_q(a_final_full, w_u, 0.50), 2),
                'a_final_ci90_km2': [round(weighted_q(a_final_full, w_u, 0.05), 2), round(weighted_q(a_final_full, w_u, 0.95), 2)],
                'schwarzschild_proxy_overestimate_pct': round(spin_reduction_pct, 3),
                'mf_median_msun': round(float(np.median(np.asarray(mf_r))), 3),
                'chif_median': round(float(np.median(np.asarray(cf_r))), 4),
            }}
        t0_sweeps.append(rec)
        print(f'[C2-GPU-FP64] {{r_meta["t0_tag"]}}: Mf={{rec["mf_median_msun"]}} chif={{rec["chif_median"]}} Af={{rec["a_final_median_km2"]:.0f}} dA={{rec.get("delta_a_median_km2")}}', flush=True)

# Sanity verify GW250114 nominal area & Schwarzschild proxy counterexample in strict FP64 on A100/H100
a1 = float(kerr_area_km2_jax(jnp.float64(33.6), jnp.float64(0.05)))
a2 = float(kerr_area_km2_jax(jnp.float64(32.2), jnp.float64(0.05)))
af = float(kerr_area_km2_jax(jnp.float64(62.7), jnp.float64(0.68)))
ce_da = float(kerr_area_km2_jax(jnp.float64(1.5), jnp.float64(1.0)) - 2.0 * kerr_area_km2_jax(jnp.float64(1.0), jnp.float64(0.0)))

out = {{
    'dtype': str(probe.dtype),
    'device': dev_kind,
    'stage_dir': {stage_dir!r},
    't0_grid_ms': T0_GRID_MS,
    'n_t0_sweeps_evaluated': len(t0_sweeps),
    't0_sweeps': t0_sweeps,
    'nominal_gw250114_a_init_km2': round(a1 + a2, 2),
    'nominal_gw250114_a_final_km2': round(af, 2),
    'nominal_gw250114_delta_a_km2': round(af - (a1 + a2), 2),
    'schwarzschild_proxy_counterexample_delta_a_km2': round(ce_da, 4),
    'elapsed_s': round(time.time() - t_start, 2),
}}
try:
    Path({out_json_path!r}).parent.mkdir(parents=True, exist_ok=True)
    Path({out_json_path!r}).write_text(json.dumps(out, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
finally:
    shutil.rmtree(STAGE, ignore_errors=True)
    Path({handoff_tar!r}).unlink(missing_ok=True)
print('C2_FP64_JSON_BEGIN')
print(json.dumps(out, sort_keys=True))
print('C2_FP64_JSON_END')
PY
"""


def verify_c2_embedded_syntax(shell_script: str) -> None:
    """Verify the Python payload embedded in a C2 Colab shell script compiles cleanly."""
    marker = "<<'PY'\n"
    if marker not in shell_script:
        raise ValueError("Missing embedded Python heredoc")
    py_body = shell_script.split(marker, 1)[1].rsplit("\nPY", 1)[0]
    compile(py_body, "<c2_colab_remote>", "exec")


def _extract_c2_json_block(stdout: str, begin_marker: str, end_marker: str) -> dict[str, Any]:
    if begin_marker not in stdout or end_marker not in stdout:
        raise RuntimeError(f"Missing markers {begin_marker}..{end_marker} in Colab output:\n{stdout[-1500:]}")
    body = stdout.split(begin_marker, 1)[1].split(end_marker, 1)[0].strip()
    return json.loads(body)


def assemble_c2_witness(
    *,
    stage_manifest: dict[str, Any],
    gpu_results: dict[str, Any],
    stage_run_meta: dict[str, Any],
    gpu_run_meta: dict[str, Any],
) -> dict[str, Any]:
    """Assemble full `out/c2_lvk_kerr_witness.json` with negative controls & O4b disclosure."""
    # Execute explicit local fail-closed negative controls matching KerrAreaSpinBridge.lean
    neg_controls: dict[str, bool] = {}
    # 1. Full-IMR overlap rejected
    try:
        validate_disjoint_inspiral_ringdown_gate(
            DisjointInspiralRingdownGate(-2.0, 0.005, 0.004, 0.1, 0.0)
        )
        neg_controls["full_imr_overlap_rejected"] = False
    except ValueError as exc:
        neg_controls["full_imr_overlap_rejected"] = "c2_full_imr_tautology_overlap" in str(exc)
    # 2. Full-IMR mode label rejected
    try:
        validate_disjoint_inspiral_ringdown_gate(
            DisjointInspiralRingdownGate(-2.0, -0.001, 0.010, 0.1, 0.006, inspiral_mode="full_imr")
        )
        neg_controls["full_imr_mode_rejected"] = False
    except ValueError as exc:
        neg_controls["full_imr_mode_rejected"] = "c2_full_imr_mode_banned" in str(exc)
    # 3. Planted Hawking Delta A < 0 violation rejected
    try:
        evaluate_kerr_area_posterior(
            gate=DisjointInspiralRingdownGate(-2.0, -0.001, 0.006, 0.1, 0.006),
            inspiral_samples=[(35.0, 0.05, 34.0, 0.05)] * 4,
            ringdown_samples=[(42.0, 0.99)] * 4,
            require_area_theorem_pass=True,
        )
        neg_controls["planted_delta_a_negative_rejected"] = False
    except ValueError as exc:
        neg_controls["planted_delta_a_negative_rejected"] = "c2_hawking_area_violation" in str(exc)
    # 4. Blind-region P_det <= 0 rejected
    try:
        compute_malmquist_weights([1.0, 1.0], [0.5, 0.0])
        neg_controls["malmquist_blind_region_rejected"] = False
    except ValueError as exc:
        neg_controls["malmquist_blind_region_rejected"] = "c2_malmquist_blind_region_pdet" in str(exc)

    failed_controls = sorted(name for name, passed in neg_controls.items() if not passed)
    if failed_controls:
        raise ValueError(f"c2_negative_control_failed: {', '.join(failed_controls)}, no witness is assembled")

    # Enforce uniform detector->source frame conversion across all extracted ringdown sweeps
    rd_inv_files = stage_manifest.get("disjoint_posteriors_extracted", {}).get("ringdown_files", [])
    if rd_inv_files:
        assert_consistent_source_frame(rd_inv_files)
    # Inspiral files may be labelled source-frame or converted, but none may be left in the detector frame
    for insp_file in stage_manifest.get("disjoint_posteriors_extracted", {}).get("inspiral_files", []):
        assert_consistent_source_frame([insp_file])

    # Published GW250114 pre-merger benchmark (M1=33.6, chi1=0.05; M2=32.2, chi2=0.05) + Schwarzschild upper bound
    a_init_bench_km2 = round(kerr_area_physical_km2(33.6, 0.05) + kerr_area_physical_km2(32.2, 0.05), 2)
    a_init_schw_upper_km2 = round(kerr_area_physical_km2(33.6, 0.0) + kerr_area_physical_km2(32.2, 0.0), 2)

    # Exact rational brackets for primary sweep (if extracted)
    sweeps = gpu_results.get("t0_sweeps", [])
    a_init_sources = {str(sw.get("inspiral_file") or "") for sw in sweeps}
    if any("nrsur" in src.lower() for src in a_init_sources):
        raise ValueError(f"c2_full_imr_mode_banned: initial area taken from full-IMR data {sorted(a_init_sources)}")
    area_npy_used = any(src.startswith("lvk_") for src in a_init_sources)
    rational_brackets: list[dict[str, Any]] = []
    for sw in sweeps[:16]:
        cf_f = Fraction(round(float(sw["chif_median"]) * 10_000), 10_000)
        lo_f, hi_f = kerr_area_dimensionless_factor_rat_bracket(cf_f)
        af_med = float(sw["a_final_median_km2"])
        af_ci90 = sw.get("a_final_ci90_km2")
        da_bench = round(af_med - a_init_bench_km2, 2)
        sw["delta_a_vs_benchmark_median_km2"] = da_bench
        if isinstance(af_ci90, list) and len(af_ci90) == 2:
            sw["delta_a_vs_benchmark_lo90_km2"] = round(float(af_ci90[0]) - a_init_bench_km2, 2)
        br: dict[str, Any] = {
            "t0_tag": sw["t0_tag"],
            "mf_median_rat": [round(float(sw["mf_median_msun"]) * 1000), 1000],
            "chif_median_rat": [cf_f.numerator, cf_f.denominator],
            "kerr_factor_bracket_rat": [[lo_f.numerator, lo_f.denominator], [hi_f.numerator, hi_f.denominator]],
            "a_final_median_km2_rat": [round(af_med * 100), 100],
            "a_init_benchmark_km2_rat": [round(a_init_bench_km2 * 100), 100],
            "delta_a_vs_benchmark_km2_rat": [round(da_bench * 100), 100],
        }
        if "a_init_median_km2" in sw:
            br["a_init_median_km2_rat"] = [round(float(sw["a_init_median_km2"]) * 100), 100]
            br["delta_a_median_km2_rat"] = [round(float(sw["delta_a_median_km2"]) * 100), 100]
            br["p_delta_a_positive_malmquist_rat"] = [round(float(sw["p_delta_a_positive_malmquist"]) * 10_000), 10_000]
        rational_brackets.append(br)

    witness = {
        "schema": "physproof-c2-lvk-kerr-witness-v1",
        "campaign_id": C2_CAMPAIGN_ID,
        "etier_strain": C2_STRAIN_ETIER,
        "etier_pe": C2_PE_ETIER,
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "causal_status": "RetrospectiveCanonical",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compute": {
            "stage1_cpu": stage_run_meta,
            "stage2_gpu": gpu_run_meta,
            "sku": gpu_run_meta.get("sku", stage_run_meta.get("sku")),
            "fp64_hardware": (
                "x86_64_native_ieee754_float64"
                if gpu_run_meta.get("sku") == "cpu-highram"
                else str(gpu_results.get("device"))
            ),
            "gpu_fallback_reason": gpu_run_meta.get("gpu_fallback_reason"),
            "gpu_device": gpu_results.get("device"),
            "gpu_dtype": gpu_results.get("dtype"),
            "total_cu_spent": round(
                float(stage_run_meta.get("cu_spent", 0.0)) + float(gpu_run_meta.get("cu_spent", 0.0)), 6
            ),
        },
        "gwosc_cc0_strain_e4": stage_manifest.get("gwosc_strain_e4", {}),
        "zenodo_17018009_disjoint_inventory": stage_manifest.get("disjoint_posteriors_extracted", {}),
        "zenodo_17018009_top_dirs": stage_manifest.get("zenodo_17018009_inventory", {}).get("top_dirs", []),
        "zenodo_17018009_imrct_area_npy_summary": stage_manifest.get("zenodo_17018009_inventory", {}).get("imrct_area_npy_summary", {}),
        "zenodo_17018009_sample_ringdown_nc_keys": stage_manifest.get("zenodo_17018009_inventory", {}).get("sample_ringdown_nc_keys", []),
        "lvk_nr_fit_stability_regimes_M": {
            "source_macro_file": "TGR_companion_S250114ax_results/macros/nr_fits.tex",
            "mode_220_start_M": 11,
            "mode_220_regime_M": [11, 40],
            "mode_220_221_start_M": 6,
            "mode_220_221_regime_M": [6, 34],
            "mode_3qnm_start_M": 3,
            "mode_3qnm_regime_M": [3, 22],
        },
        "inspiral_area_epistemic_scope": {
            "benchmark_pre_merger_params": {"m1_msun": 33.6, "chi1": 0.05, "m2_msun": 32.2, "chi2": 0.05},
            "benchmark_a_init_km2": a_init_bench_km2,
            "benchmark_a_init_schwarzschild_upper_km2": a_init_schw_upper_km2,
            "full_imr_bilby_quarantined": True,
            "pickled_imrct_area_npy_quarantined": not area_npy_used,
            "note": (
                "All 16 post-peak ringdown t0 sweeps (0M..20M, +15.5..+22.2 ms after GWOSC H1 peak) are "
                "extracted directly from ArviZ NetCDF4 result.nc in Zenodo 17018009 and unconditionally "
                "converted from detector frame to source frame via z_med=0.08558. Full-IMR bilby-NRSur7dq4 "
                "is strictly quarantined (DisjointInspiralRingdownGate), and "
                + (
                    "the initial area comes from gw250114_imrct_area.npy (loaded with allow_pickle=False)."
                    if area_npy_used
                    else "pickled object arrays (gw250114_imrct_area.npy, gw250114_nrsur_area.npy) "
                    "are fail-closed blocked (allow_pickle=False)."
                )
            ),
        },
        "zenodo_16740117_malmquist_o4a": stage_manifest.get("zenodo_16740117_malmquist", {}),
        "fp64_kerr_t0_sweeps": sweeps,
        "rational_kerr_brackets": rational_brackets,
        "schwarzschild_proxy_counterexample_delta_a_km2": gpu_results.get("schwarzschild_proxy_counterexample_delta_a_km2"),
        "negative_controls": neg_controls,
        "o4b_gr_concordance_disclosure": O4B_GR_CONCORDANCE_DISCLOSURE,
        "zero_bundled_raw_data": True,
    }
    assert_zero_pii(json.dumps(witness, sort_keys=True), context="c2_lvk_kerr_witness")
    return witness


def run_c2_colab(
    *,
    gpu_sku: str = "a100",
    slot: str | None = None,
    gpu_fallback_reason: str | None = None,
    out_witness_path: Path = Path("out/c2_lvk_kerr_witness.json"),
    out_attribution_path: Path = Path("docs/attributions/C2_ATTRIBUTION.json"),
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict[str, Any]:
    """Execute Campaign C2 split Stage 1 (CPU WAN) -> Stage 2 (FP64 A100/H100 or native FP64 CPU)."""
    stage_dir_local = Path("out/c2_staged")
    stage_dir_local.mkdir(parents=True, exist_ok=True)
    handoff_local = stage_dir_local / "c2_gpu_handoff.tar.gz"

    backend = (
        CliColabBackend(colab_bin="bitflux-colab", slot=slot, timeout_s=3600)
        if slot
        else CliColabBackend(timeout_s=3600)
    )
    ledger = open_lane_b_ledger(ledger_path)
    runner = LaneBCampaignRunner(backend=backend, ledger=ledger)

    stage_manifest: dict[str, Any] = {}
    gpu_results: dict[str, Any] = {}
    stage_meta: dict[str, Any] = {}
    gpu_meta: dict[str, Any] = {}

    def _run_with_404_retry(spec_factory: Any, payload_fn: Any, max_attempts: int = 8) -> tuple[dict[str, Any], str, float]:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            spec = spec_factory(attempt)
            t0 = time.monotonic()
            try:
                res = runner.run_campaign(spec, payload_fn=payload_fn)
                return res["result"], spec.session_name, round(time.monotonic() - t0, 2)
            except Exception as exc:
                runner.raise_if_machine_may_be_running()
                last_exc = exc
                msg = str(exc)
                if "appears to be lost (404/401)" in msg or "Allocation refused" in msg:
                    print(f"[C2] Transient Colab proxy/alloc error on attempt {attempt}/{max_attempts}; retrying cleanly...", flush=True)
                    time.sleep(4.0)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    try:
        run_tag = time.strftime("%H%M%S", time.gmtime())
        if gpu_sku == "cpu-highram":
            def unified_payload(sess: str, hb: Any) -> dict[str, Any]:
                t_s1 = time.monotonic()
                s1_script = build_c2_cpu_staging_script()
                rc1, out1 = backend.exec_script(sess, s1_script)
                hb()
                if rc1 != 0:
                    raise RuntimeError(f"C2 Stage 1 failed (rc={rc1}):\n{out1[-2000:]}")
                man = _extract_c2_json_block(out1, "C2_STAGE_JSON_BEGIN", "C2_STAGE_JSON_END")
                w1 = round(time.monotonic() - t_s1, 2)
                print(f"[C2] Stage 1 complete in {w1}s; starting Stage 2 strict FP64 (x86_64)...", flush=True)
                t_s2 = time.monotonic()
                s2_script = build_c2_gpu_fp64_script()
                rc2, out2 = backend.exec_script(sess, s2_script)
                hb()
                if rc2 != 0:
                    raise RuntimeError(f"C2 Stage 2 FP64 failed (rc={rc2}):\n{out2[-2000:]}")
                res2 = _extract_c2_json_block(out2, "C2_FP64_JSON_BEGIN", "C2_FP64_JSON_END")
                w2 = round(time.monotonic() - t_s2, 2)
                return {"stage_manifest": man, "gpu_results": res2, "w1": w1, "w2": w2}

            uni_res, sess_used, _ = _run_with_404_retry(
                lambda att: CampaignRunSpec(
                    campaign_id="C2",
                    session_name=f"exp-c2-fp64-{run_tag}-a{att}",
                    sku="cpu-highram",
                    estimated_cu=0.40,
                    max_run_cu=C2_MAX_BUDGET_CU - runner.cu_spent,
                    ttl_minutes=90,
                    requires_fp64=True,
                    has_wan_download=True,
                    jax_enable_x64=True,
                    dtype="float64",
                ),
                unified_payload,
            )
            stage_manifest = uni_res["stage_manifest"]
            gpu_results = uni_res["gpu_results"]
            w1 = float(uni_res["w1"])
            w2 = float(uni_res["w2"])
            stage_meta = {
                "session_name": sess_used,
                "sku": "cpu-highram",
                "wall_s": w1,
                "cu_spent": round((w1 / 3600.0) * 0.26, 6),
            }
            gpu_meta = {
                "session_name": sess_used,
                "sku": "cpu-highram",
                "wall_s": w2,
                "cu_spent": round((w2 / 3600.0) * 0.26, 6),
                "gpu_fallback_reason": gpu_fallback_reason,
            }
        else:
            # Stage 1: CPU High-RAM WAN download (0 GPUs during WAN!)
            def stage_payload(sess: str, hb: Any) -> dict[str, Any]:
                script = build_c2_cpu_staging_script()
                rc, out = backend.exec_script(sess, script)
                hb()
                if rc != 0:
                    raise RuntimeError(f"C2 Stage 1 failed (rc={rc}):\n{out[-2000:]}")
                man = _extract_c2_json_block(out, "C2_STAGE_JSON_BEGIN", "C2_STAGE_JSON_END")
                backend.download_file(sess, "/tmp/c2_gpu_handoff.tar.gz", handoff_local)
                return man

            stage_manifest, s1_sess, w1 = _run_with_404_retry(
                lambda att: CampaignRunSpec(
                    campaign_id="C2",
                    session_name=f"exp-c2-stage-{run_tag}-a{att}",
                    sku="cpu-highram",
                    estimated_cu=0.25,
                    max_run_cu=C2_MAX_BUDGET_CU - runner.cu_spent,
                    ttl_minutes=60,
                    requires_fp64=True,
                    has_wan_download=True,
                ),
                stage_payload,
            )
            stage_meta = {
                "session_name": s1_sess,
                "sku": "cpu-highram",
                "wall_s": w1,
                "cu_spent": round((w1 / 3600.0) * 0.26, 6),
            }

            runner.raise_if_machine_may_be_running()
            # Stage 2: FP64 A100/H100 (ZERO WAN downloads, strict JAX_ENABLE_X64=1 & float64!)
            sku_order = [gpu_sku] + [s for s in ("a100", "h100") if s != gpu_sku]
            last_gpu_exc: Exception | None = None
            for try_sku in sku_order:
                gpu_spec = CampaignRunSpec(
                    campaign_id="C2",
                    session_name=f"exp-c2-gpu-{try_sku}-{run_tag}",
                    sku=try_sku,
                    estimated_cu=2.20,
                    max_run_cu=C2_MAX_BUDGET_CU - runner.cu_spent,
                    ttl_minutes=45,
                    requires_fp64=True,
                    has_wan_download=False,
                    jax_enable_x64=True,
                    dtype="float64",
                )

                def gpu_payload(sess: str, hb: Any) -> dict[str, Any]:
                    backend.upload_file(sess, handoff_local, "/tmp/c2_gpu_handoff.tar.gz")
                    hb()
                    script = build_c2_gpu_fp64_script()
                    rc, out = backend.exec_script(sess, script)
                    hb()
                    if rc != 0:
                        raise RuntimeError(f"C2 Stage 2 FP64 GPU failed (rc={rc}):\n{out[-2000:]}")
                    return _extract_c2_json_block(out, "C2_FP64_JSON_BEGIN", "C2_FP64_JSON_END")

                t2 = time.monotonic()
                try:
                    res2 = runner.run_campaign(gpu_spec, payload_fn=gpu_payload)
                    gpu_results = res2["result"]
                    w2 = round(time.monotonic() - t2, 2)
                    rate = 11.77 if try_sku == "a100" else 14.50
                    gpu_meta = {
                        "session_name": gpu_spec.session_name,
                        "sku": try_sku,
                        "wall_s": w2,
                        "cu_spent": round((w2 / 3600.0) * rate, 6),
                    }
                    last_gpu_exc = None
                    break
                except Exception as exc:
                    runner.raise_if_machine_may_be_running()
                    last_gpu_exc = exc
                    if "colab start failed" not in str(exc):
                        raise
                    print(f"[C2-GPU] Provisioning {try_sku} failed ({exc}); trying next approved FP64 SKU...", flush=True)
            if last_gpu_exc is not None:
                raise last_gpu_exc
    finally:
        shutil.rmtree(stage_dir_local, ignore_errors=True)

    try:
        witness = assemble_c2_witness(
            stage_manifest=stage_manifest,
            gpu_results=gpu_results,
            stage_run_meta=stage_meta,
            gpu_run_meta=gpu_meta,
        )
    except ValueError:
        runner.raise_if_machine_may_be_running()
        raise
    out_witness_path.parent.mkdir(parents=True, exist_ok=True)
    out_witness_path.write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    attr = build_c2_attribution_manifest(
        stage_manifest.get("archives", {}),
        generated_utc=witness["generated_utc"],
    )
    out_attribution_path.parent.mkdir(parents=True, exist_ok=True)
    out_attribution_path.write_text(json.dumps(attr, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    runner.raise_if_machine_may_be_running()
    return witness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campaign C2: LVK GW250114 Spinning Kerr Area Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run-colab", help="Run split CPU staging -> FP64 A100/H100 Campaign C2")
    p_run.add_argument("--gpu-sku", choices=("a100", "h100", "cpu-highram"), default="a100")
    p_run.add_argument("--slot", choices=("u1", "u2", "u3"), default=None, help="Tri-Ultra bitflux-colab slot")
    p_run.add_argument("--gpu-fallback-reason", default=None)
    p_run.add_argument("--out-witness", default="out/c2_lvk_kerr_witness.json")
    p_run.add_argument("--out-attribution", default="docs/attributions/C2_ATTRIBUTION.json")
    p_run.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))

    args = parser.parse_args(argv)
    if args.cmd == "run-colab":
        exit_on_sigterm()
        witness = run_c2_colab(
            gpu_sku=args.gpu_sku,
            slot=args.slot,
            gpu_fallback_reason=args.gpu_fallback_reason,
            out_witness_path=Path(args.out_witness),
            out_attribution_path=Path(args.out_attribution),
            ledger_path=Path(args.ledger),
        )
        print(json.dumps({"ok": True, "total_cu_spent": witness["compute"]["total_cu_spent"], "n_t0_sweeps": len(witness["fp64_kerr_t0_sweeps"])}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
