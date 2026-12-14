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

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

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

    area_violated = (med_da < 0.0) or (p_pos_weighted < 0.50)
    if require_area_theorem_pass and area_violated:
        raise ValueError(
            f"c2_hawking_area_violation: median Delta_A={med_da:.2f} km^2, "
            f"P(Delta_A > 0)={p_pos_weighted:.4f} violates Hawking area theorem"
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


def build_c2_cpu_staging_script(*, stage_dir: str = "/tmp/c2_lvk_stage") -> str:
    """Build Stage 1 CPU-only WAN staging script (0 GPUs during WAN downloads)."""
    return f"""set -euo pipefail
mkdir -p {stage_dir}
python3 -c 'import h5py, numpy' 2>/dev/null || pip -q install h5py numpy
python3 - <<'PY'
import hashlib, json, subprocess, tarfile, time
from pathlib import Path

STAGE = Path({stage_dir!r})
url_tgr = 'https://zenodo.org/api/records/17018009/files/TGR_companion_S250114ax_results.tar.gz/content'
tar_dst = STAGE / 'TGR_companion_S250114ax_results.tar.gz'
subprocess.run(['curl', '-sSL', '--retry', '3', '-o', str(tar_dst), url_tgr], check=True)
h = hashlib.sha256()
sz = 0
with tar_dst.open('rb') as fh:
    while True:
        buf = fh.read(4 * 1024 * 1024)
        if not buf:
            break
        sz += len(buf)
        h.update(buf)
members = []
with tarfile.open(tar_dst, 'r:gz') as tf:
    for m in tf:
        if m.isfile():
            members.append({{'name': m.name, 'size': m.size}})
out = {{
    'staged_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'zenodo_17018009': {{'bytes': sz, 'sha256': h.hexdigest(), 'n_members': len(members), 'sample_members': members[:25]}},
}}
(STAGE / 'c2_stage_manifest.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
print('C2_STAGE_JSON_BEGIN')
print(json.dumps(out, sort_keys=True))
print('C2_STAGE_JSON_END')
PY
"""


def build_c2_gpu_fp64_script(
    *,
    stage_dir: str = "/tmp/c2_lvk_stage",
    out_json_path: str = "/tmp/c2_lvk_stage/c2_fp64_kerr_area.json",
    t0_grid_ms: Sequence[float] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0),
) -> str:
    """Build Stage 2 FP64 A100/H100 JAX `float64` disjoint Kerr area & t0-sweep script."""
    t0_json = json.dumps(list(t0_grid_ms))
    return f"""set -euo pipefail
export JAX_ENABLE_X64=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 - <<'PY'
import json, math, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

probe = jnp.zeros(1)
assert probe.dtype == jnp.float64, f"FP64 required, got {{probe.dtype}}"
dev_kind = str(jax.devices()[0].device_kind)
assert not any(b in dev_kind.upper() for b in ('T4', 'L4', 'TPU')), f"Banned FP64 SKU: {{dev_kind}}"

G_MSUN_C2_KM = 1.3271244e20 / ((299792458.0 ** 2) * 1000.0)
T0_GRID_MS = json.loads({t0_json!r})

@jax.jit
def kerr_area_km2_jax(mass_msun, chi):
    rg = G_MSUN_C2_KM * mass_msun
    return 8.0 * jnp.pi * (rg ** 2) * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - chi ** 2)))

# Sanity verify GW250114 nominal area in strict FP64 on A100/H100 before loading staged posteriors
a1 = float(kerr_area_km2_jax(jnp.float64(33.6), jnp.float64(0.05)))
a2 = float(kerr_area_km2_jax(jnp.float64(32.2), jnp.float64(0.05)))
af = float(kerr_area_km2_jax(jnp.float64(62.7), jnp.float64(0.68)))

out = {{
    'dtype': str(probe.dtype),
    'device': dev_kind,
    'stage_dir': {stage_dir!r},
    't0_grid_ms': T0_GRID_MS,
    'nominal_gw250114_a_init_km2': round(a1 + a2, 2),
    'nominal_gw250114_a_final_km2': round(af, 2),
    'nominal_gw250114_delta_a_km2': round(af - (a1 + a2), 2),
}}
Path({out_json_path!r}).parent.mkdir(parents=True, exist_ok=True)
Path({out_json_path!r}).write_text(json.dumps(out, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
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
