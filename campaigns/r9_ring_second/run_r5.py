#!/usr/bin/env python3
"""Standalone clean-room Stage-3 CLI runner (`RING-SECOND`) for PhysProof Round 9 R5 & ECHO.

Analyzes the rehearsal event (`GW150914`) and the 5 loudest mergers (`GW250114`, `GW250207`,
`GW230814`, `GW240920`, `GW241011`) strictly using our independent `independent_ring.py`
implementation (zero imports or reads from `campaigns/r9_ring/`).

Fail-closed Stage-3 blindness & freeze guards:
  - Real-data mode requires ALL of:
      `--allow-on-source`, `--data-dir <dir>`, `--frozen-plan-commit <sha>`, `--frozen-config <json>`
    and refuses to touch any HDF5 file otherwise.
  - `--synthetic` mode runs the entire pipeline on deterministically planted colored AR(2)
    signals without opening any GWOSC file, sets `epistemic_grade = "E0"`, and fails closed
    if combined with `--allow-on-source`.
  - Optional `--primary-receipt <json>` is read STRICTLY AFTER all independent `g` posteriors
    and echo statistics are computed, solely for calling `compare_r5_agreement`.

Epistemic ceiling: maximum grade `E3.5` on real GWOSC data (`E0` in `--synthetic` mode),
`kernel_authority == 0`, `computed_not_proved == True`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

# Allow direct invocation via `python3 campaigns/r9_ring_second/run_r5.py ...`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from campaigns.r9_ring_second import independent_ring as ring
from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER, assert_zero_pii

# Verbatim acknowledgment requested by https://gwosc.org/acknowledgement/
GWOSC_CREDIT_LINE = (
    "This research has made use of data or software obtained from the Gravitational Wave Open "
    "Science Center (gwosc.org), a service of the LIGO Scientific Collaboration, the Virgo "
    "Collaboration, and KAGRA. This material is based upon work supported by NSF's LIGO "
    "Laboratory which is a major facility fully funded by the National Science Foundation, as "
    "well as the Science and Technology Facilities Council (STFC) of the United Kingdom, the "
    "Max-Planck-Society (MPS), and the State of Niedersachsen/Germany for support of the "
    "construction of Advanced LIGO and construction and operation of the GEO600 detector. "
    "Additional support for Advanced LIGO was provided by the Australian Research Council. "
    "Virgo is funded, through the European Gravitational Observatory (EGO), by the French "
    "Centre National de Recherche Scientifique (CNRS), the Italian Istituto Nazionale di "
    "Fisica Nucleare (INFN) and the Dutch Nikhef, with contributions by institutions from "
    "Belgium, Germany, Greece, Hungary, Ireland, Japan, Monaco, Poland, Portugal, Spain. "
    "KAGRA is supported by Ministry of Education, Culture, Sports, Science and Technology "
    "(MEXT), Japan Society for the Promotion of Science (JSPS) in Japan; National Research "
    "Foundation (NRF) and Ministry of Science and ICT (MSIT) in Korea; Academia Sinica (AS) "
    "and National Science and Technology Council (NSTC) in Taiwan."
)

# Rehearsal first, then the 5 loudest mergers ordered quietest-to-loudest (GW250114 LAST)
DEFAULT_R5_EVENT_ORDER: tuple[str, ...] = (
    "GW150914",
    "GW241011_233834",
    "GW240920_124024",
    "GW230814_230901",
    "GW250207_115645",
    "GW250114_082203",
)

REAL_DATA_MIN_OFF_SOURCE_MARGIN_S = 64.0
REAL_DATA_MIN_E3_STRETCHES = 2000
ECHO_STRETCH_MIN_GAP_S = 0.25

_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GWOSC_URL_RE = re.compile(r"^https://gwosc\.org/")
_DET_FROM_FILENAME_RE = re.compile(r"^[HLVK]-([HLVK]1)_")

# Nominal published 1-sigma detector calibration uncertainties (amplitude frac, phase rad)
_NOMINAL_CAL_PRIORS: dict[str, tuple[float, float]] = {
    "H1": (0.02, math.radians(2.0)),
    "L1": (0.02, math.radians(2.0)),
    "V1": (0.025, math.radians(6.0)),
}
# Wide H1 astrophysical calibration prior for GW250207 under Option A (arXiv:2605.11703, 2611.07023)
_GW250207_OPTION_A_H1_CAL: tuple[float, float] = (0.20, math.radians(20.0))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_event_detectors_and_cal(
    ev: ring.SecondEventRef,
    gw250207_option: str,
) -> tuple[tuple[str, ...], dict[str, tuple[float, float]], dict[str, tuple[float, float]], bool, tuple[str, ...]]:
    """Return `(active_detectors, raw_cal_priors, rel_cal_priors, include_in_primary_sum, flags)`.

    Under a scale-and-phase-invariant global complex mode amplitude prior (Zellner), a common
    detector calibration shift `(dA_ref, dphi_ref)` is absorbed into the global mode amplitude,
    so only the `(K - 1)` relative calibration uncertainties referenced to the tightest-calibrated
    active detector (`cal_ref`) alter inter-detector coherence.
    """
    if gw250207_option not in ("option_a", "option_b"):
        raise ValueError(f"invalid gw250207_option={gw250207_option!r}; expected 'option_a' or 'option_b'")
    if ev.common_name == "GW250207_115645":
        if gw250207_option == "option_a":
            dets: tuple[str, ...] = ("L1", "V1", "H1")
            raw_cals = {
                "H1": _GW250207_OPTION_A_H1_CAL,
                "L1": _NOMINAL_CAL_PRIORS["L1"],
                "V1": _NOMINAL_CAL_PRIORS["V1"],
            }
            include_sum = True
            flags: tuple[str, ...] = ("TRAP4_H1_CALIBRATION_OPTION_A_WIDE_PRIOR",)
        else:
            dets = ("L1", "V1")
            raw_cals = {"L1": _NOMINAL_CAL_PRIORS["L1"], "V1": _NOMINAL_CAL_PRIORS["V1"]}
            include_sum = False
            flags = ("TRAP4_H1_CALIBRATION_UNCERTAIN", "OPTION_B_L1_V1_EXCLUDED_FROM_SUM")
    elif ev.common_name == "GW230814_230901":
        dets = ("L1",)
        raw_cals = {"L1": _NOMINAL_CAL_PRIORS["L1"]}
        include_sum = True
        flags = ("TRAP7_SINGLE_DETECTOR",)
    else:
        dets = tuple(ev.detectors)
        raw_cals = {d: _NOMINAL_CAL_PRIORS.get(d, (0.02, math.radians(2.0))) for d in dets}
        include_sum = ev.include_in_primary_sum_by_default
        flags = ev.trap_flags

    # Gauge-fix calibration reference to the tightest-calibrated active detector
    cal_ref = min(dets, key=lambda d: raw_cals[d][0] + raw_cals[d][1])
    sa_ref, sp_ref = raw_cals[cal_ref]
    rel_cals: dict[str, tuple[float, float]] = {}
    for d in dets:
        if d == cal_ref:
            rel_cals[d] = (0.0, 0.0)
        else:
            sa, sp = raw_cals[d]
            rel_cals[d] = (math.hypot(sa, sa_ref), math.hypot(sp, sp_ref))
    return dets, raw_cals, rel_cals, include_sum, flags


# ---------------------------------------------------------------------------
# 1. Fail-Closed Blindness / Freeze Validation & GWOSC HDF5 DQ/Inj Loading
# ---------------------------------------------------------------------------


def validate_run_guards(
    *,
    synthetic: bool,
    allow_on_source: bool,
    data_dir: Path | None,
    frozen_plan_commit: str | None,
    frozen_config: Path | None,
    cut_m: float,
    pre_cut_m: float,
    n_tones: int,
    gw250207_option: str,
    off_source_margin_s: float,
    n_e3: int,
) -> dict[str, Any]:
    """Fail-closed validation of Stage-3 blindness, freeze pin, and analysis parameters."""
    if not math.isfinite(cut_m) or cut_m < 0.0:
        raise ValueError(f"ring_second_invalid_cut_m: {cut_m} (must be finite and >= 0)")
    if not math.isfinite(pre_cut_m) or pre_cut_m < 0.0:
        raise ValueError(f"ring_second_invalid_pre_cut_m: {pre_cut_m} (must be finite and >= 0)")
    if n_tones not in (1, 2):
        raise ValueError(f"ring_second_invalid_n_tones: {n_tones} (must be 1 or 2)")
    if gw250207_option not in ("option_a", "option_b"):
        raise ValueError(f"ring_second_invalid_gw250207_option: {gw250207_option!r}")
    if not isinstance(n_e3, int) or n_e3 < 0:
        raise ValueError(f"ring_second_invalid_n_e3: {n_e3} (must be integer >= 0)")
    if not math.isfinite(off_source_margin_s) or off_source_margin_s < ring.MIN_EXCLUSION_HALF_WIDTH_S:
        raise ValueError(f"ring_second_invalid_off_source_margin_s: {off_source_margin_s}")

    if synthetic and allow_on_source:
        raise ValueError("ring_second_conflicting_flags: cannot combine --synthetic with --allow-on-source")

    if synthetic:
        return {
            "mode": "synthetic",
            "on_source_unlocked": False,
            "frozen_plan_commit": frozen_plan_commit or "synthetic-unfrozen",
            "frozen_config_basename": frozen_config.name if frozen_config is not None else None,
            "frozen_config_sha256": _sha256_file(frozen_config) if (frozen_config and frozen_config.is_file()) else None,
        }

    # Real GWOSC data mode: strictly fail-closed on every blindness & freeze gate
    if not allow_on_source:
        raise ValueError(
            "ring_second_blindness_guard: refusing to read GWOSC strain without explicit --allow-on-source"
        )
    if data_dir is None or not data_dir.is_dir():
        raise ValueError("ring_second_missing_data_dir: --data-dir must point to an existing directory")
    if not frozen_plan_commit or not _GIT_SHA_RE.match(frozen_plan_commit.strip().lower()):
        raise ValueError(
            "ring_second_missing_frozen_plan_commit: --frozen-plan-commit must be a 7-40 char lowercase git SHA"
        )
    if frozen_config is None or not frozen_config.is_file():
        raise ValueError(
            "ring_second_missing_frozen_config: --frozen-config must point to an existing frozen JSON config"
        )
    # Verify frozen config is valid JSON
    try:
        json.loads(frozen_config.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"ring_second_invalid_frozen_config_json: {exc}") from exc

    if off_source_margin_s < REAL_DATA_MIN_OFF_SOURCE_MARGIN_S:
        raise ValueError(
            f"ring_second_off_source_margin_too_small: {off_source_margin_s} < {REAL_DATA_MIN_OFF_SOURCE_MARGIN_S} s"
        )
    if n_e3 > 0 and n_e3 < REAL_DATA_MIN_E3_STRETCHES:
        raise ValueError(
            f"ring_second_e3_too_few_real_stretches: n_e3={n_e3} < {REAL_DATA_MIN_E3_STRETCHES}"
        )

    return {
        "mode": "real_gwosc",
        "on_source_unlocked": True,
        "frozen_plan_commit": frozen_plan_commit.strip().lower(),
        "frozen_config_basename": frozen_config.name,
        "frozen_config_sha256": _sha256_file(frozen_config),
    }


def _decode_shortnames(raw_names: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for item in raw_names:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="replace").strip())
        else:
            out.append(str(item).strip())
    return out


def compute_mask_veto_intervals(
    t0_gps: float,
    strain_len: int,
    fs_hz: float,
    *,
    dq_mask: Sequence[int] | None = None,
    dq_shortnames: Sequence[Any] | None = None,
    inj_mask: Sequence[int] | None = None,
    inj_shortnames: Sequence[Any] | None = None,
    dq_dt_s: float = 1.0,
    inj_dt_s: float = 1.0,
    dq_t0_gps: float | None = None,
    inj_t0_gps: float | None = None,
    nonfinite_seconds: Sequence[int] = (),
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Build exact GPS veto intervals from GWOSC `DQmask` (1=pass) and `Injmask` (1=no injection).

    Follows GWOSC HDF5 bitmask semantics:
      - `DQmask`: bit 1 means passing quality check (`DATA`, `CBC_CAT1`, `CBC_CAT2`, optional `CBC_CAT3`);
        if a bit is 0 for every second in a file while `DATA` is populated, treat that bit as
        unpopulated for that observing run rather than vetoing the entire file.
      - `Injmask`: bit 1 means NO hardware injection (`NO_CBC_HW_INJ`, `NO_BURST_HW_INJ`,
        `NO_DETCHAR_HW_INJ`); bit 0 means a hardware injection is active and is vetoed.
    """
    vetoes: list[tuple[float, float]] = []
    dq_bad_secs = 0
    inj_bad_secs = 0
    dq_checked_bits: list[str] = []
    inj_checked_bits: list[str] = []

    if dq_mask is not None and len(dq_mask) > 0:
        names = _decode_shortnames(dq_shortnames) if dq_shortnames is not None else [
            "DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3",
        ]
        # Required DQ bits in priority order
        wanted = ("DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3")
        req_mask = 0
        # Check which bits actually occur as 1 in the file
        any_bits = 0
        for v in dq_mask:
            any_bits |= int(v)
        for bit_idx, name in enumerate(names):
            if name in wanted:
                bit = 1 << bit_idx
                if name == "DATA" or (any_bits & bit):
                    req_mask |= bit
                    dq_checked_bits.append(name)
        if req_mask == 0:
            req_mask = 1
            dq_checked_bits.append("DATA")
        t_base = t0_gps if dq_t0_gps is None else float(dq_t0_gps)
        for idx, val in enumerate(dq_mask):
            if (int(val) & req_mask) != req_mask:
                dq_bad_secs += 1
                vetoes.append((t_base + idx * dq_dt_s, t_base + (idx + 1) * dq_dt_s))

    if inj_mask is not None and len(inj_mask) > 0:
        names = _decode_shortnames(inj_shortnames) if inj_shortnames is not None else [
            "NO_CBC_HW_INJ", "NO_BURST_HW_INJ", "NO_DETCHAR_HW_INJ", "NO_CW_HW_INJ", "NO_STOCH_HW_INJ",
        ]
        wanted_inj = ("NO_CBC_HW_INJ", "NO_BURST_HW_INJ", "NO_DETCHAR_HW_INJ")
        any_bits = 0
        for v in inj_mask:
            any_bits |= int(v)
        req_inj = 0
        for bit_idx, name in enumerate(names):
            if name in wanted_inj:
                bit = 1 << bit_idx
                if any_bits & bit:
                    req_inj |= bit
                    inj_checked_bits.append(name)
        t_base = t0_gps if inj_t0_gps is None else float(inj_t0_gps)
        if req_inj != 0:
            for idx, val in enumerate(inj_mask):
                if (int(val) & req_inj) != req_inj:
                    inj_bad_secs += 1
                    vetoes.append((t_base + idx * inj_dt_s, t_base + (idx + 1) * inj_dt_s))

    for sec_idx in nonfinite_seconds:
        vetoes.append((t0_gps + sec_idx, t0_gps + sec_idx + 1.0))

    # Merge contiguous/overlapping veto intervals
    vetoes.sort()
    merged: list[tuple[float, float]] = []
    for lo, hi in vetoes:
        if not merged or lo > merged[-1][1] + 1e-9:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))

    summary = {
        "dq_present": dq_mask is not None and len(dq_mask) > 0,
        "inj_present": inj_mask is not None and len(inj_mask) > 0,
        "dq_checked_bits": dq_checked_bits,
        "inj_checked_bits": inj_checked_bits,
        "dq_vetoed_seconds": dq_bad_secs,
        "inj_vetoed_seconds": inj_bad_secs,
        "nonfinite_vetoed_seconds": len(nonfinite_seconds),
        "n_merged_veto_intervals": len(merged),
        "duration_s": strain_len / fs_hz,
    }
    return merged, summary


def load_gwosc_hdf5_with_masks(
    hdf5_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[Any, float, float, list[tuple[float, float]], dict[str, Any]]:
    """Read GWOSC HDF5 strain, `DQmask`, and `Injmask` lazily via `h5py` with SHA-256 check."""
    if expected_sha256 is not None:
        if not _SHA256_RE.match(expected_sha256):
            raise ValueError(f"invalid expected_sha256={expected_sha256!r}")
        actual = _sha256_file(hdf5_path)
        if actual != expected_sha256:
            raise ValueError(f"ring_second_sha256_mismatch: expected={expected_sha256} actual={actual}")

    h5py = ring._lazy_import("h5py")
    if h5py is None:
        raise RuntimeError("ring_second_missing_h5py: install optional `h5py` to read GWOSC HDF5 files")
    np = ring._get_numpy(True)

    with h5py.File(hdf5_path, "r") as f:
        dset = f["strain/Strain"]
        strain = dset[()]
        xspacing = float(dset.attrs["Xspacing"])
        t0_gps = float(dset.attrs["Xstart"])
        if xspacing <= 0.0:
            raise ValueError(f"invalid Xspacing={xspacing}")
        fs_hz = 1.0 / xspacing

        dq_mask = None
        dq_names = None
        dq_dt = 1.0
        dq_t0 = t0_gps
        for dq_path, name_path in (
            ("quality/simple/DQmask", "quality/simple/DQShortnames"),
            ("quality/DQmask", "quality/DQShortnames"),
        ):
            if dq_path in f:
                ds_dq = f[dq_path]
                dq_mask = [int(v) for v in ds_dq[()]]
                dq_dt = float(ds_dq.attrs.get("Xspacing", 1.0))
                dq_t0 = float(ds_dq.attrs.get("Xstart", t0_gps))
                if name_path in f:
                    dq_names = list(f[name_path][()])
                break

        inj_mask = None
        inj_names = None
        inj_dt = 1.0
        inj_t0 = t0_gps
        for inj_path, name_path in (
            ("quality/injections/Injmask", "quality/injections/InjShortnames"),
            ("quality/Injmask", "quality/InjShortnames"),
        ):
            if inj_path in f:
                ds_inj = f[inj_path]
                inj_mask = [int(v) for v in ds_inj[()]]
                inj_dt = float(ds_inj.attrs.get("Xspacing", 1.0))
                inj_t0 = float(ds_inj.attrs.get("Xstart", t0_gps))
                if name_path in f:
                    inj_names = list(f[name_path][()])
                break

    # Detect any 1-second blocks with NaN/Inf strain
    nonfinite_secs: list[int] = []
    n_tot = len(strain)
    sec_step = max(1, int(round(fs_hz)))
    if np is not None:
        arr = np.asarray(strain, dtype=np.float64)
        bad_idx = np.flatnonzero(~np.isfinite(arr))
        if bad_idx.size > 0:
            nonfinite_secs = sorted({int(i // sec_step) for i in bad_idx})
            arr = np.where(np.isfinite(arr), arr, 0.0)
        strain_clean: Any = arr
    else:
        bad_s: set[int] = set()
        cleaned = [0.0] * n_tot
        for i, val in enumerate(strain):
            fv = float(val)
            if math.isfinite(fv):
                cleaned[i] = fv
            else:
                bad_s.add(i // sec_step)
        nonfinite_secs = sorted(bad_s)
        strain_clean = cleaned

    vetoes, mask_summary = compute_mask_veto_intervals(
        t0_gps,
        n_tot,
        fs_hz,
        dq_mask=dq_mask,
        dq_shortnames=dq_names,
        inj_mask=inj_mask,
        inj_shortnames=inj_names,
        dq_dt_s=dq_dt,
        inj_dt_s=inj_dt,
        dq_t0_gps=dq_t0,
        inj_t0_gps=inj_t0,
        nonfinite_seconds=nonfinite_secs,
    )
    return strain_clean, fs_hz, t0_gps, vetoes, mask_summary


def _detector_from_file_entry(fobj: Mapping[str, Any]) -> str | None:
    det = fobj.get("detector") or fobj.get("ifo")
    if isinstance(det, str) and det.strip():
        return det.strip().upper()
    fname = str(fobj.get("filename") or fobj.get("local_relpath") or "")
    m = _DET_FROM_FILENAME_RE.match(Path(fname).name)
    if m:
        return m.group(1)
    for cand in ("H1", "L1", "V1"):
        if f"-{cand}_" in fname or f"_{cand}_" in fname:
            return cand
    return None


def _resolve_manifest_files_for_event(
    manifest: Mapping[str, Any],
    ev: ring.SecondEventRef,
    active_detectors: Sequence[str],
    data_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Resolve downloaded, SHA-256-indexed GWOSC HDF5 files for one event from `manifest.json`."""
    events = manifest.get("events")
    if not isinstance(events, list):
        raise ValueError("ring_second_invalid_manifest: missing 'events' list")
    ev_entry: Mapping[str, Any] | None = None
    for item in events:
        if not isinstance(item, Mapping):
            continue
        cname = str(item.get("common_name") or "")
        sname = str(item.get("short_name") or "")
        if cname == ev.common_name or cname == ev.short_name or sname == ev.short_name:
            ev_entry = item
            break
    if ev_entry is None:
        raise KeyError(f"ring_second_event_not_in_manifest: {ev.common_name}")

    prefer_16k = ring.recommended_sample_rate_hz(ev.final_mass_det_msun) > 4096.0
    candidate_lists: list[Sequence[Any]] = []
    if prefer_16k:
        for k in ("strain_files_16k_4096", "strain_files_16khz", "strain_files_4k_4096", "strain_files"):
            if isinstance(ev_entry.get(k), list):
                candidate_lists.append(ev_entry[k])
    else:
        for k in ("strain_files_4k_4096", "strain_files", "strain_files_16k_4096"):
            if isinstance(ev_entry.get(k), list):
                candidate_lists.append(ev_entry[k])

    resolved: dict[str, dict[str, Any]] = {}
    for det in active_detectors:
        chosen: dict[str, Any] | None = None
        for flist in candidate_lists:
            for fobj in flist:
                if not isinstance(fobj, Mapping):
                    continue
                if _detector_from_file_entry(fobj) != det:
                    continue
                url = str(fobj.get("url") or "")
                if url and not _GWOSC_URL_RE.match(url):
                    raise ValueError(f"ring_second_untrusted_manifest_url: {url!r}")
                rel = fobj.get("local_relpath")
                if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
                    continue
                fpath = data_dir / rel
                if not fpath.is_file():
                    continue
                sha = fobj.get("sha256")
                if sha is not None and (not isinstance(sha, str) or not _SHA256_RE.match(sha)):
                    raise ValueError(f"ring_second_invalid_manifest_sha256: {det} {sha!r}")
                chosen = {
                    "detector": det,
                    "path": fpath,
                    "filename": Path(rel).name,
                    "sha256": sha,
                    "url": url,
                }
                break
            if chosen is not None:
                break
        if chosen is None:
            raise FileNotFoundError(
                f"ring_second_missing_strain_file: event={ev.common_name}, detector={det}"
            )
        resolved[det] = chosen
    return resolved


def _load_extra_vetoes_from_offsource_index(
    data_dir: Path,
    ev: ring.SecondEventRef,
    detector: str,
) -> list[tuple[float, float]]:
    """Defensively read any extra detector veto intervals from `offsource_index.json` if present."""
    idx_path = data_dir / "offsource_index.json"
    if not idx_path.is_file():
        return []
    try:
        payload = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, Mapping):
        return []
    ev_block: Any = None
    if isinstance(payload.get("events"), Mapping):
        ev_block = payload["events"].get(ev.common_name) or payload["events"].get(ev.short_name)
    elif isinstance(payload.get("events"), list):
        for item in payload["events"]:
            if isinstance(item, Mapping) and item.get("common_name") in (ev.common_name, ev.short_name):
                ev_block = item
                break
    else:
        ev_block = payload.get(ev.common_name) or payload.get(ev.short_name)
    if not isinstance(ev_block, Mapping):
        return []

    det_block = ev_block.get("detectors", {}).get(detector) if isinstance(ev_block.get("detectors"), Mapping) else ev_block.get(detector)
    raw_vetoes: list[Any] = []
    for container in (ev_block, det_block):
        if not isinstance(container, Mapping):
            continue
        for key in ("veto_intervals_gps", "vetoes_gps", "vetoes"):
            val = container.get(key)
            if isinstance(val, list):
                raw_vetoes.extend(val)
    out: list[tuple[float, float]] = []
    for v in raw_vetoes:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = float(v[0]), float(v[1])
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                out.append((lo, hi))
    return out


# ---------------------------------------------------------------------------
# 2. Independent Whitened Analytic Signal, Cross-Correlation & Sky Estimation
# ---------------------------------------------------------------------------


def detector_zenith_sky(detector: str, gps_s: float) -> tuple[float, float, float]:
    """Return `(ra_rad, dec_rad, psi_rad=0.0)` directly overhead (zenith) for a single detector."""
    if detector not in ring.DETECTOR_SITES:
        raise KeyError(f"unknown detector {detector!r}")
    vx, vy, vz = ring.DETECTOR_SITES[detector].vertex_m
    rad = math.sqrt(vx * vx + vy * vy + vz * vz)
    dec = math.asin(max(-1.0, min(1.0, vz / rad)))
    gha = math.atan2(-vy, vx)
    gmst = ring.gps_to_gmst_rad(gps_s)
    ra = (gmst - gha) % (2.0 * math.pi)
    return ra, dec, 0.0


def _interp_log_psd(
    freq_hz: float,
    psd_freqs: Sequence[float],
    psd_vals: Sequence[float],
) -> float:
    if freq_hz <= psd_freqs[0]:
        return max(float(psd_vals[0]), 1e-300)
    if freq_hz >= psd_freqs[-1]:
        return max(float(psd_vals[-1]), 1e-300)
    lo, hi = 0, len(psd_freqs) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if psd_freqs[mid] <= freq_hz:
            lo = mid
        else:
            hi = mid
    frac = (freq_hz - psd_freqs[lo]) / max(psd_freqs[hi] - psd_freqs[lo], 1e-300)
    lv0 = math.log(max(float(psd_vals[lo]), 1e-300))
    lv1 = math.log(max(float(psd_vals[hi]), 1e-300))
    return math.exp((1.0 - frac) * lv0 + frac * lv1)


def _whiten_and_analytic_bandpass(
    x: Sequence[float],
    fs_hz: float,
    psd_freqs: Sequence[float],
    psd_vals: Sequence[float],
    *,
    f_low_hz: float = 20.0,
    f_high_hz: float | None = None,
    use_numpy: bool = True,
) -> tuple[list[complex], float]:
    """Return `(analytic_whitened_series, band_sensitivity_inv_strain)` on a power-of-2 slice.

    Uses Hann-tapered FFT whitening against the strictly off-source Welch PSD and Hilbert analytic
    extension (`A(t) = z(t) + i H[z](t)`) so cross-correlation magnitudes are polarization-phase
    invariant.
    """
    n = len(x)
    if n < 32 or (n & (n - 1)) != 0:
        raise ValueError(f"slice length must be a power of 2 >= 32, got {n}")
    f_hi = min(0.85 * 0.5 * fs_hz, 1024.0) if f_high_hz is None else min(f_high_hz, 0.90 * 0.5 * fs_hz)
    f_lo = max(f_low_hz, 2.0 * fs_hz / n)
    if f_hi <= f_lo * 1.2:
        f_lo = max(2.0 * fs_hz / n, 0.1 * f_hi)

    # Light 10% Tukey taper to avoid edge ringing without damping the centered merger
    edge = max(4, n // 10)
    np = ring._get_numpy(use_numpy)
    df = fs_hz / n

    if np is not None:
        arr = np.asarray(x, dtype=np.float64)
        arr = arr - float(np.mean(arr))
        win = np.ones(n, dtype=np.float64)
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(edge, dtype=np.float64) / edge))
        win[:edge] = ramp
        win[-edge:] = ramp[::-1]
        spec = np.fft.rfft(arr * win)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
        psd_i = np.array([_interp_log_psd(float(f), psd_freqs, psd_vals) for f in freqs], dtype=np.float64)

        bp = np.zeros_like(freqs)
        in_band = (freqs >= f_lo) & (freqs <= f_hi)
        bp[in_band] = 1.0
        # Smooth cosine roll-on / roll-off (15% of band edge)
        roll_lo = max(df, 0.15 * f_lo)
        roll_hi = max(df, 0.10 * f_hi)
        m_lo = (freqs >= max(0.0, f_lo - roll_lo)) & (freqs < f_lo)
        bp[m_lo] = 0.5 * (1.0 + np.cos(math.pi * (f_lo - freqs[m_lo]) / roll_lo))
        m_hi = (freqs > f_hi) & (freqs <= f_hi + roll_hi)
        bp[m_hi] = 0.5 * (1.0 + np.cos(math.pi * (freqs[m_hi] - f_hi) / roll_hi))

        # Analytic whitening: double positive frequencies in full FFT, zero negative frequencies
        full_spec = np.zeros(n, dtype=np.complex128)
        scale = bp / np.sqrt(np.maximum(psd_i * (0.5 * fs_hz), 1e-300))
        w_pos = spec * scale
        full_spec[0] = w_pos[0]
        full_spec[1 : n // 2] = 2.0 * w_pos[1 : n // 2]
        full_spec[n // 2] = w_pos[n // 2]
        analytic = np.fft.ifft(full_spec)
        sens = float(np.sqrt(np.sum((bp * bp) / np.maximum(psd_i, 1e-300)) * df))
        return [complex(v) for v in analytic], max(sens, 1e-300)

    # Pure Python stdlib path
    mean_x = sum(float(v) for v in x) / n
    tapered = [0.0j] * n
    for i in range(n):
        w = 1.0
        if i < edge:
            w = 0.5 * (1.0 - math.cos(math.pi * i / edge))
        elif i >= n - edge:
            w = 0.5 * (1.0 - math.cos(math.pi * (n - 1 - i) / edge))
        tapered[i] = complex((float(x[i]) - mean_x) * w, 0.0)
    spec_py = ring._fft_radix2_stdlib(tapered, inverse=False)
    full_py = [0.0j] * n
    sens_sq = 0.0
    roll_lo = max(df, 0.15 * f_lo)
    roll_hi = max(df, 0.10 * f_hi)
    for k in range(n // 2 + 1):
        fk = k * df
        if f_lo <= fk <= f_hi:
            bp_k = 1.0
        elif max(0.0, f_lo - roll_lo) <= fk < f_lo:
            bp_k = 0.5 * (1.0 + math.cos(math.pi * (f_lo - fk) / roll_lo))
        elif f_hi < fk <= f_hi + roll_hi:
            bp_k = 0.5 * (1.0 + math.cos(math.pi * (fk - f_hi) / roll_hi))
        else:
            bp_k = 0.0
        if bp_k <= 0.0:
            continue
        p_k = _interp_log_psd(fk, psd_freqs, psd_vals)
        sens_sq += (bp_k * bp_k / p_k) * df
        sc = bp_k / math.sqrt(max(p_k * (0.5 * fs_hz), 1e-300))
        mult = 2.0 if 0 < k < n // 2 else 1.0
        full_py[k] = spec_py[k] * (mult * sc)
    analytic_py = ring._fft_radix2_stdlib(full_py, inverse=True)
    return analytic_py, max(math.sqrt(sens_sq), 1e-300)


def _smoothed_envelope_peak_index(
    analytic: Sequence[complex],
    idx_lo: int,
    idx_hi: int,
    half_win: int = 3,
) -> int:
    n = len(analytic)
    e2 = [z.real * z.real + z.imag * z.imag for z in analytic]
    best_i = max(0, min(n - 1, idx_lo))
    best_v = -1.0
    for i in range(max(0, idx_lo), min(n, idx_hi + 1)):
        a = max(0, i - half_win)
        b = min(n, i + half_win + 1)
        val = sum(e2[a:b]) / (b - a)
        if val > best_v:
            best_v = val
            best_i = i
    return best_i


def _triangulate_sky_from_observables(
    detectors: Sequence[str],
    ref_det: str,
    gps_s: float,
    dt_meas: Mapping[str, float],
    amp_ratio_meas: Mapping[str, float],
    cos_dphi_meas: Mapping[str, float],
) -> tuple[float, float, float, dict[str, tuple[float, float, float]]]:
    """Fibonacci-sphere + tangent refinement sky solver from `(dt_meas, amp_ratio, cos_dphi)`."""
    if len(detectors) == 1:
        ra, dec, psi = detector_zenith_sky(ref_det, gps_s)
        resp = {
            ref_det: ring.antenna_response_and_delay(
                ref_det, ra_rad=ra, dec_rad=dec, psi_rad=psi, gps_s=gps_s, ref_detector=ref_det
            )
        }
        return ra, dec, psi, resp

    def eval_loss(ra: float, dec: float) -> float:
        r_ref = ring.antenna_response_and_delay(
            ref_det, ra_rad=ra, dec_rad=dec, psi_rad=0.0, gps_s=gps_s, ref_detector=ref_det
        )
        n_ref = math.hypot(r_ref[0], r_ref[1])
        if n_ref < 1e-4:
            return 1e12
        loss = 0.0
        net_f2 = n_ref * n_ref
        for d in detectors:
            if d == ref_det:
                continue
            fp, fx, dt_mod = ring.antenna_response_and_delay(
                d, ra_rad=ra, dec_rad=dec, psi_rad=0.0, gps_s=gps_s, ref_detector=ref_det
            )
            nd = math.hypot(fp, fx)
            net_f2 += nd * nd
            loss += ((dt_mod - dt_meas[d]) / 0.0005) ** 2
            loss += ((nd / n_ref - amp_ratio_meas[d]) / 0.35) ** 2
            if nd > 1e-4:
                c_mod = (r_ref[0] * fp + r_ref[1] * fx) / (n_ref * nd)
                loss += ((c_mod - cos_dphi_meas[d]) / 0.35) ** 2
        loss -= 0.1 * math.log(max(net_f2, 1e-8))
        return loss

    golden = math.pi * (3.0 - math.sqrt(5.0))
    n_sky = 1200
    best_loss = math.inf
    best_ra, best_dec = 0.0, 0.0
    for k in range(n_sky):
        z = 1.0 - 2.0 * (k + 0.5) / n_sky
        dec = math.asin(max(-1.0, min(1.0, z)))
        ra = (k * golden) % (2.0 * math.pi)
        loss = eval_loss(ra, dec)
        if loss < best_loss:
            best_loss = loss
            best_ra, best_dec = ra, dec

    for step in (0.08, 0.02, 0.005):
        ra0, dec0 = best_ra, best_dec
        for ira in range(-4, 5):
            for idec in range(-4, 5):
                ra = (ra0 + ira * step) % (2.0 * math.pi)
                dec = max(-0.499 * math.pi, min(0.499 * math.pi, dec0 + idec * step))
                loss = eval_loss(ra, dec)
                if loss < best_loss:
                    best_loss = loss
                    best_ra, best_dec = ra, dec

    # Fix polarization gauge psi cleanly so F_{+,ref} > 0, F_{x,ref} == 0
    fp0, fx0, _ = ring.antenna_response_and_delay(
        ref_det, ra_rad=best_ra, dec_rad=best_dec, psi_rad=0.0, gps_s=gps_s, ref_detector=ref_det
    )
    psi_gauge = (-0.5 * math.atan2(fx0, fp0)) % math.pi
    responses = {
        d: ring.antenna_response_and_delay(
            d, ra_rad=best_ra, dec_rad=best_dec, psi_rad=psi_gauge, gps_s=gps_s, ref_detector=ref_det
        )
        for d in detectors
    }
    return best_ra, best_dec, psi_gauge, responses


def estimate_sky_and_delays_from_strain(
    slices_by_det: Mapping[str, Sequence[float]],
    t_slice_start_by_det: Mapping[str, float],
    psd_by_det: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    fs_hz: float,
    gps_catalog_s: float,
    *,
    search_half_s: float = 0.12,
    corr_pre_s: float = 0.08,
    corr_post_s: float = 0.04,
    f_low_hz: float = 20.0,
    f_high_hz: float | None = None,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Independently estimate merger peak time, inter-detector delays, and sky antenna factors.

    For single-detector events (e.g. `GW230814`), uses the detector zenith `(ra, dec, psi=0)` and
    whitened analytic envelope peak time. For multi-detector events, uses complex analytic whitened
    cross-correlation restricted to physical light-travel bounds plus Fibonacci-sphere triangulation.
    """
    dets = list(slices_by_det.keys())
    if not dets:
        raise ValueError("estimate_sky_and_delays_from_strain requires at least one detector")
    ref = dets[0]

    analytic_by_det: dict[str, list[complex]] = {}
    sens_by_det: dict[str, float] = {}
    for d in dets:
        pf, pv = psd_by_det[d]
        a_d, s_d = _whiten_and_analytic_bandpass(
            slices_by_det[d], fs_hz, pf, pv, f_low_hz=f_low_hz, f_high_hz=f_high_hz, use_numpy=use_numpy
        )
        analytic_by_det[d] = a_d
        sens_by_det[d] = s_d

    n_ref = len(analytic_by_det[ref])
    t0_ref = float(t_slice_start_by_det[ref])
    idx_cat = int(round((gps_catalog_s - t0_ref) * fs_hz))
    half_srch = int(round(search_half_s * fs_hz))
    idx_peak_ref = _smoothed_envelope_peak_index(
        analytic_by_det[ref], idx_cat - half_srch, idx_cat + half_srch, half_win=max(1, int(round(0.0015 * fs_hz)))
    )

    if len(dets) == 1:
        t_peak_ref = t0_ref + idx_peak_ref / fs_hz
        ra, dec, psi, responses = _triangulate_sky_from_observables(
            dets, ref, t_peak_ref, {ref: 0.0}, {ref: 1.0}, {ref: 1.0}
        )
        return {
            "method": "single_detector_zenith",
            "ref_detector": ref,
            "t_peak_ref_gps": t_peak_ref,
            "ra_rad": ra,
            "dec_rad": dec,
            "psi_rad": psi,
            "dt_measured_s": {ref: 0.0},
            "dt_model_s": {ref: 0.0},
            "amp_ratio_measured": {ref: 1.0},
            "cos_dphi_measured": {ref: 1.0},
            "responses": responses,
        }

    # Multi-detector complex analytic cross-correlation within physical light-travel bounds
    w_lo = max(0, idx_peak_ref - int(round(corr_pre_s * fs_hz)))
    w_hi = min(n_ref, idx_peak_ref + int(round(corr_post_s * fs_hz)))
    if w_hi - w_lo < 16:
        w_lo = max(0, idx_peak_ref - 16)
        w_hi = min(n_ref, idx_peak_ref + 16)
    a_ref_win = analytic_by_det[ref][w_lo:w_hi]
    norm_ref = math.sqrt(sum(z.real * z.real + z.imag * z.imag for z in a_ref_win))
    norm_ref = max(norm_ref, 1e-300)

    dt_meas: dict[str, float] = {ref: 0.0}
    amp_ratio_meas: dict[str, float] = {ref: 1.0}
    cos_dphi_meas: dict[str, float] = {ref: 1.0}
    cc_peak_abs: dict[str, float] = {ref: 1.0}

    np = ring._get_numpy(use_numpy)
    a_ref_arr = np.asarray(a_ref_win, dtype=np.complex128) if np is not None else None
    ref_v = ring.DETECTOR_SITES[ref].vertex_m
    for d in dets[1:]:
        dv = ring.DETECTOR_SITES[d].vertex_m
        dist_m = math.sqrt(sum((dv[k] - ref_v[k]) ** 2 for k in range(3)))
        tau_max_s = dist_m / ring.C_SI + 0.0015
        max_lag = int(math.ceil(tau_max_s * fs_hz))
        t0_d = float(t_slice_start_by_det[d])
        idx_gps_shift = int(round((t0_ref - t0_d) * fs_hz))
        a_d = analytic_by_det[d]
        n_d = len(a_d)
        win_len = len(a_ref_win)
        a_d_arr = np.asarray(a_d, dtype=np.complex128) if np is not None else None

        lag_vals: list[tuple[int, complex, float]] = []
        best_pos = 0
        best_mag = -1.0
        for lag in range(-max_lag, max_lag + 1):
            start_d = w_lo + idx_gps_shift + lag
            end_d = start_d + win_len
            if start_d < 0 or end_d > n_d:
                continue
            if np is not None and a_ref_arr is not None and a_d_arr is not None:
                seg_d = a_d_arr[start_d:end_d]
                acc = complex(np.vdot(a_ref_arr, seg_d))
                norm_d_sq = float(np.real(np.vdot(seg_d, seg_d)))
            else:
                acc = 0.0j
                norm_d_sq = 0.0
                for k in range(win_len):
                    zd = a_d[start_d + k]
                    zr = a_ref_win[k]
                    acc += zr.conjugate() * zd
                    norm_d_sq += zd.real * zd.real + zd.imag * zd.imag
            mag = abs(acc) / (norm_ref * math.sqrt(max(norm_d_sq, 1e-300)))
            lag_vals.append((lag, acc, mag))
            if mag > best_mag:
                best_mag = mag
                best_pos = len(lag_vals) - 1

        if not lag_vals:
            dt_meas[d] = 0.0
            amp_ratio_meas[d] = 1.0
            cos_dphi_meas[d] = 1.0
            cc_peak_abs[d] = 0.0
            continue

        lag_i, acc_best, mag_best = lag_vals[best_pos]
        # 3-point parabolic sub-sample refinement
        delta_sub = 0.0
        if 0 < best_pos < len(lag_vals) - 1:
            y_l = lag_vals[best_pos - 1][2]
            y_c = mag_best
            y_r = lag_vals[best_pos + 1][2]
            denom = y_l - 2.0 * y_c + y_r
            if denom < -1e-12:
                delta_sub = max(-0.5, min(0.5, 0.5 * (y_l - y_r) / denom))

        # Exact GPS delay: sample index lag_i+delta_sub corresponds to t_d - t_ref
        dt_d = (lag_i + delta_sub) / fs_hz + (t0_d + idx_gps_shift / fs_hz - t0_ref)
        dt_meas[d] = dt_d
        cc_peak_abs[d] = mag_best
        cos_dphi_meas[d] = acc_best.real / max(abs(acc_best), 1e-300)

        # Noise-normalized physical strain amplitude ratio |F_d| / |F_ref|
        start_best = w_lo + idx_gps_shift + lag_i
        norm_d = math.sqrt(
            sum(z.real * z.real + z.imag * z.imag for z in a_d[start_best : start_best + win_len])
        )
        amp_ratio_meas[d] = (norm_d / sens_by_det[d]) / max(norm_ref / sens_by_det[ref], 1e-300)

    # Refine coherent network peak time around idx_peak_ref +- 0.025 s
    net_half = max(4, int(round(0.025 * fs_hz)))
    hw = max(1, int(round(0.0015 * fs_hz)))
    best_net_i = idx_peak_ref
    best_net_e = -1.0
    for i in range(max(hw, idx_peak_ref - net_half), min(n_ref - hw, idx_peak_ref + net_half + 1)):
        e_sum = 0.0
        for d in dets:
            a_d = analytic_by_det[d]
            t0_d = float(t_slice_start_by_det[d])
            t_gps = t0_ref + i / fs_hz + dt_meas[d]
            j_c = int(round((t_gps - t0_d) * fs_hz))
            if hw <= j_c < len(a_d) - hw:
                e_sum += sum(z.real * z.real + z.imag * z.imag for z in a_d[j_c - hw : j_c + hw + 1]) / (2 * hw + 1)
        if e_sum > best_net_e:
            best_net_e = e_sum
            best_net_i = i
    t_peak_ref = t0_ref + best_net_i / fs_hz

    ra, dec, psi, responses = _triangulate_sky_from_observables(
        dets, ref, t_peak_ref, dt_meas, amp_ratio_meas, cos_dphi_meas
    )
    dt_model = {d: responses[d][2] for d in dets}
    return {
        "method": "whitened_analytic_xcorr_triangulation",
        "ref_detector": ref,
        "t_peak_ref_gps": t_peak_ref,
        "ra_rad": ra,
        "dec_rad": dec,
        "psi_rad": psi,
        "dt_measured_s": dt_meas,
        "dt_model_s": dt_model,
        "cc_peak_abs": cc_peak_abs,
        "amp_ratio_measured": amp_ratio_meas,
        "cos_dphi_measured": cos_dphi_meas,
        "responses": responses,
    }


# ---------------------------------------------------------------------------
# 3. Single-Event Independent AREA + ECHO Pipeline (Real GWOSC & Synthetic)
# ---------------------------------------------------------------------------


def _extract_non_overlapping_stretches(
    off_segments: Sequence[Sequence[float]],
    off_windows_gps: Sequence[tuple[float, float]],
    fs_hz: float,
    win_samples: int,
    n_needed: int,
    *,
    min_gap_s: float = ECHO_STRETCH_MIN_GAP_S,
) -> tuple[list[Any], list[tuple[float, float]]]:
    """Extract `n_needed` strictly non-overlapping off-source stretches separated by `>= min_gap_s`."""
    gap_samples = int(math.ceil(min_gap_s * fs_hz))
    stride = win_samples + gap_samples
    win_dur_s = win_samples / fs_hz
    stretches: list[Any] = []
    intervals: list[tuple[float, float]] = []
    for seg, (w_lo, _w_hi) in zip(off_segments, off_windows_gps):
        seg_len = len(seg)
        pos = 0
        while pos + win_samples <= seg_len and len(stretches) < n_needed:
            stretches.append(seg[pos : pos + win_samples])
            t_s = w_lo + pos / fs_hz
            intervals.append((t_s, t_s + win_dur_s))
            pos += stride
        if len(stretches) >= n_needed:
            break
    if len(stretches) < n_needed:
        raise ValueError(
            f"ring_second_insufficient_e3_stretches: extracted {len(stretches)} < requested {n_needed}"
        )
    return stretches, intervals


def _select_remnant_posterior_subset(
    pre_samples: Sequence[ring.PreMergerPosteriorSample],
    max_samples: int = 12,
) -> list[tuple[float, float, float]]:
    """Select top weighted pre-peak GR remnant `(M_f, chi_f, weight)` samples for echo marginalization."""
    ranked = sorted(pre_samples, key=lambda s: s.weight, reverse=True)
    kept = [s for s in ranked[:max_samples] if s.weight > 1e-12]
    if not kept:
        kept = ranked[:1]
    tot_w = sum(s.weight for s in kept)
    return [(s.mf_pred_msun, s.chif_pred, s.weight / tot_w) for s in kept]


def _run_event_core(
    ev: ring.SecondEventRef,
    *,
    active_detectors: Sequence[str],
    cal_priors: Mapping[str, tuple[float, float]],
    include_in_primary_sum: bool,
    event_flags: tuple[str, ...],
    fs_hz: float,
    merger_slices_by_det: Mapping[str, Sequence[float]],
    merger_t0_by_det: Mapping[str, float],
    psd_by_det: Mapping[str, tuple[list[float], list[float]]],
    e3_stretches: Sequence[Sequence[float]],
    e3_intervals_gps: Sequence[tuple[float, float]],
    cut_m: float,
    pre_cut_m: float,
    n_tones: int,
    n_e3: int,
    off_source_margin_s: float,
    inspiral_backend: str,
    use_numpy: bool,
    synthetic_mode: bool,
    data_provenance: dict[str, Any],
) -> tuple[dict[str, Any], ring.GrowthPosteriorResult]:
    """Run independent sky/timing -> pre-cut inspiral -> Schur ringdown -> g -> ECHO for one event."""
    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0),) if n_tones == 1 else ((2, 2, 0), (2, 2, 1))
    seed = ring.second_program_seed(ev.box_index)

    # 1. Independent peak time, inter-detector delays, and sky antenna factors
    sky = estimate_sky_and_delays_from_strain(
        merger_slices_by_det,
        merger_t0_by_det,
        psd_by_det,
        fs_hz,
        ev.gps_merger_s,
        search_half_s=0.08 if synthetic_mode else 0.14,
        use_numpy=use_numpy,
    )
    t_peak_ref = float(sky["t_peak_ref_gps"])
    responses: dict[str, tuple[float, float, float]] = sky["responses"]

    # 2. Disjoint pre-cut & post-cut windows with excised merger gap (`Plan Critic #1`)
    mf_det_cat = ev.final_mass_det_msun
    m1_det_cat = ev.mass_1_source_msun * (1.0 + ev.redshift)
    m2_det_cat = ev.mass_2_source_msun * (1.0 + ev.redshift)
    mtot_det_cat = m1_det_cat + m2_det_cat
    delta_post_s = cut_m * mf_det_cat * ring.T_SUN_S
    delta_pre_s = pre_cut_m * mf_det_cat * ring.T_SUN_S
    if delta_post_s + delta_pre_s < 1.0 / fs_hz:
        # Enforce strictly positive >= 1-sample gap to prevent zero-gap precision blow-up
        delta_pre_s = max(delta_pre_s, 2.0 / fs_hz)

    t_pre_end_ref = t_peak_ref - delta_pre_s
    t_post_start_ref = t_peak_ref + delta_post_s
    gap_s = ring.assert_disjoint_pre_post_gap(
        t_pre_end_ref, t_post_start_ref, t_peak_ref, min_delta_post_s=delta_post_s
    )

    # Scale analysis window sample counts cleanly to mass & fs_hz (bounded for < 4 GB RAM)
    _, tau_nom, _, _ = ring.kerr_qnm_frequency_damping(mf_det_cat, 0.68, mode=(2, 2, 0))
    if synthetic_mode:
        n_pre = 160
        n_post = 96
    else:
        n_post = max(128, min(512, int(round(max(0.05, 14.0 * tau_nom) * fs_hz))))
        n_pre = max(256, min(768, int(round(max(0.08, 0.14 * (mtot_det_cat / 65.0)) * fs_hz))))

    # 3. Slice per-detector pre/post segments & construct Levinson-Durbin + JointGap whiteners
    pre_dets: list[ring.DetectorInspiralData] = []
    post_raw_by_det: dict[str, tuple[list[float], float, int, int, list[float], ring.LevinsonDurbinWhitener]] = {}

    for det in active_detectors:
        fp, fc, dt_det = responses[det]
        sl = merger_slices_by_det[det]
        t0_sl = float(merger_t0_by_det[det])
        t_pre_end_d = t_pre_end_ref + dt_det
        t_post_start_d = t_post_start_ref + dt_det

        i_pre_last = int(math.floor((t_pre_end_d - t0_sl) * fs_hz))
        i_post_first = int(math.ceil((t_post_start_d - t0_sl) * fs_hz))
        if i_post_first <= i_pre_last + 1:
            i_pre_last = i_post_first - 2
        i_pre_first = i_pre_last - n_pre + 1
        i_post_last = i_post_first + n_post
        if i_pre_first < 0 or i_post_last > len(sl):
            raise ValueError(
                f"ring_second_slice_out_of_bounds: event={ev.common_name}, det={det}, "
                f"pre=[{i_pre_first},{i_pre_last}], post=[{i_post_first},{i_post_last}), len={len(sl)}"
            )

        n_gap_d = i_post_first - i_pre_last - 1
        _, psd_vals = psd_by_det[det]
        acf_d = ring.psd_to_autocovariance(
            psd_vals, fs_hz, max_lag=n_pre + n_gap_d + n_post, use_numpy=use_numpy
        )
        w_pre = ring.LevinsonDurbinWhitener(acf_d[:n_pre], use_numpy=use_numpy)
        w_post = ring.LevinsonDurbinWhitener(acf_d[:n_post], use_numpy=use_numpy)

        strain_pre = [float(sl[i]) for i in range(i_pre_first, i_pre_last + 1)]
        times_pre = [t0_sl + i / fs_hz for i in range(i_pre_first, i_pre_last + 1)]
        strain_post = [float(sl[i]) for i in range(i_post_first, i_post_last)]
        t_post_sample0 = t0_sl + i_post_first / fs_hz
        # Exact sub-sample start shift <= 0 so sample 0 evaluates at t >= 0 after t_post_start_d
        start_shift_d = t_post_start_d - t_post_sample0

        pre_dets.append(
            ring.DetectorInspiralData(
                name=det,
                times_pre_s=times_pre,
                strain_pre=strain_pre,
                whitener=w_pre,
                f_plus=fp,
                f_cross=fc,
                dt_offset_s=dt_det,
            )
        )
        post_raw_by_det[det] = (strain_post, start_shift_d, n_gap_d, i_pre_first, acf_d, w_post)

    # 4. Pre-merger truncated inspiral inference (`infer_pre_merger_grid`)
    # Profile over a small local coalescence-time offset and binary handedness (face-on vs face-off)
    m1_grid = [m1_det_cat * (0.85 + 0.075 * k) for k in range(5)]
    m2_grid = [m2_det_cat * (0.85 + 0.075 * k) for k in range(5)]
    chi_eff_grid = (-0.25, 0.0, 0.25) if not synthetic_mode else (0.0,)
    t_coal_candidates = [t_peak_ref + off_m * mf_det_cat * ring.T_SUN_S for off_m in (1.5, 3.0, 5.0, 7.0, 10.0)]
    t_coal_est = t_coal_candidates[2]
    inspiral_iota = 0.0
    best_tcoal_ll = -math.inf
    for iota_c in (0.0, math.pi) if len(active_detectors) >= 2 else (0.0,):
        for tc_cand in t_coal_candidates:
            if tc_cand <= t_pre_end_ref + 0.5 * mf_det_cat * ring.T_SUN_S:
                continue
            ll_c = ring.pre_merger_log_likelihood_profiled(
                pre_dets,
                t_coalescence_s=tc_cand,
                t_cut_s=t_pre_end_ref,
                m1_msun=m1_det_cat,
                m2_msun=m2_det_cat,
                chi1z=0.0,
                chi2z=0.0,
                inclination_rad=iota_c,
                likelihood_mode="zellner",
                backend=inspiral_backend,
                use_numpy=use_numpy,
            )
            if ll_c > best_tcoal_ll:
                best_tcoal_ll = ll_c
                t_coal_est = tc_cand
                inspiral_iota = iota_c

    pre_samples = ring.infer_pre_merger_grid(
        pre_dets,
        t_coalescence_s=t_coal_est,
        t_cut_s=t_pre_end_ref,
        m1_grid_msun=m1_grid,
        m2_grid_msun=m2_grid,
        chi_eff_grid=chi_eff_grid,
        inclination_rad=inspiral_iota,
        likelihood_mode="zellner",
        backend=inspiral_backend,
        use_numpy=use_numpy,
    )
    best_pre = max(pre_samples, key=lambda s: s.weight)
    mf_hlz, chif_hlz = ring.predict_remnant_hlz2014(
        best_pre.m1_msun, best_pre.m2_msun, best_pre.chi1z, best_pre.chi2z
    )

    # 5. Compute MAP pre-merger residuals and Schur-complement conditioned post-merger ringdown
    post_dets: list[ring.DetectorRingdownData] = []
    for det_pre in pre_dets:
        det = det_pre.name
        fp, fc, dt_det = responses[det]
        strain_post, start_shift_d, n_gap_d, _, acf_d, w_post = post_raw_by_det[det]
        t_shifted = [t - dt_det for t in det_pre.times_pre_s]
        hp0, hc0 = ring.generate_pre_cut_inspiral_waveform(
            t_shifted,
            t_coalescence_s=t_coal_est,
            t_cut_s=t_pre_end_ref,
            m1_msun=best_pre.m1_msun,
            m2_msun=best_pre.m2_msun,
            chi1z=best_pre.chi1z,
            chi2z=best_pre.chi2z,
            amp_scale=1.0,
            phi_c=0.0,
            inclination_rad=inspiral_iota,
            backend=inspiral_backend,
            use_numpy=use_numpy,
        )
        hp90, hc90 = ring.generate_pre_cut_inspiral_waveform(
            t_shifted,
            t_coalescence_s=t_coal_est,
            t_cut_s=t_pre_end_ref,
            m1_msun=best_pre.m1_msun,
            m2_msun=best_pre.m2_msun,
            chi1z=best_pre.chi1z,
            chi2z=best_pre.chi2z,
            amp_scale=1.0,
            phi_c=0.25 * math.pi,
            inclination_rad=inspiral_iota,
            backend=inspiral_backend,
            use_numpy=use_numpy,
        )
        col0 = [fp * float(hp0[i]) + fc * float(hc0[i]) for i in range(n_pre)]
        col1 = [fp * float(hp90[i]) + fc * float(hc90[i]) for i in range(n_pre)]
        d_w = det_pre.whitener.whiten(det_pre.strain_pre)
        x0_w = det_pre.whitener.whiten(col0)
        x1_w = det_pre.whitener.whiten(col1)
        f00 = sum(float(x0_w[i]) * float(x0_w[i]) for i in range(n_pre))
        f01 = sum(float(x0_w[i]) * float(x1_w[i]) for i in range(n_pre))
        f11 = sum(float(x1_w[i]) * float(x1_w[i]) for i in range(n_pre))
        b0 = sum(float(x0_w[i]) * float(d_w[i]) for i in range(n_pre))
        b1 = sum(float(x1_w[i]) * float(d_w[i]) for i in range(n_pre))
        _, theta_pre = ring._eval_linear_quad_loglik(
            [[f00, f01], [f01, f11]], [b0, b1], mode="zellner"
        )
        res_pre = [
            det_pre.strain_pre[i] - (theta_pre[0] * col0[i] + theta_pre[1] * col1[i])
            for i in range(n_pre)
        ]
        gap_w = ring.JointGapConditionalWhitener(
            acf_d, n_pre, n_post, n_gap=n_gap_d, use_numpy=use_numpy
        )
        cal_amp, cal_phase = cal_priors[det]
        post_dets.append(
            ring.DetectorRingdownData(
                name=det,
                strain_post=strain_post,
                fs_hz=fs_hz,
                whitener=w_post,
                f_plus=fp,
                f_cross=fc,
                dt_offset_s=start_shift_d,
                cal_amp_sigma=cal_amp,
                cal_phase_sigma_rad=cal_phase,
                pre_residual=res_pre,
                gap_whitener=gap_w,
            )
        )

    # Ringdown circular polarization handedness: build_ringdown_basis_columns uses h_x = -sin(wt)
    # at iota=0 and +sin(wt) at iota=pi, so select coherent handedness across detectors at nominal remnant
    rd_iota = 0.0
    if len(post_dets) >= 2:
        ll_i0, _ = ring.ringdown_log_likelihood_ratio(
            post_dets, mf_det_cat, 0.68, modes=modes, likelihood_mode="zellner",
            inclination_rad=0.0, nyquist_fraction=None, use_numpy=use_numpy,
        )
        ll_ipi, _ = ring.ringdown_log_likelihood_ratio(
            post_dets, mf_det_cat, 0.68, modes=modes, likelihood_mode="zellner",
            inclination_rad=math.pi, nyquist_fraction=None, use_numpy=use_numpy,
        )
        rd_iota = math.pi if ll_ipi > ll_i0 else 0.0

    m_lo = 0.4 * mf_det_cat
    m_hi = 1.8 * mf_det_cat
    if synthetic_mode:
        n_m = 49
        n_c = 13
    else:
        # Target <= 0.5 M_sun mass grid spacing per pre-registered plan (capped for runtime)
        n_m = max(49, min(141, int(math.ceil((m_hi - m_lo) / 0.5)) + 1))
        n_c = 21
    m_grid = [m_lo + (m_hi - m_lo) * i / (n_m - 1) for i in range(n_m)]
    chi_grid = [0.05 + 0.90 * i / (n_c - 1) for i in range(n_c)]

    rd_post = ring.infer_ringdown_grid(
        post_dets,
        m_grid,
        chi_grid,
        modes=modes,
        likelihood_mode="zellner",
        inclination_rad=rd_iota,
        nyquist_fraction=ring.DEFAULT_NYQUIST_FRACTION,
        aliasing_policy="mask",
        use_numpy=use_numpy,
    )

    # 6. Independent `g` posterior under primary (uniform chi_f) and secondary (truncnorm chi_f) priors
    g_post = ring.estimate_g_posterior(pre_samples, rd_post, g_min=-2.0, g_max=3.5, n_g=166)

    # 7. Independent 1-bit ECHO search marginalized over pre-peak GR remnant posterior
    # Start echo window at t_echo_start = 0.5 * t_echo_nom after t_peak_ref so the primary
    # ringdown (tau << 0.5 * t_echo) has decayed away while all 3 echoes sit inside the window.
    ref = active_detectors[0]
    _, theta_rd_map = ring.ringdown_log_likelihood_ratio(
        [post_dets[0]],
        rd_post.map_mass_msun,
        rd_post.map_chi,
        modes=((2, 2, 0),),
        likelihood_mode="zellner",
        nyquist_fraction=None,
        use_numpy=use_numpy,
    )
    primary_amp_est = max(math.hypot(theta_rd_map[0], theta_rd_map[1]), 1e-24)
    remnant_sub = _select_remnant_posterior_subset(pre_samples, max_samples=5 if synthetic_mode else 10)
    t_echo_med, _, _ = ring.echo_delay_and_spacing(best_pre.mf_pred_msun, best_pre.chif_pred, alpha=ring.ALPHA_1BIT)
    t_echo_start_rel = 0.5 * t_echo_med
    echo_dur_s = max(0.08, 2.8 * t_echo_med)
    n_echo_win = max(96, int(round(echo_dur_s * fs_hz)))
    if n_e3 > 0 and len(e3_stretches) > 0:
        n_echo_win = len(e3_stretches[0])

    # Slice on-source echo window starting at t_peak_ref + t_echo_start_rel in reference detector
    ref_sl = merger_slices_by_det[ref]
    ref_t0 = float(merger_t0_by_det[ref])
    i_echo0 = int(math.ceil((t_peak_ref + t_echo_start_rel - ref_t0) * fs_hz))
    if i_echo0 + n_echo_win > len(ref_sl):
        n_echo_win = max(64, len(ref_sl) - i_echo0)
    _, ref_psd_vals = psd_by_det[ref]
    max_psd_lag = len(ref_psd_vals)
    if n_echo_win > max_psd_lag:
        n_echo_win = max_psd_lag
    on_echo_win = [float(ref_sl[i_echo0 + i]) for i in range(n_echo_win)]
    t_echo_win_start_actual = (ref_t0 + i_echo0 / fs_hz) - t_peak_ref
    if not (t_echo_win_start_actual < t_echo_med < t_echo_win_start_actual + n_echo_win / fs_hz):
        raise ValueError(
            f"ring_second_echo_window_misses_1bit_delay: t_echo={t_echo_med:.4f}s outside "
            f"[{t_echo_win_start_actual:.4f}s, {t_echo_win_start_actual + n_echo_win / fs_hz:.4f}s]"
        )
    acf_echo = ring.psd_to_autocovariance(ref_psd_vals, fs_hz, max_lag=n_echo_win, use_numpy=use_numpy)
    w_echo = ring.LevinsonDurbinWhitener(acf_echo, use_numpy=use_numpy)

    if n_e3 > 0:
        bg_trimmed = [s[:n_echo_win] for s in e3_stretches[:n_e3]]
        bg_ints = [(lo, lo + n_echo_win / fs_hz) for lo, _ in e3_intervals_gps[:n_e3]]
        echo_res = ring.run_independent_echo_search(
            on_echo_win,
            bg_trimmed,
            bg_ints,
            w_echo,
            fs_hz,
            remnant_samples=remnant_sub,
            primary_amplitude=primary_amp_est,
            t_merger_gps=ev.gps_merger_s,
            exclusion_half_width_s=off_source_margin_s,
            alpha=ring.ALPHA_1BIT,
            n_echoes=3,
            t_start_window_s=t_echo_win_start_actual,
            min_background_stretches=n_e3,
            min_gap_s=ECHO_STRETCH_MIN_GAP_S,
            n_r_grid=51,
            use_numpy=use_numpy,
        )
    else:
        bank = ring.MarginalizedEchoCombBank(
            w_echo,
            fs_hz,
            remnant_sub,
            primary_amplitude=primary_amp_est,
            alpha=ring.ALPHA_1BIT,
            n_echoes=3,
            t_start_window_s=t_echo_win_start_actual,
            n_r_grid=51,
            use_numpy=use_numpy,
        )
        ev_on = bank.evaluate_window(on_echo_win)
        gmin = ring.line_width_lower_bound_hz(bank.delta_median_hz, ev_on["r_95"])
        echo_res = {
            "primary_1bit": {
                "alpha": ring.ALPHA_1BIT,
                "appendix_only": False,
                "e3_skipped": True,
                "n_remnant_posterior_samples": len(bank.remnant_samples),
                "t_echo_median_s": bank.t_echo_median_s,
                "delta_median_hz": bank.delta_median_hz,
                "delta_q05_hz": bank.delta_q05_hz,
                "log_bayes_factor": ev_on["log_bayes_factor"],
                "stat_max_log_lr_marg": ev_on["stat_max_log_lr_marg"],
                "r_mle": ev_on["r_mle"],
                "r_median": ev_on["r_median"],
                "r_95": ev_on["r_95"],
                "gamma_min_hz": gmin,
                "n_background_stretches": 0,
                "empirical_p_value": None,
            },
            "appendix_diagnostics": [],
        }

    # Summarize pre-merger areas
    a_bef_w = [s.weight for s in pre_samples]
    ab05, ab50, ab95 = ring.weighted_quantiles([s.area_before for s in pre_samples], a_bef_w)
    ap05, ap50, ap95 = ring.weighted_quantiles([s.area_pred for s in pre_samples], a_bef_w)

    event_record: dict[str, Any] = {
        "box_index": ev.box_index,
        "short_name": ev.short_name,
        "common_name": ev.common_name,
        "catalog": ev.catalog,
        "gwosc_version_key": ev.gwosc_version_key,
        "is_rehearsal": ev.common_name == "GW150914",
        "is_r5_loudest_5": ev.common_name in ring.LOUDEST_5_EVENT_NAMES,
        "seed": seed,
        "active_detectors": list(active_detectors),
        "include_in_primary_sum": include_in_primary_sum,
        "trap_flags": list(event_flags),
        "fs_hz": fs_hz,
        "cut_m": cut_m,
        "pre_cut_m": pre_cut_m,
        "n_tones": n_tones,
        "excised_gap_s": gap_s,
        "sky_and_timing": {
            "method": sky["method"],
            "ref_detector": sky["ref_detector"],
            "t_peak_ref_gps": t_peak_ref,
            "ra_rad": sky["ra_rad"],
            "dec_rad": sky["dec_rad"],
            "psi_rad": sky["psi_rad"],
            "dt_measured_s": sky["dt_measured_s"],
            "dt_model_s": sky["dt_model_s"],
            "antenna_factors": {
                d: {"f_plus": responses[d][0], "f_cross": responses[d][1]} for d in active_detectors
            },
        },
        "pre_merger": {
            "backend": inspiral_backend,
            "map_m1_det_msun": best_pre.m1_msun,
            "map_m2_det_msun": best_pre.m2_msun,
            "map_chi1z": best_pre.chi1z,
            "map_chi2z": best_pre.chi2z,
            "uib2016_mf_pred_msun": best_pre.mf_pred_msun,
            "uib2016_chif_pred": best_pre.chif_pred,
            "hlz2014_crosscheck_mf_msun": mf_hlz,
            "hlz2014_crosscheck_chif": chif_hlz,
            "area_before": {"q05": ab05, "median": ab50, "q95": ab95},
            "area_pred": {"q05": ap05, "median": ap50, "q95": ap95},
        },
        "ringdown": {
            "likelihood_mode": rd_post.likelihood_mode,
            "modes": [list(m) for m in rd_post.modes],
            "map_mass_msun": rd_post.map_mass_msun,
            "map_chi": rd_post.map_chi,
            "map_log_likelihood": rd_post.map_log_likelihood,
            "nyquist_limit_hz": rd_post.nyquist_limit_hz,
            "n_aliased_masked": rd_post.n_aliased_masked,
            "summary_uniform_chi": rd_post.summary_uniform_chi,
            "summary_truncnorm_chi": rd_post.summary_truncnorm_chi,
        },
        "g_primary": g_post.primary_summary,
        "g_secondary": g_post.secondary_summary,
        "echo": echo_res["primary_1bit"],
        "data_provenance": data_provenance,
    }
    return event_record, g_post


def _build_synthetic_event_data(
    ev: ring.SecondEventRef,
    active_detectors: Sequence[str],
    *,
    cut_m: float,
    pre_cut_m: float,
    n_tones: int,
    n_e3: int,
    off_source_margin_s: float,
    target_g: float,
    use_numpy: bool,
) -> tuple[
    float,
    dict[str, list[float]],
    dict[str, float],
    dict[str, tuple[list[float], list[float]]],
    list[list[float]],
    list[tuple[float, float]],
    dict[str, Any],
]:
    """Generate clean deterministic synthetic colored AR(2) strain + off-source data for `--synthetic`."""
    seed = ring.second_program_seed(ev.box_index)
    # Choose sample rate high enough to keep f_220 well below 0.85 * f_Nyquist even for low-mass events
    fs_hz = 2048.0 if ev.final_mass_det_msun >= 40.0 else 4096.0
    t_echo_nom, _, _ = ring.echo_delay_and_spacing(ev.final_mass_det_msun, 0.68, alpha=ring.ALPHA_1BIT)
    n_echo_win = max(128, int(round(2.8 * t_echo_nom * fs_hz)))
    # Ensure power-of-2 slice holds >= 0.5 s before merger and >= 3.6 * t_echo after merger
    min_half = max(512, int(math.ceil(3.6 * t_echo_nom * fs_hz)) + 64)
    n_slice = 1024
    while n_slice < 2 * min_half:
        n_slice *= 2
    t_peak_true = ev.gps_merger_s
    t0_slice = t_peak_true - (n_slice * 0.5) / fs_hz

    # Deterministic per-event sky position (never hardcoded to GW150914!)
    if len(active_detectors) == 1:
        ra_true, dec_true, psi_true = detector_zenith_sky(active_detectors[0], t_peak_true)
    else:
        ra_true = ((ev.box_index * 1.17 + 0.43) % (2.0 * math.pi))
        dec_true = math.asin(max(-0.85, min(0.85, -0.7 + 0.055 * ev.box_index)))
        psi_true = (ev.box_index * 0.37) % math.pi

    ref = active_detectors[0]
    true_resp = {
        d: ring.antenna_response_and_delay(
            d, ra_rad=ra_true, dec_rad=dec_true, psi_rad=psi_true, gps_s=t_peak_true, ref_detector=ref
        )
        for d in active_detectors
    }

    m1_det = ev.mass_1_source_msun * (1.0 + ev.redshift)
    m2_det = ev.mass_2_source_msun * (1.0 + ev.redshift)
    a_before = ring.kerr_horizon_area(m1_det, 0.0) + ring.kerr_horizon_area(m2_det, 0.0)
    mf_gr, chif_gr, _ = ring.predict_remnant_uib2016(m1_det, m2_det, 0.0, 0.0)
    a_pred = ring.kerr_horizon_area(mf_gr, chif_gr)
    a_after_true = max(0.2 * a_before, a_before + target_g * (a_pred - a_before))
    mf_after_true = ring.kerr_mass_from_area(a_after_true, chif_gr)

    phi1, phi2, noise_sig = 0.75, -0.25, 0.25
    t_coal = t_peak_true + 6.0 * ev.final_mass_det_msun * ring.T_SUN_S
    # Match complex amplitude/phase smoothly at t = t_peak_true (continuous IMR join, zero step!)
    # Use a rising amplitude envelope that peaks strictly at t_peak_true (just like real BBH strain)
    _, tau_after, _, _ = ring.kerr_qnm_frequency_damping(mf_after_true, chif_gr, mode=(2, 2, 0))
    delta_post_nom = cut_m * ev.final_mass_det_msun * ring.T_SUN_S
    peak_scale = 9.0 * max(1.0, min(3.0, math.exp(0.65 * delta_post_nom / tau_after)))
    hp_pk_l, hc_pk_l = ring.analytical_inspiral_hp_hc(
        [t_peak_true],
        t_coalescence_s=t_coal,
        t_cut_s=t_peak_true,
        m1_msun=m1_det,
        m2_msun=m2_det,
        amp_scale=peak_scale,
        phi_c=0.5,
        use_numpy=False,
    )
    # Match circular polarization handedness (+sin in h_x) via inclination_rad=pi in ringdown:
    # at t=0: h_+(0) = X = hp_pk, h_x(0) = -Y = hc_pk => Y = -hc_pk, giving h_+ = A cos(wt+phi), h_x = +A sin(wt+phi)
    amp_x_rd = float(hp_pk_l[0])
    amp_y_rd = -float(hc_pk_l[0])

    slices_by_det: dict[str, list[float]] = {}
    t0_by_det: dict[str, float] = {}
    psd_by_det: dict[str, tuple[list[float], list[float]]] = {}
    nperseg = 1024
    while nperseg // 2 + 1 < max(n_echo_win, 512):
        nperseg *= 2

    for d_idx, d in enumerate(active_detectors):
        fp, fc, dt_d = true_resp[d]
        off_noise = ring.generate_ar2_colored_noise(
            nperseg * 4, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 10 + d_idx
        )
        pf, pv = ring.estimate_welch_psd_off_source([off_noise], fs_hz, nperseg=nperseg, use_numpy=use_numpy)
        psd_by_det[d] = (pf, pv)

        sl = ring.generate_ar2_colored_noise(
            n_slice, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 30 + d_idx
        )
        # Continuous pre-merger inspiral for t <= t_peak_true + dt_d, monotonically rising to peak at t_peak_true
        pre_indices = [i for i in range(n_slice) if (t0_slice + i / fs_hz) <= t_peak_true + dt_d]
        if pre_indices:
            t_pre_rel = [t0_slice + i / fs_hz - dt_d for i in pre_indices]
            hp, hc = ring.analytical_inspiral_hp_hc(
                t_pre_rel,
                t_coalescence_s=t_coal,
                t_cut_s=t_peak_true,
                m1_msun=m1_det,
                m2_msun=m2_det,
                amp_scale=peak_scale,
                phi_c=0.5,
                use_numpy=use_numpy,
            )
            rise_tau = min(0.015, max(0.0025, 2.5 * tau_after))
            for k, idx_s in enumerate(pre_indices):
                fade = min(1.0, k / 24.0)
                dt_before = max(0.0, t_peak_true - t_pre_rel[k])
                rise = 0.25 + 0.75 * math.exp(-dt_before / rise_tau)
                sl[idx_s] += fade * rise * (fp * float(hp[k]) + fc * float(hc[k]))

        # Continuous Kerr QNM ringdown for ALL t > t_peak_true + dt_d (no artificial step at cut!)
        i_rd0 = len(pre_indices)
        n_rem = n_slice - i_rd0
        if n_rem > 0:
            shift_d = (t_peak_true + dt_d) - (t0_slice + i_rd0 / fs_hz)
            rd_modes = ((2, 2, 0),) if n_tones == 1 else ((2, 2, 0), (2, 2, 1))
            cols = ring.build_ringdown_basis_columns(
                n_rem, fs_hz, mf_after_true, chif_gr, modes=rd_modes, f_plus=fp, f_cross=fc,
                start_shift_s=shift_d, inclination_rad=math.pi, use_numpy=use_numpy,
            )
            amps = [amp_x_rd, amp_y_rd] if n_tones == 1 else [amp_x_rd, amp_y_rd, 0.35 * amp_x_rd, -0.35 * amp_y_rd]
            for k in range(n_rem):
                sl[i_rd0 + k] += sum(amps[c] * float(cols[c][k]) for c in range(len(amps)))

        slices_by_det[d] = sl
        t0_by_det[d] = t0_slice

    # Build strictly non-overlapping off-source E3 stretches separated by >= 0.25 s
    e3_stretches: list[list[float]] = []
    e3_intervals: list[tuple[float, float]] = []
    if n_e3 > 0:
        win_dur_s = n_echo_win / fs_hz
        gap_s = ECHO_STRETCH_MIN_GAP_S
        stride_samp = n_echo_win + int(math.ceil(gap_s * fs_hz))
        t_bg_start = ev.gps_merger_s + off_source_margin_s + 5.0
        bg_all = ring.generate_ar2_colored_noise(
            n_e3 * n_echo_win, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 70
        )
        for k in range(n_e3):
            e3_stretches.append(bg_all[k * n_echo_win : (k + 1) * n_echo_win])
            t_s = t_bg_start + k * stride_samp / fs_hz
            e3_intervals.append((t_s, t_s + win_dur_s))

    provenance = {
        "source": "synthetic_planted_ar2",
        "on_source_data_opened": False,
        "planted_truth": {
            "target_g": target_g,
            "m1_det_msun": m1_det,
            "m2_det_msun": m2_det,
            "mf_after_msun": mf_after_true,
            "chif_after": chif_gr,
            "ra_rad": ra_true,
            "dec_rad": dec_true,
            "psi_rad": psi_true,
            "dt_true_s": {d: true_resp[d][2] for d in active_detectors},
        },
    }
    return fs_hz, slices_by_det, t0_by_det, psd_by_det, e3_stretches, e3_intervals, provenance


def _load_real_event_data(
    ev: ring.SecondEventRef,
    active_detectors: Sequence[str],
    manifest: Mapping[str, Any],
    data_dir: Path,
    *,
    off_source_margin_s: float,
    n_e3: int,
    use_numpy: bool,
) -> tuple[
    float,
    dict[str, Any],
    dict[str, float],
    dict[str, tuple[list[float], list[float]]],
    list[Any],
    list[tuple[float, float]],
    dict[str, Any],
]:
    """Load real GWOSC HDF5 strain, enforce DQ/Inj + >=64s off-source PSD, and release full arrays."""
    file_map = _resolve_manifest_files_for_event(manifest, ev, active_detectors, data_dir)
    slices_by_det: dict[str, Any] = {}
    t0_by_det: dict[str, float] = {}
    psd_by_det: dict[str, tuple[list[float], list[float]]] = {}
    e3_stretches: list[Any] = []
    e3_intervals: list[tuple[float, float]] = []
    file_records: list[dict[str, Any]] = []
    fs_common: float | None = None

    for det_idx, det in enumerate(active_detectors):
        finfo = file_map[det]
        strain, fs_hz, t0_gps, mask_vetoes, mask_summary = load_gwosc_hdf5_with_masks(
            finfo["path"], expected_sha256=finfo["sha256"]
        )
        if fs_common is None:
            fs_common = fs_hz
        elif abs(fs_hz - fs_common) > 1e-6:
            raise ValueError(
                f"ring_second_mismatched_detector_fs: {det} has {fs_hz} Hz != {fs_common} Hz"
            )

        extra_vetoes = _load_extra_vetoes_from_offsource_index(data_dir, ev, det)
        all_vetoes = list(mask_vetoes) + extra_vetoes

        # Strictly off-source segments (|t - t_merger| >= off_source_margin_s >= 64 s)
        nperseg = 4096 if fs_hz <= 4096.0 else 16384
        off_segs, off_wins = ring.extract_off_source_noise_segments(
            strain,
            fs_hz,
            t0_gps,
            ev.gps_merger_s,
            exclusion_half_width_s=off_source_margin_s,
            veto_intervals_gps=all_vetoes,
            min_segment_samples=nperseg,
        )
        pf, pv = ring.estimate_welch_psd_off_source(
            off_segs, fs_hz, nperseg=nperseg, overlap_frac=0.5, use_median=True, use_numpy=use_numpy
        )
        psd_by_det[det] = (pf, pv)

        # Extract compact power-of-2 merger slice (~2.0 s centered on catalog GPS)
        n_slice = 8192 if fs_hz <= 4096.0 else 32768
        i_center = int(round((ev.gps_merger_s - t0_gps) * fs_hz))
        i_start = i_center - n_slice // 2
        i_end = i_start + n_slice
        if i_start < 0 or i_end > len(strain):
            raise ValueError(
                f"ring_second_merger_near_file_edge: event={ev.common_name}, det={det}, "
                f"slice=[{i_start},{i_end}), len={len(strain)}"
            )
        slices_by_det[det] = strain[i_start:i_end].copy() if hasattr(strain, "copy") else list(strain[i_start:i_end])
        t0_by_det[det] = t0_gps + i_start / fs_hz

        # For reference detector, extract >= 2,000 non-overlapping off-source stretches for E3
        if det_idx == 0 and n_e3 > 0:
            t_echo_nom, _, _ = ring.echo_delay_and_spacing(ev.final_mass_det_msun, 0.68, alpha=ring.ALPHA_1BIT)
            echo_dur_s = max(0.08, 2.8 * t_echo_nom)
            n_echo_win = max(256, min(nperseg // 2, int(round(echo_dur_s * fs_hz))))
            e3_stretches, e3_intervals = _extract_non_overlapping_stretches(
                off_segs, off_wins, fs_hz, n_echo_win, n_e3, min_gap_s=ECHO_STRETCH_MIN_GAP_S
            )

        file_records.append(
            {
                "detector": det,
                "filename": finfo["filename"],
                "sha256": finfo["sha256"] or _sha256_file(finfo["path"]),
                "url": finfo["url"],
                "sample_rate_hz": fs_hz,
                "mask_summary": mask_summary,
                "n_off_source_segments": len(off_segs),
            }
        )
        # Release full 4096s strain array immediately to keep peak RAM < 1 GB
        del strain
        del off_segs

    assert fs_common is not None
    provenance = {
        "source": "gwosc_public_hdf5",
        "on_source_data_opened": True,
        "off_source_margin_s": off_source_margin_s,
        "files": file_records,
    }
    return fs_common, slices_by_det, t0_by_det, psd_by_det, e3_stretches, e3_intervals, provenance


# ---------------------------------------------------------------------------
# 4. Suite Orchestrator & Decoupled Post-Hoc R5 Primary Receipt Comparison
# ---------------------------------------------------------------------------


def run_independent_r5_suite(
    *,
    event_names: Sequence[str] = DEFAULT_R5_EVENT_ORDER,
    synthetic: bool = False,
    allow_on_source: bool = False,
    data_dir: Path | None = None,
    frozen_plan_commit: str | None = None,
    frozen_config: Path | None = None,
    cut_m: float = 10.0,
    pre_cut_m: float = 0.0,
    n_tones: int = 1,
    gw250207_option: str = "option_b",
    off_source_margin_s: float = REAL_DATA_MIN_OFF_SOURCE_MARGIN_S,
    n_e3: int = REAL_DATA_MIN_E3_STRETCHES,
    inspiral_backend: str = "analytical",
    synthetic_target_g: float = 1.0,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Execute the complete independent `RING-SECOND` suite with ZERO access to any primary receipt."""
    guard_info = validate_run_guards(
        synthetic=synthetic,
        allow_on_source=allow_on_source,
        data_dir=data_dir,
        frozen_plan_commit=frozen_plan_commit,
        frozen_config=frozen_config,
        cut_m=cut_m,
        pre_cut_m=pre_cut_m,
        n_tones=n_tones,
        gw250207_option=gw250207_option,
        off_source_margin_s=off_source_margin_s,
        n_e3=n_e3,
    )

    manifest: Mapping[str, Any] | None = None
    if not synthetic:
        assert data_dir is not None
        manifest_path = data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("ring_second_missing_manifest: manifest.json not found in --data-dir")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    event_outputs: dict[str, dict[str, Any]] = {}
    g_posteriors_all: dict[str, ring.GrowthPosteriorResult] = {}
    g_posteriors_primary_sum: dict[str, ring.GrowthPosteriorResult] = {}

    for name in event_names:
        ev = ring.lookup_frozen_event(name)
        active_dets, raw_cals, rel_cals, include_primary, flags = _resolve_event_detectors_and_cal(
            ev, gw250207_option
        )
        if synthetic:
            fs_hz, sl_map, t0_map, psd_map, e3_str, e3_int, prov = _build_synthetic_event_data(
                ev,
                active_dets,
                cut_m=cut_m,
                pre_cut_m=pre_cut_m,
                n_tones=n_tones,
                n_e3=n_e3,
                off_source_margin_s=off_source_margin_s,
                target_g=synthetic_target_g,
                use_numpy=use_numpy,
            )
        else:
            assert manifest is not None and data_dir is not None
            fs_hz, sl_map, t0_map, psd_map, e3_str, e3_int, prov = _load_real_event_data(
                ev,
                active_dets,
                manifest,
                data_dir,
                off_source_margin_s=off_source_margin_s,
                n_e3=n_e3,
                use_numpy=use_numpy,
            )

        rec, g_res = _run_event_core(
            ev,
            active_detectors=active_dets,
            cal_priors=rel_cals,
            include_in_primary_sum=include_primary,
            event_flags=flags,
            fs_hz=fs_hz,
            merger_slices_by_det=sl_map,
            merger_t0_by_det=t0_map,
            psd_by_det=psd_map,
            e3_stretches=e3_str,
            e3_intervals_gps=e3_int,
            cut_m=cut_m,
            pre_cut_m=pre_cut_m,
            n_tones=n_tones,
            n_e3=n_e3,
            off_source_margin_s=off_source_margin_s,
            inspiral_backend=inspiral_backend,
            use_numpy=use_numpy,
            synthetic_mode=synthetic,
            data_provenance={
                **prov,
                "calibration_priors_published": {
                    d: {"amp_sigma": raw_cals[d][0], "phase_sigma_rad": raw_cals[d][1]} for d in active_dets
                },
                "calibration_priors_relative": {
                    d: {"amp_sigma": rel_cals[d][0], "phase_sigma_rad": rel_cals[d][1]} for d in active_dets
                },
            },
        )
        event_outputs[ev.common_name] = rec
        g_posteriors_all[ev.common_name] = g_res
        if include_primary:
            g_posteriors_primary_sum[ev.common_name] = g_res

    comb_source = g_posteriors_primary_sum if g_posteriors_primary_sum else g_posteriors_all
    combined_primary = ring.combine_event_g_posteriors(comb_source, use_secondary_prior=False)
    combined_secondary = ring.combine_event_g_posteriors(comb_source, use_secondary_prior=True)

    epistemic_grade = "E0" if synthetic else "E3.5"
    combined_primary["epistemic_grade_max"] = epistemic_grade
    combined_secondary["epistemic_grade_max"] = epistemic_grade
    return {
        "schema": "physproof-r9-ring-second-r5/v1",
        "pipeline": "physproof-r9-ring-second",
        "clean_room_verified": True,
        "computed_not_proved": True,
        "epistemic_grade": epistemic_grade,
        "epistemic_grade_max": epistemic_grade,
        "kernel_authority": 0,
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "synthetic_mode": synthetic,
        "on_source_data_opened": not synthetic,
        "guards": guard_info,
        "settings": {
            "event_order": list(event_outputs.keys()),
            "cut_m": cut_m,
            "pre_cut_m": pre_cut_m,
            "n_tones": n_tones,
            "gw250207_option": gw250207_option,
            "off_source_margin_s": off_source_margin_s,
            "n_e3": n_e3,
            "inspiral_backend": inspiral_backend,
        },
        "events": event_outputs,
        "combined_g_primary_prior": combined_primary,
        "combined_g_secondary_prior": combined_secondary,
        "r5_comparison": None,
        "echo_caveat": ring.EPISTEMIC_METADATA["echo_caveat"],
        "gwosc_credit_line": GWOSC_CREDIT_LINE,
    }


def _extract_primary_g_map(payload: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Extract `{common_name: {lo, mid, hi}}` from a primary RING receipt JSON."""
    raw_events = payload.get("events")
    out: dict[str, dict[str, float]] = {}

    def _try_register(name: str, obj: Mapping[str, Any]) -> None:
        # Resolve short or common name cleanly
        try:
            canonical = ring.lookup_frozen_event(name).common_name
        except KeyError:
            canonical = name
        candidates = (
            obj.get("g_primary"),
            obj.get("primary_summary"),
            obj.get("g"),
            obj.get("area_growth"),
            obj,
        )
        for cand in candidates:
            if cand is None:
                continue
            try:
                lo, mid, hi = ring._extract_g_interval(cand)
                out[canonical] = {"lo": lo, "mid": mid, "hi": hi}
                return
            except (KeyError, TypeError, ValueError):
                continue

    if isinstance(raw_events, Mapping):
        for k, v in raw_events.items():
            if isinstance(v, Mapping):
                _try_register(str(k), v)
    elif isinstance(raw_events, list):
        for item in raw_events:
            if isinstance(item, Mapping):
                nm = str(item.get("common_name") or item.get("short_name") or item.get("event") or "")
                if nm:
                    _try_register(nm, item)
    elif isinstance(payload, Mapping):
        for k, v in payload.items():
            if isinstance(v, Mapping):
                _try_register(str(k), v)

    if not out:
        raise ValueError("ring_second_primary_receipt_empty: no parseable (lo, mid, hi) g entries found")
    return out


def attach_r5_primary_comparison(
    independent_receipt: dict[str, Any],
    primary_receipt_path: Path,
) -> dict[str, Any]:
    """Post-hoc decoupled R5 comparator: reads `--primary-receipt` ONLY AFTER independent inference."""
    if not primary_receipt_path.is_file():
        raise FileNotFoundError(f"ring_second_missing_primary_receipt: {primary_receipt_path.name}")
    primary_sha = _sha256_file(primary_receipt_path)
    primary_payload = json.loads(primary_receipt_path.read_text(encoding="utf-8"))
    if not isinstance(primary_payload, Mapping):
        raise ValueError("ring_second_invalid_primary_receipt: top-level JSON must be an object")

    primary_g_map = _extract_primary_g_map(primary_payload)
    second_events = independent_receipt.get("events", {})
    second_g_map = {
        cname: rec["g_primary"]
        for cname, rec in second_events.items()
        if isinstance(rec, Mapping) and "g_primary" in rec
    }

    overlap = sorted(set(primary_g_map.keys()) & set(second_g_map.keys()))
    if not overlap:
        raise ValueError("ring_second_r5_no_overlapping_events between primary receipt and independent run")

    all_cmp = ring.compare_r5_agreement(
        {k: primary_g_map[k] for k in overlap},
        {k: second_g_map[k] for k in overlap},
    )
    loudest_overlap = [k for k in ring.LOUDEST_5_EVENT_NAMES if k in overlap]
    loudest_cmp = (
        ring.compare_r5_agreement(
            {k: primary_g_map[k] for k in loudest_overlap},
            {k: second_g_map[k] for k in loudest_overlap},
        )
        if loudest_overlap
        else None
    )

    independent_receipt["r5_comparison"] = {
        "decoupled_post_hoc_read": True,
        "primary_receipt_basename": primary_receipt_path.name,
        "primary_receipt_sha256": primary_sha,
        "overlapping_events": overlap,
        "all_overlapping": all_cmp,
        "loudest_5_events_present": loudest_overlap,
        "loudest_5_complete": len(loudest_overlap) == len(ring.LOUDEST_5_EVENT_NAMES),
        "loudest_5": loudest_cmp,
    }
    return independent_receipt


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_r5.py",
        description=(
            "Independent clean-room RING-SECOND CLI runner for R5 agreement and ECHO cross-checks "
            "(computed, not proved; max epistemic grade E3.5 on real data, E0 in --synthetic mode)."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory holding manifest.json & GWOSC HDF5 files.")
    parser.add_argument(
        "--allow-on-source",
        action="store_true",
        help="Explicit Stage-3 unlock required before reading any real GWOSC HDF5 strain file.",
    )
    parser.add_argument(
        "--frozen-plan-commit",
        type=str,
        default=None,
        help="Frozen Stage-2 git commit SHA (7-40 hex chars; required for real-data runs).",
    )
    parser.add_argument(
        "--frozen-config",
        type=Path,
        default=None,
        help="Frozen Stage-2 JSON configuration file (required for real-data runs).",
    )
    parser.add_argument("--cut-m", type=float, default=10.0, help="Post-peak ringdown start offset in M_f (default: 10.0).")
    parser.add_argument("--pre-cut-m", type=float, default=0.0, help="Pre-peak inspiral end offset before peak in M_f (default: 0.0).")
    parser.add_argument("--n-tones", type=int, default=1, choices=(1, 2), help="Number of ringdown tones: 1=(2,2,0), 2=(2,2,0)+(2,2,1).")
    parser.add_argument(
        "--gw250207-option",
        type=str,
        default="option_b",
        choices=("option_a", "option_b"),
        help="Pre-registered GW250207 Trap-4 policy: option_b (L1+V1, excluded from sum) or option_a (H1+L1+V1 wide H1 cal).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON receipt path (zero-PII verified).")
    parser.add_argument(
        "--primary-receipt",
        type=Path,
        default=None,
        help="Optional primary receipt JSON read STRICTLY AFTER independent posteriors are computed for compare_r5_agreement.",
    )
    parser.add_argument(
        "--events",
        type=str,
        default=",".join(DEFAULT_R5_EVENT_ORDER),
        help="Comma-separated event names (default: GW150914 rehearsal + 5 loudest mergers).",
    )
    parser.add_argument(
        "--off-source-margin-s",
        type=float,
        default=REAL_DATA_MIN_OFF_SOURCE_MARGIN_S,
        help="Off-source noise exclusion half-width |t - t_merger| in seconds (must be >= 64 s on real data).",
    )
    parser.add_argument(
        "--n-e3",
        type=int,
        default=REAL_DATA_MIN_E3_STRETCHES,
        help="Number of non-overlapping off-source stretches for E3 echo calibration (0 skips E3; >= 2000 on real data).",
    )
    parser.add_argument(
        "--inspiral-backend",
        type=str,
        default="analytical",
        choices=("analytical", "gwsurrogate", "jaxNRSur"),
        help="Pre-cut inspiral waveform backend (default: analytical).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run end-to-end on deterministic planted colored AR(2) signals without touching GWOSC files (grade E0).",
    )
    parser.add_argument(
        "--synthetic-target-g",
        type=float,
        default=1.0,
        help="Planted truth growth ratio g in --synthetic mode (default: 1.0).",
    )
    parser.add_argument(
        "--no-numpy",
        action="store_true",
        help="Force pure Python standard-library numerical execution path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    event_list = [e.strip() for e in args.events.split(",") if e.strip()]
    if not event_list:
        parser.error("--events must specify at least one event")

    try:
        # Phase 1: Purely independent inference (NO primary receipt path passed!)
        receipt = run_independent_r5_suite(
            event_names=event_list,
            synthetic=bool(args.synthetic),
            allow_on_source=bool(args.allow_on_source),
            data_dir=args.data_dir,
            frozen_plan_commit=args.frozen_plan_commit,
            frozen_config=args.frozen_config,
            cut_m=float(args.cut_m),
            pre_cut_m=float(args.pre_cut_m),
            n_tones=int(args.n_tones),
            gw250207_option=str(args.gw250207_option),
            off_source_margin_s=float(args.off_source_margin_s),
            n_e3=int(args.n_e3),
            inspiral_backend=str(args.inspiral_backend),
            synthetic_target_g=float(args.synthetic_target_g),
            use_numpy=not bool(args.no_numpy),
        )
        # Phase 2: Post-hoc decoupled R5 agreement comparison (ONLY AFTER Phase 1 finishes!)
        if args.primary_receipt is not None:
            attach_r5_primary_comparison(receipt, args.primary_receipt)

        serialized = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(serialized, context="r9_ring_second_r5_receipt")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized, encoding="utf-8")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
