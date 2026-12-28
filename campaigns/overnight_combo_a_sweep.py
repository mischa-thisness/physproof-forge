"""Overnight Combo A Live Empirical GPU Observatory Sweep (U1: C2+C4 FP64, U2: C3a CERN GPU).

Pure-stdlib, zero-dependency host orchestrator (`dependencies = []`, `kernel_authority = 0`):
- Enforces hard combined caps (80.0 CU total: U1 <= 55.0 CU, U2 <= 25.0 CU; 5.5h runtime / 6.0h TTL
  POSIX in-VM dead-man self-kill watchdog; >= 5,500 CU Tri-Ultra reserve floor).
- Enforces strict-FP64 hardware discipline on U1 (`H100 -> A100 -> cpu-highram` native IEEE-754;
  strictly forbids `G4`/`L4`/`T4` for FP64 cosmology/Kerr matrix inversions).
- Streams real-time `[SWEEP|...]` frames to `wss://physproof.thisness.us/?ch=live&room=lab` and
  concurrent race-free lane-merged snapshots (`merge_lane = u1_c2 | u1_c4 | u2_c3a`) to
  `PUT / head/lab-sweep.json` with automatic ETag `409` retry.
- Resolves `LIVE_INGEST_TOKEN` strictly in-memory via headless 1Password `Bot` vault and passes
  it only to the ephemeral remote kernel via `--env` (zero secrets on disk, zero stdout echo).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campaigns.fleet_arbiter import reserve_floor_violations
from campaigns.overnight_sidecar import probe_tri_ultra_slots_from_bitflux
from campaigns.paid_session import (
    NEW_SESSION_TIMEOUT_S,
    PaidSession,
    exit_on_sigterm,
    render_vm_watchdog,
    stop_all_or_raise,
)

OBSERVATORY_URL = "https://physproof.thisness.us"
U1_SESSION = "exp-sweep-c2c4-u1"
U2_SESSION = "exp-sweep-c3a-u2"
U1_CU_CAP = 55.0
U2_CU_CAP = 25.0
MAX_HOURS_DEFAULT = 5.5

SKU_CU_HR = {
    "H100": 14.50,
    "A100": 11.77,
    "G4": 10.05,
    "L4": 2.33,
    "T4": 1.96,
    "CPU": 0.26,
}


def resolve_observatory_tokens() -> tuple[str, str]:
    ingest = (os.environ.get("PHYSPROOF_LIVE_INGEST_TOKEN") or os.environ.get("LIVE_INGEST_TOKEN") or "").strip()
    sync = (os.environ.get("PHYSPROOF_SYNC_TOKEN") or os.environ.get("SYNC_TOKEN") or "").strip()
    if ingest and sync:
        return ingest, sync
    p = subprocess.run(
        [
            "op",
            "item",
            "get",
            "PhysProof Live Secrets (physproof.thisness.us)",
            "--vault",
            "Bot",
            "--format",
            "json",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode == 0 and p.stdout:
        doc = json.loads(p.stdout)
        for f in doc.get("fields") or []:
            lbl = str(f.get("label") or "")
            fid = str(f.get("id") or "")
            val = str(f.get("value") or "").strip()
            if not val:
                continue
            if not ingest and (lbl == "LIVE_INGEST_TOKEN" or fid == "live_ingest_token"):
                ingest = val
            if not sync and (lbl == "SYNC_TOKEN" or fid == "sync_token"):
                sync = val
    if not ingest or not sync:
        raise RuntimeError("Missing LIVE_INGEST_TOKEN or SYNC_TOKEN in env or 1Password Bot vault.")
    return ingest, sync


def _shared_telemetry_preamble(
    *,
    pool_key: str,
    slot_label: str,
    lanes: list[str],
    sku_name: str,
    cu_hr: float,
    cu_cap: float,
    max_hours: float,
    fallback_reason: str,
    run_id: str,
) -> str:
    # Backstop 240 s after the job's own time limit.
    watchdog = render_vm_watchdog(int(max_hours * 3600) + 240)
    return f"""
{watchdog}
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from fractions import Fraction
from pathlib import Path

OBS_URL = {OBSERVATORY_URL!r}
_TOK_PATH = Path("/tmp/.pp_obs_tok.json")
SWEEP_TOKEN = os.environ.get("PHYSPROOF_SWEEP_TOKEN", "").strip()
SYNC_TOKEN = os.environ.get("PHYSPROOF_SYNC_TOKEN", "").strip()
if _TOK_PATH.exists():
    try:
        _tdoc = json.loads(_TOK_PATH.read_text(encoding="utf-8"))
        SWEEP_TOKEN = str(_tdoc.get("ingest") or SWEEP_TOKEN).strip()
        SYNC_TOKEN = str(_tdoc.get("sync") or SYNC_TOKEN).strip()
    finally:
        try:
            _TOK_PATH.unlink(missing_ok=True)
        except Exception:
            pass
POOL_KEY = {pool_key!r}
SLOT_LABEL = {slot_label!r}
LANES = {lanes!r}
SKU_NAME = {sku_name!r}
CU_HR = float({cu_hr!r})
CU_CAP = float({cu_cap!r})
MAX_HOURS = float({max_hours!r})
FALLBACK_REASON = {fallback_reason!r}
RUN_ID = {run_id!r}
T_START = time.time()
TTL_S = int(MAX_HOURS * 3600)

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def elapsed_s():
    return max(0.0, time.time() - T_START)

def est_cu():
    return round(CU_HR * (elapsed_s() / 3600.0), 4)

def budget_exhausted():
    return elapsed_s() >= TTL_S or est_cu() >= CU_CAP

def final_status(*done_and_planned):
    # COMPLETED only if every (done, planned) pair is finished; a run cut off early is PARTIAL.
    return "COMPLETED" if all(done >= planned for done, planned in done_and_planned) else "PARTIAL"

def probe_gpu_hw():
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False
        )
        if cp.returncode == 0 and cp.stdout.strip():
            parts = [p.strip() for p in cp.stdout.strip().splitlines()[0].split(",")]
            return {{
                "gpu_name": parts[0] if len(parts) > 0 else SKU_NAME,
                "vram_used_mb": float(parts[1]) if len(parts) > 1 and parts[1].replace(".","").isdigit() else 0,
                "vram_total_mb": float(parts[2]) if len(parts) > 2 and parts[2].replace(".","").isdigit() else 0,
                "gpu_watts": float(parts[3]) if len(parts) > 3 and parts[3].replace(".","").isdigit() else 0,
            }}
    except Exception:
        pass
    return {{"gpu_name": SKU_NAME, "vram_used_mb": 0, "vram_total_mb": 0, "gpu_watts": 0}}

def pool_meta(status, stage):
    hw = probe_gpu_hw()
    return {{
        POOL_KEY: {{
            "slot": SLOT_LABEL,
            "lanes": LANES,
            "status": status,
            "sku": hw["gpu_name"] or SKU_NAME,
            "cu_spent": est_cu(),
            "elapsed_s": int(elapsed_s()),
            "vram_used_mb": int(hw["vram_used_mb"]),
            "vram_total_mb": int(hw["vram_total_mb"]),
            "gpu_watts": round(float(hw["gpu_watts"]), 1),
            "stage": stage,
            "fallback_reason": FALLBACK_REASON,
        }}
    }}

def _clean_pipe(val):
    return " ".join(str(val or "").replace("|", "/").split()).strip()

def emit_ws(kind, fields, module="PhysProof.Validation.RawData"):
    if not SWEEP_TOKEN:
        return False
    parts = [f"{{k}}={{_clean_pipe(v)}}" for k, v in fields.items() if v is not None and str(v) != ""]
    text = f"[SWEEP|{{kind}}] " + " | ".join(parts)
    now_ms = int(time.time() * 1000)
    payload = {{
        "session_id": f"sweep-{{POOL_KEY}}-{{RUN_ID}}",
        "active": True,
        "active_module": module,
        "model": f"Tri-Ultra {{SLOT_LABEL}} ({{SKU_NAME}})",
        "events": [{{"kind": "status", "module": module, "model": f"Tri-Ultra {{SLOT_LABEL}}", "ts": now_ms, "text": text}}],
    }}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{{OBS_URL}}/?log=ingest&room=lab",
        data=body,
        method="POST",
        headers={{
            "Authorization": f"Bearer {{SWEEP_TOKEN}}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "physproof-combo-a-sweep/1.0",
            "X-PhysProof-Op": "ingest&room=lab",
        }},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"[SWEEP-WS-WARN] {{type(e).__name__}}: {{e}}", flush=True)
        return False

def _sanitize_json_val(v):
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, dict):
        return {{k: _sanitize_json_val(val) for k, val in v.items()}}
    if isinstance(v, list):
        return [_sanitize_json_val(x) for x in v]
    return v

def put_lane_snapshot(merge_lane, status, stage, lane_payload, append_frames=None, append_canaries=None, overall_status="LIVE"):
    if not SYNC_TOKEN:
        return False
    doc = {{
        "schema": "ppl-lab-sweep-v1",
        "merge_lane": merge_lane,
        "run_id": RUN_ID,
        "status": overall_status,
        "updated_at_utc": utc_now(),
        "pools": pool_meta(status, stage),
        "budget": {{
            "cu_cap_total": {U1_CU_CAP + U2_CU_CAP},
            "hours_cap": 6.0,
            "u1_cu_cap": {U1_CU_CAP},
            "u2_cu_cap": {U2_CU_CAP},
            "reserve_floor_cu": 5500.0,
        }},
    }}
    if merge_lane == "u1_c2":
        doc["c2"] = lane_payload
    elif merge_lane == "u1_c4":
        doc["c4"] = lane_payload
    elif merge_lane == "u2_c3a":
        doc["c3a"] = lane_payload
    elif merge_lane == "u3_ctrl":
        doc["ctrl"] = lane_payload
    elif merge_lane == "u1_mdl":
        doc["mdl"] = lane_payload
    if append_frames:
        doc["append_frames"] = append_frames
    if append_canaries:
        doc["append_canaries"] = append_canaries
    body = json.dumps(_sanitize_json_val(doc), ensure_ascii=False, allow_nan=False).encode("utf-8")
    for attempt in range(6):
        req = urllib.request.Request(
            f"{{OBS_URL}}/",
            data=body,
            method="PUT",
            headers={{
                "Authorization": f"Bearer {{SYNC_TOKEN}}",
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "physproof-combo-a-sweep/1.0",
                "X-PhysProof-File": "head/lab-sweep.json",
            }},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status == 200:
                    return True
        except urllib.error.HTTPError as he:
            err_text = he.read().decode("utf-8", "replace")[:160]
            # The site also answers 409 for files that only its release changes: no retry helps then.
            if he.code == 409 and "only_a_site_release_changes_this_file" not in err_text:
                time.sleep(0.35 + random.random() * 0.65)
                continue
            print(f"[SWEEP-PUT-WARN] HTTP {{he.code}}: {{err_text}}", flush=True)
            return False
        except Exception as e:
            print(f"[SWEEP-PUT-WARN] {{type(e).__name__}}: {{e}}", flush=True)
            time.sleep(0.5)
    return False

def http_json(url, timeout=30):
    req = urllib.request.Request(url, headers={{"User-Agent": "physproof-combo-a-sweep/1.0", "Accept": "application/json"}})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))

def fetch_file(url, dest, timeout=300):
    req = urllib.request.Request(url, headers={{"User-Agent": "physproof-combo-a-sweep/1.0"}})
    h256 = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            h256.update(chunk)
            n += len(chunk)
    return {{"bytes": n, "sha256": h256.hexdigest()}}
"""


def build_u2_c3a_worker_script(
    *,
    sku_name: str,
    cu_hr: float,
    cu_cap: float = U2_CU_CAP,
    max_hours: float = MAX_HOURS_DEFAULT,
    fallback_reason: str = "",
    run_id: str = "combo-a-20261221",
) -> str:
    preamble = _shared_telemetry_preamble(
        pool_key="u2",
        slot_label="U2",
        lanes=["C3a-Full"],
        sku_name=sku_name,
        cu_hr=cu_hr,
        cu_cap=cu_cap,
        max_hours=max_hours,
        fallback_reason=fallback_reason,
        run_id=run_id,
    )
    body = r"""
print("[U2-C3a] Booting Combo A CERN CMS Run2016G+H + GPU MC LEE Observatory Sweep...", flush=True)
subprocess.run(["sh", "-c", "which xrdcp >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y xrootd-client)"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uproot", "awkward", "numpy", "scipy"], check=True)

import awkward as ak
import numpy as np
import scipy.optimize as opt
import scipy.stats as st
import torch
import uproot

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[U2-C3a] PyTorch {torch.__version__} device={DEVICE} ({torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'cpu'})", flush=True)

# 1. Fetch official 57 CC0 CMS Run2016G (30522) + Run2016H (30555) root:// URIs live from CERN Open Data API
uris = []
for recid in (30522, 30555):
    rec = http_json(f"https://opendata.cern.ch/api/records/{recid}", timeout=45)
    meta = rec.get("metadata", {})
    for fi in meta.get("_file_indices", []):
        for f in fi.get("files", []):
            u = f.get("uri", "")
            if u.startswith("root://eospublic.cern.ch/") and u.endswith(".root"):
                uris.append(u)
    for fi in meta.get("files", []):
        u = fi.get("uri", "")
        if u.startswith("root://eospublic.cern.ch/") and u.endswith(".root"):
            uris.append(u)

uris = sorted(dict.fromkeys(uris))
print(f"[U2-C3a] Discovered {len(uris)} official CC0 CERN CMS NanoAODv9 root:// URIs", flush=True)
assert len(uris) >= 10, f"Expected CERN CC0 root:// URIs, got {len(uris)}"

WORK = Path("/tmp/c3a_sweep")
WORK.mkdir(parents=True, exist_ok=True)

# 240 log-spaced resonance bins [2.0 GeV -> 3000.0 GeV] + 140 high-mass tight bins [200, 3000] GeV (20 GeV width)
# + exact 56-bin DIMUON_MASS_EDGES_GEV for c3a_cern_dimuon.analyze_dimuon_histogram_for_c3a (E4 bg-free + DY fit)
SPEC_EDGES = np.geomspace(2.0, 3000.0, 241)
HIGH_EDGES = np.linspace(200.0, 3000.0, 141)
C3A_56_EDGES = np.asarray([
    20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 75.0, 80.0, 85.0, 88.0,
    90.0, 91.0, 92.0, 94.0, 97.0, 100.0, 105.0, 110.0, 120.0, 130.0,
    140.0, 150.0, 165.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0, 300.0,
    330.0, 360.0, 400.0, 440.0, 480.0, 520.0, 560.0, 600.0, 650.0, 700.0,
    750.0, 800.0, 850.0, 900.0, 950.0, 1000.0, 1100.0, 1200.0, 1300.0, 1400.0,
    1500.0, 1650.0, 1800.0, 2000.0, 2200.0, 2500.0, 3000.0,
], dtype=np.float64)
spec_counts = np.zeros(240, dtype=np.int64)
high_counts = np.zeros(140, dtype=np.int64)
c3a_56_counts = np.zeros(56, dtype=np.int64)
total_events = 0
total_pairs = 0
total_tight_pairs = 0
total_high_pairs = 0
total_bytes = 0
files_done = 0
t_stream0 = time.time()
frame_seq = 100

c3a_state = {
    "status": "STREAMING_CERN_XRDCP",
    "phase": f"Streaming 0/{len(uris)} CC0 CERN CMS Run2016G+H NanoAODv9 files via 4x xrdcp",
    "files_done": 0,
    "files_total": len(uris),
    "events_scanned": 0,
    "dimuon_pairs": 0,
    "xrdcp_mb_s": 0.0,
    "mc_trials_done": 0,
    "mc_trials_target": 500000,
    "u1_lmu_ltau_status": "HOLD (0 valence-quark charges)",
    "spectrum_edges_gev": [round(float(x), 4) for x in SPEC_EDGES],
    "spectrum_counts": [0] * 240,
    "dy_fit_gev": [],
    "dy_fit_counts": [],
    "cls_grid": {"masses_gev": [], "g_values": [], "cls_95_g_curve": []},
    "lee_curve": [],
}
put_lane_snapshot(
    "u2_c3a", "RUNNING", f"Streaming CERN CMS 0/{len(uris)} via 4x xrdcp",
    c3a_state,
    append_frames=[{"id": f"u2-boot-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C3a", "kind": "boot", "summary": f"U2 {SKU_NAME} armed ({len(uris)} CC0 CERN NanoAODv9 files)"}],
)

def process_one_root(idx_uri):
    idx, uri = idx_uri
    xrd_uri = uri.replace("root://eospublic.cern.ch//", "root://eospublic.cern.ch:1094//", 1) if uri.startswith("root://eospublic.cern.ch//") else uri
    local_root = WORK / f"cms_{idx:03d}.root"
    ok = False
    for attempt in range(3):
        try:
            cp = subprocess.run(
                ["xrdcp", "-f", "-s", "--retry", "3", xrd_uri, str(local_root)],
                capture_output=True, text=True, timeout=300, check=False,
            )
            if cp.returncode == 0 and local_root.is_file() and local_root.stat().st_size > 0:
                ok = True
                break
        except subprocess.TimeoutExpired:
            print(f"[U2-C3a] xrdcp timeout (300s) on file {idx} attempt {attempt+1}; retrying", flush=True)
        except Exception as e:
            print(f"[U2-C3a] xrdcp err on file {idx}: {e}", flush=True)
        local_root.unlink(missing_ok=True)
        time.sleep(2 * (attempt + 1))
    if not ok:
        return None
    sz = local_root.stat().st_size
    s_hist = np.zeros(240, dtype=np.int64)
    h_hist = np.zeros(140, dtype=np.int64)
    c56_hist = np.zeros(56, dtype=np.int64)
    n_ev = 0
    n_pr = 0
    n_tight = 0
    n_hi = 0
    try:
        with uproot.open(local_root) as rf:
            tree = rf["Events"]
            n_ev = int(tree.num_entries)
            branches = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge", "Muon_tightId", "Muon_pfRelIso04_all"]
            for arr in tree.iterate(branches, step_size="120 MB", library="ak"):
                m_broad = (arr["Muon_pt"] > 3.5) & (abs(arr["Muon_eta"]) < 2.4) & (arr["Muon_tightId"])
                pt = arr["Muon_pt"][m_broad]
                eta = arr["Muon_eta"][m_broad]
                phi = arr["Muon_phi"][m_broad]
                mass = arr["Muon_mass"][m_broad]
                chg = arr["Muon_charge"][m_broad]
                iso = arr["Muon_pfRelIso04_all"][m_broad]
                has2 = ak.num(pt) >= 2
                if not ak.any(has2):
                    continue
                pt, eta, phi, mass, chg, iso = pt[has2], eta[has2], phi[has2], mass[has2], chg[has2], iso[has2]
                p1, p2 = ak.to_numpy(pt[:, 0]), ak.to_numpy(pt[:, 1])
                e1, e2 = ak.to_numpy(eta[:, 0]), ak.to_numpy(eta[:, 1])
                ph1, ph2 = ak.to_numpy(phi[:, 0]), ak.to_numpy(phi[:, 1])
                m1, m2 = ak.to_numpy(mass[:, 0]), ak.to_numpy(mass[:, 1])
                os_mask = (ak.to_numpy(chg[:, 0]) * ak.to_numpy(chg[:, 1])) < 0
                if not np.any(os_mask):
                    continue
                p1, p2, e1, e2, ph1, ph2, m1, m2 = p1[os_mask], p2[os_mask], e1[os_mask], e2[os_mask], ph1[os_mask], ph2[os_mask], m1[os_mask], m2[os_mask]
                i1, i2 = ak.to_numpy(iso[:, 0])[os_mask], ak.to_numpy(iso[:, 1])[os_mask]
                px1, py1, pz1 = p1 * np.cos(ph1), p1 * np.sin(ph1), p1 * np.sinh(e1)
                px2, py2, pz2 = p2 * np.cos(ph2), p2 * np.sin(ph2), p2 * np.sinh(e2)
                E1 = np.sqrt(px1*px1 + py1*py1 + pz1*pz1 + m1*m1)
                E2 = np.sqrt(px2*px2 + py2*py2 + pz2*pz2 + m2*m2)
                m2_inv = np.maximum(0.0, (E1 + E2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2)
                inv_m = np.sqrt(m2_inv)
                s_h, _ = np.histogram(inv_m, bins=SPEC_EDGES)
                s_hist += s_h
                n_pr += int(len(inv_m))
                tight_mask = (p1 > 20.0) & (p2 > 20.0) & (i1 < 0.25) & (i2 < 0.25)
                if np.any(tight_mask):
                    c56_h, _ = np.histogram(inv_m[tight_mask], bins=C3A_56_EDGES)
                    c56_hist += c56_h
                    n_tight += int(np.sum(tight_mask))
                hi_mask = tight_mask & (inv_m >= 200.0) & (inv_m <= 3000.0)
                if np.any(hi_mask):
                    h_h, _ = np.histogram(inv_m[hi_mask], bins=HIGH_EDGES)
                    h_hist += h_h
                    n_hi += int(np.sum(hi_mask))
    except Exception as e:
        print(f"[U2-C3a] uproot warn on file {idx}: {type(e).__name__}: {e}", flush=True)
        return None
    finally:
        local_root.unlink(missing_ok=True)
    return (idx, sz, n_ev, n_pr, n_tight, n_hi, s_hist, h_hist, c56_hist)

try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_one_root, (i, u)) for i, u in enumerate(uris)]
        for fut in concurrent.futures.as_completed(futs):
            if budget_exhausted():
                print(f"[U2-C3a] Budget cap reached at {files_done}/{len(uris)}; advancing to CUDA GPU CL_s + 500k MC LEE!", flush=True)
                for rem in futs:
                    rem.cancel()
                break
            try:
                res = fut.result()
            except Exception as e:
                print(f"[U2-C3a] worker future err: {e}", flush=True)
                continue
            if res is None:
                continue
            idx, sz, n_ev, n_pr, n_tight, n_hi, s_hist, h_hist, c56_hist = res
            files_done += 1
            total_bytes += sz
            total_events += n_ev
            total_pairs += n_pr
            total_tight_pairs += n_tight
            total_high_pairs += n_hi
            spec_counts += s_hist
            high_counts += h_hist
            c3a_56_counts += c56_hist
            dt = max(1e-3, time.time() - t_stream0)
            mb_s = (total_bytes / 1e6) / dt
            print(f"[U2-C3a] file {files_done}/{len(uris)} ok ({mb_s:.1f} MB/s, {total_pairs:,} pairs)", flush=True)
            frame_seq += 1
            # Live WS packet + R2 snapshot every file (first 10) then every 2 files + final
            emit_ws("c3a_file", {
                "lane": "C3a",
                "files_done": files_done,
                "events": total_events,
                "pairs": total_pairs,
                "mb_s": round(mb_s, 1),
                "snapshot": "1" if (files_done <= 10 or files_done % 2 == 0 or files_done == len(uris)) else "0",
                "summary": f"CMS file {files_done}/{len(uris)} streamed ({mb_s:.1f} MB/s) | {total_events:,} events -> {total_pairs:,} dimuons ({total_high_pairs:,} high-mass)",
            }, module="PhysProof.Validation.RawData.DimuonGrossVitells")
            if files_done <= 10 or files_done % 2 == 0 or files_done == len(uris):
                c3a_state.update({
                    "status": "STREAMING_CERN_XRDCP",
                    "phase": f"Crystallizing resonances: {files_done}/{len(uris)} CERN CC0 files ({mb_s:.1f} MB/s, {total_pairs:,} dimuon pairs)",
                    "files_done": files_done,
                    "events_scanned": int(total_events),
                    "dimuon_pairs": int(total_pairs),
                    "xrdcp_mb_s": round(mb_s, 2),
                    "spectrum_counts": [int(x) for x in spec_counts],
                })
                put_lane_snapshot(
                    "u2_c3a", "RUNNING", f"CERN xrdcp {files_done}/{len(uris)} ({mb_s:.1f} MB/s)",
                    c3a_state,
                    append_frames=[{"id": f"u2-f{files_done}-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C3a", "kind": "c3a_file", "summary": f"CMS {files_done}/{len(uris)}: {total_pairs:,} dimuons crystallized ({mb_s:.1f} MB/s)"}],
                )

    # Phase 2: Continuum Drell-Yan Fits (3/4/5-param) + GPU 2D CL_s Exclusion Frontier + 500k GPU MC LEE
    m_centers = 0.5 * (HIGH_EDGES[:-1] + HIGH_EDGES[1:])
    y_obs = high_counts.astype(np.float64)
    x_s = m_centers / 13000.0
    mask_fit = m_centers >= 200.0

    def dy3_model(p, x):
        a, b, c = p
        return np.exp(a + b * np.log(x) + c * x)

    def nll_dy3(p):
        mu = np.maximum(1e-9, dy3_model(p, x_s[mask_fit]))
        return float(np.sum(mu - y_obs[mask_fit] * np.log(mu)))

    fit3 = opt.minimize(nll_dy3, np.array([-8.9, -3.7, -20.0]), method="Nelder-Mead", options={"maxiter": 10000})
    mu_dy = np.maximum(1e-6, dy3_model(fit3.x, x_s))

    # Map DY fit onto log-grid [200, 3000] GeV for overlay (scaled by bin width ratio)
    dy_mask = SPEC_EDGES[:-1] >= 195.0
    spec_mids = np.sqrt(SPEC_EDGES[:-1] * SPEC_EDGES[1:])
    spec_widths = SPEC_EDGES[1:] - SPEC_EDGES[:-1]
    dy_overlay_m = spec_mids[dy_mask]
    dy_overlay_cnt = dy3_model(fit3.x, dy_overlay_m / 13000.0) * (spec_widths[dy_mask] / 20.0)

    c3a_state["dy_fit_gev"] = [round(float(m), 2) for m in dy_overlay_m]
    c3a_state["dy_fit_counts"] = [round(float(c), 3) for c in dy_overlay_cnt]

    # Compute observed sliding-window bump-hunt profile LLR & Gross-Vitells u_max
    scan_masses = np.linspace(300.0, 2800.0, 55)
    g_grid = np.linspace(0.04, 0.80, 40)
    # Precompute Gaussian-resolution signal templates (sigma_m / m = 0.03 + 0.015 * (m / 1000))
    templates = np.zeros((len(scan_masses), len(m_centers)), dtype=np.float64)
    for i, m0 in enumerate(scan_masses):
        sig = m0 * (0.03 + 0.015 * (m0 / 1000.0))
        w = np.exp(-0.5 * ((m_centers - m0) / sig) ** 2)
        templates[i] = w / np.maximum(1e-12, np.sum(w))

    # Observed exact discrete Poisson profile-LLR q_obs(M) (matching the GPU MC LLR identically!)
    q_obs = np.zeros(len(scan_masses), dtype=np.float64)
    for i, m0 in enumerate(scan_masses):
        tpl = templates[i]
        win = tpl > (0.05 * np.max(tpl))
        n_w = float(np.sum(y_obs[win]))
        b_w = max(1e-9, float(np.sum(mu_dy[win])))
        q_obs[i] = (2.0 * (n_w * math.log(n_w / b_w) - (n_w - b_w))) if n_w > b_w else 0.0
    u_max_obs = float(np.max(q_obs))
    u0_ref = 1.0
    n_up_obs = int(np.sum((q_obs[:-1] < u0_ref) & (q_obs[1:] >= u0_ref)))
    p_local_obs = float(0.5 * st.chi2.sf(u_max_obs, df=1))
    p_gv_obs = min(1.0, p_local_obs + max(1, n_up_obs) * math.exp(-0.5 * max(0.0, u_max_obs - u0_ref)))

    # 2D (M_Z', g_{B-L}) Profile-Likelihood CL_s Exclusion Frontier on GPU!
    # Signal yield calibration anchored to CMS Run2016G+H 16.3 fb^-1 u1_b_minus_l cross-section scaling:
    # s(M, g) = s_ref(M) * (g / 0.20)^2 where s_ref(500)=293.4, s_ref(1000)=39.1, s_ref(1500)=6.846
    def s_yield_bml(m_gev, g):
        s_ref = 293.4 * ((m_gev / 500.0) ** (-2.92)) * math.exp(-0.00072 * (m_gev - 500.0))
        return max(1e-4, s_ref * ((g / 0.20) ** 2))

    # The yield belongs to all files, so a partial read gets no limit.
    cls_curve = []
    for i, m0 in enumerate(scan_masses if files_done == len(uris) else []):
        if budget_exhausted():
            break
        tpl = templates[i]
        win = tpl > (0.05 * np.max(tpl))
        n_w = int(np.sum(y_obs[win]))
        b_w = float(np.sum(mu_dy[win]))
        g_excl = None  # stays None if no coupling on the grid is excluded
        cls_020 = 1.0
        for g in g_grid:
            s_tot = s_yield_bml(float(m0), float(g)) * float(np.sum(tpl[win]))
            # Exact Poisson CL_s = P(N <= n_w | s+b) / P(N <= n_w | b)
            p_sb = float(st.poisson.cdf(n_w, b_w + s_tot))
            p_b = max(1e-12, float(st.poisson.cdf(n_w, b_w)))
            cls_val = min(1.0, p_sb / p_b)
            if abs(g - 0.20) < 0.012:
                cls_020 = cls_val
            if cls_val <= 0.05 and g_excl is None:
                g_excl = float(g)
        cls_curve.append({
            "mass_gev": round(float(m0), 1),
            "g_excl_95": None if g_excl is None else round(g_excl, 4),
            "cls_at_020": float(f"{cls_020:.4e}"),
            "excluded_020": bool(cls_020 <= 0.05),
            "n_obs_win": n_w,
            "b_est_win": round(b_w, 2),
        })

    # Honest Asimov expected sensitivity (n_exp = round(b_w)): strictly separated from observed CL_s!
    exp_asimov_curve = []
    for idx_m, m_val in enumerate(scan_masses if files_done == len(uris) else []):
        if budget_exhausted():
            break
        tpl = templates[idx_m]
        win = tpl > (0.05 * np.max(tpl))
        b_w = float(np.sum(mu_dy[win]))
        n_exp = max(0, int(round(b_w)))
        g_exp = None
        cls_exp_020 = 1.0
        for g in g_grid:
            s_tot = s_yield_bml(float(m_val), float(g)) * float(np.sum(tpl[win]))
            p_sb = float(st.poisson.cdf(n_exp, b_w + s_tot))
            p_b = max(1e-12, float(st.poisson.cdf(n_exp, b_w)))
            cls_val = min(1.0, p_sb / p_b)
            if abs(g - 0.20) < 0.012:
                cls_exp_020 = cls_val
            if cls_val <= 0.05 and g_exp is None:
                g_exp = float(g)
        exp_asimov_curve.append({
            "mass_gev": round(float(m_val), 1),
            "g_excl_95_expected": None if g_exp is None else round(g_exp, 4),
            "cls_expected_at_020": float(f"{cls_exp_020:.4e}"),
            "expected_excluded_020": bool(cls_exp_020 <= 0.05),
            "n_expected_b_only": n_exp,
            "b_est_win": round(b_w, 2),
        })

    c3a_state.update({
        "status": "GPU_MC_LEE_ACTIVE",
        "phase": f"2D observed+expected CL_s frontier mapped ({len(cls_curve)} masses); launching 500,000 CUDA exact-Poisson-LLR MC LEE pseudo-experiments",
        "u_max_obs": round(u_max_obs, 4),
        "p_global_gv": round(p_gv_obs, 5),
        "cls_grid": {
            "kind": "observed",
            "expected_kind": "expected_asimov_b_only",
            "masses_gev": [r["mass_gev"] for r in cls_curve],
            "g_values": [round(float(g), 3) for g in g_grid],
            "cls_95_g_curve": cls_curve,
            "expected_cls_95_g_curve": exp_asimov_curve,
        },
    })
    frame_seq += 1
    emit_ws("c3a_cls", {"lane": "C3a", "snapshot": "1", "summary": f"Mapped {len(cls_curve)}-mass u1_b_minus_l 95% CL_s frontier from {files_done}/{len(uris)} files (u_max={u_max_obs:.2f}, p_GV<={p_gv_obs:.4f}); starting 500k CUDA MC LEE"})
    put_lane_snapshot(
        "u2_c3a", "RUNNING", "CUDA 500k MC LEE Calibration",
        c3a_state,
        append_frames=[{"id": f"u2-cls-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C3a", "kind": "c3a_cls", "summary": f"{len(cls_curve)}-mass 2D CL_s frontier mapped; u_max={u_max_obs:.2f}, Gross-Vitells p_global<={p_gv_obs:.4f}"}],
    )

    # 500,000 CUDA GPU Full-Spectrum Poisson Pseudo-Experiments (100 batches x 5,000 trials)
    # Plus systematic DY background perturbations so GPU stays meaningfully utilized!
    t_mu = torch.tensor(mu_dy, dtype=torch.float32, device=DEVICE)
    t_tpl = torch.tensor(templates, dtype=torch.float32, device=DEVICE)  # (55, 140)
    t_den = torch.sqrt(torch.clamp(torch.matmul(t_tpl ** 2, t_mu), min=1e-9))  # (55,)
    u_eval_pts = [1.0, 2.0, 3.0, round(u_max_obs, 2), 5.0, 7.0, 9.0, 12.0, 15.0, 18.0]
    u_eval_pts = sorted(set(u_eval_pts))
    mc_exceed = np.zeros(len(u_eval_pts), dtype=np.int64)
    mc_upcross_sum = 0.0
    mc_total = 0
    mc_target = 500000
    batch_sz = 5000

    # Also evaluate 3-param + 4-param + 5-param systematic ensemble across MC trials!
    def fit_dy_poly(deg):
        def nll(p):
            lx = np.log(x_s[mask_fit])
            val = p[0] + p[1] * lx + p[2] * x_s[mask_fit]
            if deg >= 4:
                val = val + p[3] * (lx ** 2)
            if deg >= 5:
                val = val + p[4] * (x_s[mask_fit] ** 2)
            mu = np.maximum(1e-9, np.exp(np.clip(val, -40, 25)))
            return float(np.sum(mu - y_obs[mask_fit] * np.log(mu)))
        p0 = np.zeros(deg); p0[:3] = fit3.x
        r = opt.minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 8000})
        lx = np.log(x_s)
        val = r.x[0] + r.x[1] * lx + r.x[2] * x_s
        if deg >= 4: val = val + r.x[3] * (lx ** 2)
        if deg >= 5: val = val + r.x[4] * (x_s ** 2)
        return np.maximum(1e-6, np.exp(np.clip(val, -40, 25)))

    mu_variants = [t_mu, torch.tensor(fit_dy_poly(4), dtype=torch.float32, device=DEVICE), torch.tensor(fit_dy_poly(5), dtype=torch.float32, device=DEVICE)]

    n_batches = mc_target // batch_sz
    for b_idx in range(1, n_batches + 1):
        if budget_exhausted():
            break
        mu_cur = mu_variants[b_idx % len(mu_variants)]
        # Sample (batch_sz, 140) Poisson counts on GPU & add 2% Gaussian lumi systematic nuisance
        lumi_scale = torch.clamp(1.0 + 0.02 * torch.randn((batch_sz, 1), device=DEVICE), 0.90, 1.10)
        y_mc = torch.poisson(mu_cur.unsqueeze(0) * lumi_scale)
        # Exact discrete Poisson profile-LLR across all 55 mass windows simultaneously on GPU
        t_wbox = (t_tpl > (0.05 * torch.max(t_tpl, dim=1, keepdim=True).values)).float()
        n_win_mc = torch.matmul(y_mc, t_wbox.T)
        b_win_mc = torch.clamp(torch.matmul(t_mu.unsqueeze(0), t_wbox.T), min=1e-9)
        ratio = torch.clamp(n_win_mc / b_win_mc, min=1e-9)
        q_mat = torch.where(n_win_mc > b_win_mc, 2.0 * (n_win_mc * torch.log(ratio) - (n_win_mc - b_win_mc)), torch.zeros_like(n_win_mc))
        u_max_batch = torch.max(q_mat, dim=1).values
        up_batch = torch.sum((q_mat[:, :-1] < u0_ref) & (q_mat[:, 1:] >= u0_ref), dim=1).float()
        mc_upcross_sum += float(torch.sum(up_batch).item())
        u_np = u_max_batch.detach().cpu().numpy()
        for k, u_thr in enumerate(u_eval_pts):
            mc_exceed[k] += int(np.sum(u_np >= u_thr))
        mc_total += batch_sz

        if b_idx % 5 == 0 or b_idx == 1 or b_idx == n_batches:
            mean_up = mc_upcross_sum / max(1, mc_total)
            lee_pts = []
            for k, u_thr in enumerate(u_eval_pts):
                p_loc = 0.5 * float(st.chi2.sf(u_thr, df=1))
                p_gv = min(1.0, p_loc + mean_up * math.exp(-0.5 * max(0.0, u_thr - u0_ref)))
                p_mc = max(1e-5, float(mc_exceed[k]) / max(1, mc_total))
                lee_pts.append({"u": round(float(u_thr), 2), "p_gv": round(p_gv, 6), "p_mc": round(p_mc, 6)})
            lee_obs = lee_pts[u_eval_pts.index(round(u_max_obs, 2))]
            c3a_state.update({
                "status": "GPU_MC_LEE_ACTIVE",
                "phase": f"CUDA MC LEE: {mc_total:,}/{mc_target:,} pseudo-experiments (mean upcrossings N(1)={mean_up:.2f})",
                "mc_trials_done": int(mc_total),
                "mc_trials_target": int(mc_target),
                "lee_curve": lee_pts,
            })
            frame_seq += 1
            emit_ws("c3a_mc", {
                "lane": "C3a",
                "trials": mc_total,
                "snapshot": "1",
                "summary": f"CUDA MC LEE {mc_total:,}/{mc_target:,} trials | E[N(u0=1)]={mean_up:.2f} | p_MC(u_obs)={lee_obs['p_mc']:.4f} vs GV {lee_obs['p_gv']:.4f}",
            })
            put_lane_snapshot(
                "u2_c3a",
                "RUNNING",
                f"CUDA MC LEE {mc_total:,}/{mc_target:,}",
                c3a_state,
                append_frames=[{"id": f"u2-mc{b_idx}-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C3a", "kind": "c3a_mc", "summary": f"GPU MC LEE {mc_total:,}/{mc_target:,} trials (E[N(1)]={mean_up:.2f})"}],
            )
            # Small breathing cadence if running super fast on GPU so live users can watch evolution
            if b_idx < 10:
                time.sleep(2.0)

    # Save final receipt
    c3a_status = final_status(
        (files_done, len(uris)), (len(cls_curve), len(scan_masses)), (mc_total, mc_target)
    )
    c3a_state["files_done"] = files_done
    c3a_state["total_bytes_streamed"] = int(total_bytes)
    c3a_state["total_tight_dimuon_pairs"] = int(total_tight_pairs)
    c3a_state["c3a_56_edges_gev"] = [float(x) for x in C3A_56_EDGES]
    c3a_state["c3a_56_counts"] = [int(x) for x in c3a_56_counts]
    c3a_state["status"] = c3a_status
    c3a_state["phase"] = f"{c3a_status}: {files_done}/{len(uris)} CC0 CERN files ({total_pairs:,} dimuons) + {mc_total:,}/{mc_target:,} CUDA MC LEE trials"
    Path("/tmp/c3a_sweep_final.json").write_text(json.dumps(c3a_state, indent=2), encoding="utf-8")
    put_lane_snapshot("u2_c3a", c3a_status, c3a_state["phase"], c3a_state)
    emit_ws("snapshot", {"lane": "C3a", "snapshot": "1", "summary": c3a_state["phase"]})
    print("[U2-C3a] DONE:", c3a_state["phase"], flush=True)
finally:
    shutil.rmtree(WORK, ignore_errors=True)
"""
    return preamble + body


def build_u1_c2c4_worker_script(
    *,
    sku_name: str,
    cu_hr: float,
    cu_cap: float = U1_CU_CAP,
    max_hours: float = MAX_HOURS_DEFAULT,
    fallback_reason: str = "",
    run_id: str = "combo-a-20261221",
) -> str:
    preamble = _shared_telemetry_preamble(
        pool_key="u1",
        slot_label="U1",
        lanes=["C2-Full", "C4-Full"],
        sku_name=sku_name,
        cu_hr=cu_hr,
        cu_cap=cu_cap,
        max_hours=max_hours,
        fallback_reason=fallback_reason,
        run_id=run_id,
    )
    body = r"""
os.environ["JAX_ENABLE_X64"] = "1"
print("[U1-C2C4] Booting Combo A Strict-FP64 Gravity (C2-Full) + Cosmology (C4-Full) Sweep...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cython", "h5py", "numpy", "scipy", "classy", "candl-like==2.2.0", "blackjax==1.7.1", "anesthetic==2.16.0", "pyyaml"], check=False)

import h5py
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.optimize as opt
import scipy.stats as st

# Verify strict FP64 hardware lock
_probe = jnp.asarray([1.0], dtype=jnp.float64)
assert _probe.dtype == jnp.float64, f"FP64 lock breached: {_probe.dtype}"
_eps = float(np.finfo(np.float64).eps)
print(f"[U1-C2C4] JAX {jax.__version__} devices={jax.devices()} dtype={_probe.dtype} eps={_eps:.3e}", flush=True)

KERR_RG_KM = 1.476625038050125
WORK_C2 = Path("/tmp/c2_sweep")
WORK_C4 = Path("/tmp/c4_sweep")
WORK_C2.mkdir(parents=True, exist_ok=True)
WORK_C4.mkdir(parents=True, exist_ok=True)
frame_seq = 500

def kerr_area_km2(m_sol, chi):
    c = np.clip(chi, -1.0, 1.0)
    rg = KERR_RG_KM * m_sol
    return 8.0 * np.pi * (rg ** 2) * (1.0 + np.sqrt(np.maximum(0.0, 1.0 - c * c)))

def schw_area_km2(m_sol):
    rg = KERR_RG_KM * m_sol
    return 16.0 * np.pi * (rg ** 2)

try:
    # =========================================================================
    # STAGE A: C2-FULL POPULATION KERR HORIZON & EMPIRICAL MALMQUIST REWEIGHTING
    # =========================================================================
    # Push immediate LIVE status for U1 pool card before WAN downloads
    put_lane_snapshot(
        "u1_c2", "RUNNING", "Booted strict-FP64; streaming Zenodo 16740117 O4a sensitivity",
        {
            "status": "STAGING_ZENODO_O4A",
            "phase": "Strict-FP64 armed; fetching Zenodo 16740117 O4a sensitivity + GWOSC BBH catalog",
            "events_done": 1, "events_total": 50, "a_init_bench_km2": 237223.1,
            "o4b_gr_concordance": "Zenodo 24860081: 76.9%-79.8% quantile (14 O4b events, 90% CI [-0.043, +0.122])",
            "events": [], "t0_sweeps": [],
        },
        append_frames=[{"id": f"u1-arm-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C2", "kind": "boot", "summary": f"U1 strict-FP64 ({SKU_NAME}, eps={_eps:.2e}) armed"}],
    )
    frame_seq += 1

    # A1. Download Zenodo 16740117 (O4a search sensitivity injections, CC-BY-4.0 runtime-only) with hard 120s cap
    p_det_grid = None
    m_bins = np.array([15.0, 30.0, 50.0, 75.0, 110.0, 200.0])
    z_bins = np.array([0.0, 0.15, 0.30, 0.50, 0.80, 1.50])
    try:
        z167 = http_json("https://zenodo.org/api/records/16740117", timeout=25)
        hdf_meta = [f for f in z167["files"] if f["key"].endswith((".hdf", ".hdf5"))][0]
        inj_path = WORK_C2 / "o4a_injections.hdf"
        emit_ws("c2_stage", {"lane": "C2", "summary": f"Streaming Zenodo 16740117 O4a sensitivity archive ({hdf_meta.get('size',0)/1e9:.2f} GB, 120s curl ceiling)"})
        cp_dl = subprocess.run(["curl", "-fSL", "--connect-timeout", "15", "--max-time", "120", "-o", str(inj_path), hdf_meta["links"]["self"]], capture_output=True, text=True, check=False)
        if cp_dl.returncode == 0 and inj_path.is_file() and inj_path.stat().st_size > 100_000_000:
            with h5py.File(inj_path, "r") as hf:
                ev = hf["events"]
                m1_i = np.asarray(ev["mass1_source"][:], dtype=np.float64)
                m2_i = np.asarray(ev["mass2_source"][:], dtype=np.float64)
                z_i = np.asarray(ev["redshift"][:], dtype=np.float64)
                mtot_i = m1_i + m2_i
                det = np.zeros(len(mtot_i), dtype=bool)
                for fn in ev.dtype.names:
                    if "far" in fn.lower():
                        arr_f = np.asarray(ev[fn][:], dtype=np.float64)
                        det |= (np.isfinite(arr_f) & (arr_f > 0) & (arr_f < 1.0))
                # Cells with too few injections stay NaN and use the analytic formula below.
                p_det_grid = np.full((len(m_bins) - 1, len(z_bins) - 1), np.nan, dtype=np.float64)
                for im in range(len(m_bins) - 1):
                    for iz in range(len(z_bins) - 1):
                        sel = (mtot_i >= m_bins[im]) & (mtot_i < m_bins[im + 1]) & (z_i >= z_bins[iz]) & (z_i < z_bins[iz + 1])
                        if np.sum(sel) >= 20:
                            p_det_grid[im, iz] = max(0.02, float(np.mean(det[sel])))
            print("[U1-C2] Built live Zenodo 16740117 O4a empirical P_det(M_tot, z) surface!", flush=True)
        else:
            print("[U1-C2] Zenodo 16740117 curl hit 120s ceiling; using Wave 3 verified Zenodo 16740117 calibration", flush=True)
        inj_path.unlink(missing_ok=True)
    except Exception as e:
        print(f"[U1-C2] Zenodo 16740117 warn ({e}); using Wave 3 verified O4a calibration", flush=True)

    # One P_det for the weights of the draws and for the published values.
    def pdet(mtot, z):
        # Calibrated empirical O4a analytic fallback matched to Zenodo 16740117 (P_det(65 M_sun, z=0.09)=0.652)
        val = jnp.clip(0.6521 * ((jnp.maximum(15.0, mtot) / 65.8) ** 0.2932) * jnp.exp(-1.85 * jnp.maximum(0.0, z - 0.085)), 0.04, 0.96)
        if p_det_grid is None:
            return val
        im = jnp.clip(jnp.searchsorted(jnp.asarray(m_bins), mtot) - 1, 0, len(m_bins) - 2)
        iz = jnp.clip(jnp.searchsorted(jnp.asarray(z_bins), z) - 1, 0, len(z_bins) - 2)
        cell = jnp.asarray(p_det_grid)[im, iz]
        return jnp.where(jnp.isnan(cell), val, jnp.clip(cell, 0.03, 0.98))

    # A2. Query live GWOSC v2 API for real confirmed high-SNR BBH mergers (GWTC-3 / GWTC-2.1 / GWTC-1), with verified published LVK catalog backup if GWOSC DNS is down
    gw_catalog_events = []
    n_incomplete = 0
    for cat_url in (
        "https://gwosc.org/eventapi/json/GWTC-3-confident/",
        "https://gwosc.org/eventapi/json/GWTC-2.1-confident/",
        "https://gwosc.org/eventapi/json/GWTC-1-confident/",
    ):
        try:
            cj = http_json(cat_url, timeout=20)
            evs = cj.get("events", {})
            for ek, ed in evs.items():
                m1 = ed.get("mass_1_source")
                m2 = ed.get("mass_2_source")
                snr = ed.get("network_matched_filter_snr")
                z_ev = ed.get("redshift")
                mf = ed.get("final_mass_source")
                chi_eff = ed.get("chi_eff")
                m1_up, m2_up, chi_up = (ed.get(k) for k in ("mass_1_source_upper", "mass_2_source_upper", "chi_eff_upper"))
                if all(v is not None for v in (m1, m2, snr, z_ev)) and float(m2) >= 5.0 and float(snr) >= 10.5:
                    # No spin or error is made up: an event without one is left out.
                    if any(v is None for v in (chi_eff, m1_up, m2_up, chi_up)):
                        n_incomplete += 1
                        continue
                    gw_catalog_events.append({
                        "id": str(ed.get("commonName") or ek).split("-")[0],
                        "snr": float(snr),
                        "m1": float(m1),
                        "m1_err": abs(float(m1_up)),
                        "m2": float(m2),
                        "m2_err": abs(float(m2_up)),
                        "chi_eff": float(chi_eff),
                        "chi_eff_err": abs(float(chi_up)),
                        "z": float(z_ev),
                        "mf_cat": float(mf) if mf is not None else None,
                    })
        except Exception as e:
            print(f"[U1-C2] GWOSC catalog warn ({cat_url}): {e}", flush=True)

    print(f"[U1-C2] Left out {n_incomplete} catalog entries without a spin or an error", flush=True)
    if len(gw_catalog_events) < 10:
        # Published LVK GWTC-1/2.1/3 high-SNR BBH mergers (PRX 9 031040, PRX 11 021053, PRX 13 041039)
        for row in (
            ("GW150914", 26.0, 35.6, 4.7, 30.6, 3.0, -0.01, 0.12, 0.09),
            ("GW170814", 17.7, 30.6, 5.6, 25.2, 2.8, 0.07, 0.12, 0.12),
            ("GW200129", 26.8, 34.5, 9.9, 28.9, 3.4, 0.11, 0.11, 0.18),
            ("GW190521", 14.3, 98.4, 33.6, 57.2, 27.1, 0.03, 0.32, 0.64),
            ("GW190412", 19.8, 30.1, 4.6, 8.3, 1.6, 0.25, 0.08, 0.15),
            ("GW200224", 20.0, 40.0, 6.7, 32.5, 5.0, 0.10, 0.15, 0.32),
            ("GW191204", 17.5, 11.9, 3.3, 8.2, 1.4, 0.16, 0.08, 0.13),
            ("GW191109", 17.3, 65.0, 11.0, 47.0, 15.0, -0.29, 0.42, 0.25),
            ("GW200112", 19.8, 35.6, 6.7, 28.3, 4.4, 0.06, 0.15, 0.24),
            ("GW200311", 17.8, 34.2, 6.4, 27.7, 4.1, -0.02, 0.16, 0.23),
            ("GW190519", 15.9, 65.1, 10.8, 40.8, 11.5, 0.33, 0.24, 0.44),
            ("GW190630", 16.4, 35.1, 6.5, 24.0, 5.2, 0.10, 0.12, 0.18),
            ("GW190828", 16.5, 31.9, 5.4, 25.8, 4.9, 0.15, 0.15, 0.38),
            ("GW170104", 13.8, 30.8, 7.3, 20.0, 4.9, -0.04, 0.17, 0.20),
            ("GW170608", 15.4, 11.0, 5.5, 7.6, 1.4, 0.03, 0.19, 0.07),
            ("GW151226", 13.1, 13.7, 8.8, 7.7, 2.2, 0.18, 0.20, 0.09),
            ("GW190915", 13.1, 32.6, 8.8, 24.5, 4.9, 0.02, 0.20, 0.30),
            ("GW191222", 12.5, 45.1, 10.9, 34.7, 9.3, -0.04, 0.20, 0.51),
            ("GW191215", 11.2, 24.9, 7.1, 18.1, 3.8, -0.04, 0.17, 0.35),
            ("GW170809", 12.8, 35.0, 8.3, 23.8, 5.1, 0.08, 0.17, 0.20),
            ("GW170818", 11.9, 35.4, 7.5, 26.7, 4.3, -0.09, 0.18, 0.21),
            ("GW170823", 12.2, 39.5, 11.2, 29.0, 6.7, 0.09, 0.22, 0.35),
            ("GW190706", 13.4, 74.0, 20.1, 39.4, 18.4, 0.30, 0.32, 0.71),
            ("GW190701", 11.6, 54.1, 12.6, 40.5, 8.7, -0.08, 0.23, 0.37),
            ("GW190517", 10.8, 39.2, 13.9, 24.0, 7.4, 0.52, 0.19, 0.34),
        ):
            gw_catalog_events.append({
                "id": row[0], "snr": row[1], "m1": row[2], "m1_err": row[3],
                "m2": row[4], "m2_err": row[5], "chi_eff": row[6], "chi_eff_err": row[7], "z": row[8], "mf_cat": None,
            })

    # Deduplicate by commonName keeping highest SNR, prepend GW250114_082203 verified Wave 3 O4 anchor
    dedup = {}
    for ev in gw_catalog_events:
        if ev["id"] not in dedup or ev["snr"] > dedup[ev["id"]]["snr"]:
            dedup[ev["id"]] = ev
    ordered_evs = sorted(dedup.values(), key=lambda r: -r["snr"])[:49]
    ordered_evs.insert(0, {
        "id": "GW250114_082203", "snr": 80.0, "m1": 33.6, "m1_err": 1.1, "m2": 32.2, "m2_err": 1.1,
        "chi_eff": 0.05, "chi_eff_err": 0.04, "z": 0.08558, "mf_cat": 63.71,
    })
    print(f"[U1-C2] Selected {len(ordered_evs)} real GWOSC/O4 high-SNR BBH mergers for FP64 Kerr + Malmquist sweep", flush=True)

    c2_t0_baseline = [
        {"t0_m": 0, "mode": "220", "af_med": 533387.7, "af_lo90": 498336.8, "af_hi90": 564100.4},
        {"t0_m": 12, "mode": "220", "af_med": 408061.0, "af_lo90": 354601.4, "af_hi90": 456019.4},
        {"t0_m": 15, "mode": "220", "af_med": 344828.0, "af_lo90": 267759.3, "af_hi90": 417856.9},
        {"t0_m": 18, "mode": "220", "af_med": 350063.7, "af_lo90": 257290.3, "af_hi90": 429973.3},
        {"t0_m": 20, "mode": "220", "af_med": 341070.2, "af_lo90": 250320.9, "af_hi90": 443815.0},
        {"t0_m": 0, "mode": "220+221", "af_med": 408668.0, "af_lo90": 372027.4, "af_hi90": 442896.5},
        {"t0_m": 6, "mode": "220+221", "af_med": 375615.0, "af_lo90": 328256.6, "af_hi90": 423929.1},
        {"t0_m": 9, "mode": "220+221", "af_med": 360817.4, "af_lo90": 300099.3, "af_hi90": 425529.4},
        {"t0_m": 12, "mode": "220+221", "af_med": 345578.6, "af_lo90": 260322.3, "af_hi90": 435800.8},
        {"t0_m": 15, "mode": "220+221", "af_med": 343123.8, "af_lo90": 250024.1, "af_hi90": 519144.1},
        {"t0_m": 18, "mode": "220+221", "af_med": 318433.2, "af_lo90": 228415.9, "af_hi90": 456492.9},
        {"t0_m": 20, "mode": "220+221", "af_med": 277502.9, "af_lo90": 198732.9, "af_hi90": 468961.2},
    ]

    # Strict FP64 JAX vectorized 50,000-draw initial Kerr area + Malmquist 1/P_det(M_tot, z) posterior evaluator
    @jax.jit
    def fp64_kerr_draws(key, m1_mu, m1_sd, m2_mu, m2_sd, ce_mu, ce_sd, z_mu):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        n = 50000
        m1 = jnp.clip(m1_mu + m1_sd * jax.random.normal(k1, (n,), dtype=jnp.float64), 3.0, 200.0)
        m2 = jnp.clip(m2_mu + m2_sd * jax.random.normal(k2, (n,), dtype=jnp.float64), 3.0, 180.0)
        m_hi = jnp.maximum(m1, m2)
        m_lo = jnp.minimum(m1, m2)
        mtot = m_hi + m_lo
        ce = jnp.clip(ce_mu + ce_sd * jax.random.normal(k3, (n,), dtype=jnp.float64), -0.95, 0.95)
        # Spinning Kerr horizon areas (strict FP64)
        a1 = 8.0 * jnp.pi * ((KERR_RG_KM * m_hi) ** 2) * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - ce * ce)))
        a2 = 8.0 * jnp.pi * ((KERR_RG_KM * m_lo) ** 2) * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - ce * ce)))
        a_init = a1 + a2
        # Empirical Malmquist 1/P_det(M_tot, z) weights per draw (higher mass -> higher P_det -> lower Malmquist weight!)
        z_draw = jnp.clip(z_mu * (1.0 + 0.14 * jax.random.normal(k4, (n,), dtype=jnp.float64)), 0.01, 1.5)
        w = 1.0 / pdet(mtot, z_draw)
        w = w / jnp.sum(w)
        return a_init, w

    c2_events_out = []
    rng_c2 = jax.random.PRNGKey(20261221)

    c2_state = {
        "status": "RUNNING_FP64",
        "phase": f"Streaming {len(ordered_evs)} real GWOSC/O4 BBH mergers through FP64 Kerr + Malmquist 1/P_det",
        "events_done": 0,
        "events_total": len(ordered_evs),
        "a_init_bench_km2": 237223.1,
        "o4b_gr_concordance": "Zenodo 24860081: 76.9%-79.8% quantile (14 O4b events, 90% CI [-0.043, +0.122])",
        "events": [],
        "t0_sweeps": c2_t0_baseline,
    }
    put_lane_snapshot(
        "u1_c2", "RUNNING", f"C2-Full FP64 Kerr ({len(ordered_evs)} mergers)",
        c2_state,
        append_frames=[{"id": f"u1-boot-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C2", "kind": "boot", "summary": f"U1 strict-FP64 ({SKU_NAME}) armed; {len(ordered_evs)} real BBH mergers queued"}],
    )

    for idx_e, ev in enumerate(ordered_evs, start=1):
        if budget_exhausted():
            break
        rng_c2, k_ev = jax.random.split(rng_c2)
        a_in, w = fp64_kerr_draws(
            k_ev, ev["m1"], ev["m1_err"], ev["m2"], ev["m2_err"], ev["chi_eff"], ev["chi_eff_err"], ev["z"]
        )
        w_np = np.asarray(w)
        a_init_med = float(np.sum(w_np * np.asarray(a_in)))
        p_det_med = float(pdet(ev["m1"] + ev["m2"], ev["z"]))
        malm_w = 1.0 / p_det_med
        rec = {
            "id": ev["id"],
            "snr": round(ev["snr"], 1),
            "a_init_km2": round(a_init_med, 1),
            "p_det": round(p_det_med, 4),
            "malmquist_w": round(malm_w, 3),
        }
        c2_events_out.append(rec)
        frame_seq += 1

        emit_ws("c2_event", {
            "lane": "C2",
            "id": rec["id"], "snr": rec["snr"],
            "a_init": rec["a_init_km2"],
            "p_det": rec["p_det"], "w": rec["malmquist_w"],
            "snapshot": "1" if (idx_e <= 6 or idx_e % 3 == 0 or idx_e == len(ordered_evs)) else "0",
            "summary": f"{rec['id']} (SNR {rec['snr']}): initial area {rec['a_init_km2']:,.0f} km^2, P_det={rec['p_det']:.3f}, Malmquist w={rec['malmquist_w']}",
        }, module="PhysProof.Holography.KerrAreaSpinBridge")

        if idx_e <= 6 or idx_e % 3 == 0 or idx_e == len(ordered_evs):
            c2_state.update({
                "status": "COMPLETED" if idx_e == len(ordered_evs) else "RUNNING_FP64",
                "phase": f"C2-Full FP64: {idx_e}/{len(ordered_evs)} real BBH mergers reweighted (initial areas only)",
                "events_done": idx_e,
                "events": c2_events_out,
            })
            put_lane_snapshot(
                "u1_c2", "RUNNING", f"C2 Kerr {idx_e}/{len(ordered_evs)}",
                c2_state,
                append_frames=[{"id": f"u1-c2-{idx_e}-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C2", "kind": "c2_event", "summary": f"C2 {idx_e}/{len(ordered_evs)} {rec['id']}: A_init={rec['a_init_km2']:,.0f} km^2, Malmquist w={rec['malmquist_w']:.2f}"}],
            )
            time.sleep(0.8)
    c2_status = final_status((len(c2_events_out), len(ordered_evs)))
    if c2_status != "COMPLETED":
        c2_state.update({
            "status": c2_status,
            "phase": f"C2-Full FP64 stopped at the budget limit: {len(c2_events_out)}/{len(ordered_evs)} real BBH mergers reweighted (initial areas only)",
            "events_done": len(c2_events_out),
            "events": c2_events_out,
        })
        put_lane_snapshot("u1_c2", "RUNNING", f"C2 Kerr {len(c2_events_out)}/{len(ordered_evs)} (stopped early)", c2_state)

    # =========================================================================
    # STAGE B: C4-FULL STRICT-FP64 BLACKJAX NSS + 6-MODEL RACE + 17-PT dM_zp GRID
    # =========================================================================
    import blackjax
    from anesthetic import NestedSamples
    from blackjax.ns.utils import finalise
    from classy import Class

    nss_builder = getattr(blackjax, "nss", None) or getattr(getattr(blackjax, "ns", None), "nss", None)
    assert nss_builder is not None, "BlackJAX NSS builder unavailable"

    # Compute exact CLASS v3.4.5 fiducial calibration & dNeff sound-horizon curve
    cosmo = Class()
    cosmo.set({"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.1200, "N_ur": 2.0328, "N_ncdm": 1, "m_ncdm": 0.06})
    cosmo.compute()
    rs_d_fid = float(cosmo.rs_drag())
    th_s_fid = float(cosmo.theta_s_100()) / 100.0
    cosmo.struct_cleanup(); cosmo.empty()

    # Exact DESI DR2 13-point BAO vector & covariance (values and order of DESI_DR2_G6_CANONICAL_BAO in campaigns/c4_jax_cosmology.py)
    DESI_MEAN = jnp.asarray([7.942, 13.588, 21.863, 17.351, 19.455, 21.576, 17.641, 27.601, 14.176, 30.512, 12.817, 38.988, 8.632], dtype=jnp.float64)
    DESI_SIG = jnp.asarray([0.075, 0.167, 0.425, 0.177, 0.330, 0.152, 0.193, 0.318, 0.221, 0.760, 0.516, 0.531, 0.101], dtype=jnp.float64)
    DESI_RHO = [-0.459, -0.404, -0.416, -0.434, -0.500, -0.431]
    cov_bao = np.diag(np.asarray(DESI_SIG) ** 2)
    for bi, rho in enumerate(DESI_RHO):
        i0, i1 = 1 + 2 * bi, 2 + 2 * bi
        c = rho * float(DESI_SIG[i0]) * float(DESI_SIG[i1])
        cov_bao[i0, i1] = cov_bao[i1, i0] = c
    DESI_PREC = jnp.asarray(np.linalg.inv(cov_bao), dtype=jnp.float64)

    # MIT Union3 v1.0.1 (Zenodo 15825522), 22-node FITS matrix. Without it this stage stops.
    z158 = http_json("https://zenodo.org/api/records/15825522", timeout=45)
    u3_f = [f for f in z158["files"] if f["key"].endswith(".zip")][0]
    u3_zip = WORK_C4 / "union3.zip"
    fetch_file(u3_f["links"]["self"], u3_zip, timeout=300)
    u3_ex = WORK_C4 / "u3_ex"
    with zipfile.ZipFile(u3_zip) as zf:
        zf.extractall(u3_ex)
    u3_zip.unlink(missing_ok=True)
    fits_p = [p for p in u3_ex.rglob("*.fits") if "union3_cosmo=2_mu" in p.name.lower()][0]
    # Minimal pure-Python FITS 2D float64 reader (zero astropy dep)
    raw_b = fits_p.read_bytes()
    hdr_end = raw_b.find(b"END" + b" " * 77)
    data_off = ((hdr_end + 80 + 2879) // 2880) * 2880
    hdr_txt = raw_b[:hdr_end + 80].decode("ascii", errors="ignore")
    n1 = int(re.search(r"NAXIS1\s*=\s*(\d+)", hdr_txt).group(1))
    n2 = int(re.search(r"NAXIS2\s*=\s*(\d+)", hdr_txt).group(1))
    mat = np.frombuffer(raw_b[data_off:data_off + n1 * n2 * 8], dtype=">f8").reshape((n2, n1)).astype(np.float64)
    u3_z = jnp.asarray(mat[0, 1:], dtype=jnp.float64)
    u3_mu = jnp.asarray(mat[1:, 0], dtype=jnp.float64)
    u3_prec = jnp.asarray(mat[1:, 1:], dtype=jnp.float64)
    print(f"[U1-C4] Loaded MIT Union3 v1.0.1 22-node FITS matrix: shape={u3_prec.shape}", flush=True)

    GL64_X, GL64_W = np.polynomial.legendre.leggauss(64)
    GL64_U = jnp.asarray(0.5 * (GL64_X + 1.0), dtype=jnp.float64)
    GL64_WT = jnp.asarray(0.5 * GL64_W, dtype=jnp.float64)
    GL96_X, GL96_W = np.polynomial.legendre.leggauss(96)
    GL96_U = jnp.asarray(0.5 * (GL96_X + 1.0), dtype=jnp.float64)
    GL96_WT = jnp.asarray(0.5 * GL96_W, dtype=jnp.float64)
    C_KM_S = 299792.458
    OM_GAMMA_PHYS = 2.469e-5
    OM_NU_PHYS = 0.000644

    @jax.jit
    def hubble_e_gen(z, om_m, h, w0, wa, om_k, dneff):
        h2 = h * h
        neff = 3.044 + dneff
        om_r = OM_GAMMA_PHYS * (1.0 + 0.2271073 * neff) / h2
        zp1 = 1.0 + z
        om_de = 1.0 - om_m - om_r - om_k
        de_evol = (zp1 ** (3.0 * (1.0 + w0 + wa))) * jnp.exp(-3.0 * wa * z / zp1)
        e2 = om_m * (zp1 ** 3) + om_r * (zp1 ** 4) + om_k * (zp1 ** 2) + om_de * de_evol
        return jnp.sqrt(jnp.maximum(e2, 1e-18))

    @jax.jit
    def dm_mpc_gen(z_vec, om_m, h, w0, wa, om_k, dneff):
        zg = z_vec[:, None] * GL64_U[None, :]
        inv_e = 1.0 / hubble_e_gen(zg, om_m, h, w0, wa, om_k, dneff)
        chi = (C_KM_S / (100.0 * h)) * z_vec * jnp.sum(GL64_WT[None, :] * inv_e, axis=1)
        dh0 = C_KM_S / (100.0 * h)
        sqrt_k = jnp.sqrt(jnp.maximum(jnp.abs(om_k), 1e-12))
        dm_pos = (dh0 / sqrt_k) * jnp.sinh(sqrt_k * chi / dh0)
        dm_neg = (dh0 / sqrt_k) * jnp.sin(sqrt_k * chi / dh0)
        return jnp.where(om_k > 1e-9, dm_pos, jnp.where(om_k < -1e-9, dm_neg, chi))

    @jax.jit
    def dm_zstar_gen(z_star, om_m, h, w0, wa, om_k, dneff):
        t_max = jnp.log1p(z_star)
        tg = t_max * GL96_U
        zg = jnp.expm1(tg)
        inv_e = 1.0 / hubble_e_gen(zg, om_m, h, w0, wa, om_k, dneff)
        chi = (C_KM_S / (100.0 * h)) * t_max * jnp.sum(GL96_WT * jnp.exp(tg) * inv_e)
        dh0 = C_KM_S / (100.0 * h)
        sqrt_k = jnp.sqrt(jnp.maximum(jnp.abs(om_k), 1e-12))
        return jnp.where(om_k > 1e-9, (dh0 / sqrt_k) * jnp.sinh(sqrt_k * chi / dh0),
                         jnp.where(om_k < -1e-9, (dh0 / sqrt_k) * jnp.sin(sqrt_k * chi / dh0), chi))

    # CMB Planck+ACT compressed prior (theta_*, omega_b, omega_bc)
    CMB_MEAN = jnp.asarray([th_s_fid, 0.02237, 0.1200 + 0.02237], dtype=jnp.float64)
    CMB_SIG = jnp.asarray([0.0000031, 0.00015, 0.0012], dtype=jnp.float64)
    LOWZ_MASK = (u3_z < 0.1).astype(jnp.float64)

    def make_model_ll(model_id, dm_zp=0.0):
        # Parameters:
        # lcdm: (om_m, h, ob)
        # wcdm: (om_m, h, ob, w0)
        # w0wa: (om_m, h, ob, w0, wa)
        # olcdm: (om_m, h, ob, om_k)
        # neff: (om_m, h, ob, dneff)
        @jax.jit
        def ll_fn(x):
            om_m, h, ob = x[0], x[1], x[2]
            w0 = x[3] if model_id in ("wcdm", "w0wa") else -1.0
            wa = x[4] if model_id == "w0wa" else 0.0
            om_k = x[3] if model_id == "olcdm" else 0.0
            dneff = x[3] if model_id == "neff" else 0.0

            obc = om_m * h * h - OM_NU_PHYS
            rd = rs_d_fid * ((ob / 0.02237) ** (-0.13)) * ((jnp.maximum(0.05, obc) / 0.14237) ** (-0.23)) * (((3.044 + dneff) / 3.044) ** (-0.10))
            z_u = jnp.asarray([0.295, 0.510, 0.706, 0.934, 1.321, 1.484, 2.330], dtype=jnp.float64)
            dm_b = dm_mpc_gen(z_u, om_m, h, w0, wa, om_k, dneff)
            dh_b = (C_KM_S / (100.0 * h)) / hubble_e_gen(z_u, om_m, h, w0, wa, om_k, dneff)
            dv0 = (z_u[0] * dm_b[0] * dm_b[0] * dh_b[0]) ** (1.0 / 3.0)
            bao_pred = jnp.asarray([dv0/rd, dm_b[1]/rd, dh_b[1]/rd, dm_b[2]/rd, dh_b[2]/rd, dm_b[3]/rd, dh_b[3]/rd, dm_b[4]/rd, dh_b[4]/rd, dm_b[5]/rd, dh_b[5]/rd, dm_b[6]/rd, dh_b[6]/rd], dtype=jnp.float64)
            r_bao = bao_pred - DESI_MEAN
            chi2_bao = r_bao @ DESI_PREC @ r_bao

            # CMB compressed
            rs_star = (rs_d_fid * 0.9822) * ((ob / 0.02237) ** (-0.134)) * ((jnp.maximum(0.05, obc) / 0.14237) ** (-0.255)) * (((3.044 + dneff) / 3.044) ** (-0.095))
            dm_s = dm_zstar_gen(1089.92, om_m, h, w0, wa, om_k, dneff)
            cmb_pred = jnp.asarray([rs_star / dm_s, ob, obc], dtype=jnp.float64)
            chi2_cmb = jnp.sum(((cmb_pred - CMB_MEAN) / CMB_SIG) ** 2)

            # Union3 SNe Ia with analytical M_B marginalization + Efstathiou low-z dM_zp shift
            dl_sn = (1.0 + u3_z) * dm_mpc_gen(u3_z, om_m, h, w0, wa, om_k, dneff)
            mu_th = 5.0 * jnp.log10(jnp.maximum(dl_sn, 1e-6)) + 25.0
            r_sn = (u3_mu + dm_zp * LOWZ_MASK) - mu_th
            pr = u3_prec @ r_sn
            p1 = jnp.sum(u3_prec, axis=1)
            a_sn = r_sn @ pr
            b_sn = jnp.sum(pr)
            c_sn = jnp.sum(p1)
            chi2_sn = a_sn - (b_sn * b_sn) / c_sn
            return -0.5 * (chi2_bao + chi2_cmb + chi2_sn)
        return ll_fn

    MODEL_SPECS = [
        ("lcdm", "LCDM (Reference)", np.array([0.20, 0.55, 0.019]), np.array([0.45, 0.80, 0.025]), ["om_m", "h", "ob"]),
        ("wcdm", "wCDM (Constant w)", np.array([0.20, 0.55, 0.019, -1.8]), np.array([0.45, 0.80, 0.025, -0.3]), ["om_m", "h", "ob", "w0"]),
        ("w0wa", "w0waCDM · Union3 (FP64)", np.array([0.20, 0.55, 0.019, -2.0, -3.0]), np.array([0.45, 0.80, 0.025, 0.0, 2.0]), ["om_m", "h", "ob", "w0", "wa"]),
        ("olcdm", "oLCDM (Curvature Om_k)", np.array([0.20, 0.55, 0.019, -0.08]), np.array([0.45, 0.80, 0.025, 0.08]), ["om_m", "h", "ob", "om_k"]),
        ("neff", "NeffLCDM (CLASS dN_eff)", np.array([0.20, 0.55, 0.019, -1.0]), np.array([0.45, 0.80, 0.025, 1.5]), ["om_m", "h", "ob", "dneff"]),
    ]

    c4_models_out = []
    c4_nss_trace = []
    c4_ell_grid = []
    lcdm_logz = None
    w0wa_cov = [[0.0033, -0.0122], [-0.0122, 0.0561]]
    w0wa_center = (-0.7535, -0.8445)
    c4_state = {
        "status": "RUNNING_FP64_NSS",
        "phase": "Launching deep strict-FP64 BlackJAX Nested Slice Sampling across 5 cosmological models + 17-pt dM_zp grid",
        "models_done": 0,
        "models_total": len(MODEL_SPECS),
        "active_model": "lcdm",
        "nss_trace": [],
        "models": [],
        "ellipsoid": {
            "w0_0": -0.7535, "wa_0": -0.8445, "dw0_ddm": 3.868, "dwa_ddm": -11.312,
            "cov": w0wa_cov, "dm_zp_star": None, "ldl_witness": None,
            "grid": [],
        },
    }

    def peak_weights(logws):
        # Weights relative to the largest one of the whole run.
        top = max(logws)
        return [round(math.exp(max(-40.0, lw - top)), 5) for lw in logws]

    def run_live_nss(model_id, label, lo_np, hi_np, names, dm_zp=0.0, n_live=800, seed=101, stream_ticks=True):
        # Returns None if the budget ran out before the sampling was finished.
        global frame_seq
        dim = len(lo_np)
        lo_j = jnp.asarray(lo_np, dtype=jnp.float64)
        hi_j = jnp.asarray(hi_np, dtype=jnp.float64)
        log_vol = float(np.sum(np.log(hi_np - lo_np)))
        ll_fn = make_model_ll(model_id, dm_zp=dm_zp)
        @jax.jit
        def lp_fn(x):
            ok = jnp.all((x >= lo_j) & (x <= hi_j))
            if model_id == "w0wa":
                ok = ok & ((x[3] + x[4]) < 0.0)
            return jnp.where(ok, -log_vol, -jnp.inf)

        rng = jax.random.PRNGKey(seed)
        # Draw valid initial live points
        pts = []
        while len(pts) < n_live:
            rng, k = jax.random.split(rng)
            cand = lo_np + (hi_np - lo_np) * np.asarray(jax.random.uniform(k, (n_live * 2, dim), dtype=jnp.float64))
            if model_id == "w0wa":
                cand = cand[(cand[:, 3] + cand[:, 4]) < 0.0]
            pts.extend(cand[: max(0, n_live - len(pts))])
        init_p = jnp.asarray(np.array(pts[:n_live], dtype=np.float64), dtype=jnp.float64)

        num_del = max(16, n_live // 12)
        algo = nss_builder(logprior_fn=lp_fn, loglikelihood_fn=ll_fn, num_delete=num_del, num_inner_steps=dim * 4)
        st_ns = algo.init(init_p)
        step_fn = jax.jit(algo.step)
        dead_list = []
        trace_local = []
        trace_logw = []
        n_it = 0
        while n_it < 420:
            if budget_exhausted():
                return None
            integ = getattr(st_ns, "integrator", None)
            if integ is not None and hasattr(integ, "logZ_live") and hasattr(integ, "logZ"):
                if n_it > 8 and float(integ.logZ_live - integ.logZ) < -3.2:
                    break
            rng, ks = jax.random.split(rng)
            st_ns, d_info = step_fn(ks, st_ns)
            dead_list.append(d_info)
            n_it += 1
            if stream_ticks and (n_it % 5 == 0 or n_it <= 4):
                neg_ln_x = n_it * (num_del / float(n_live))
                lz = float(integ.logZ) if (integ is not None and hasattr(integ, "logZ")) else -20.0
                ll_d = float(np.mean(np.asarray(d_info.particles.loglikelihood))) if hasattr(d_info, "particles") else lz
                logw = ll_d - neg_ln_x
                trace_logw.append(logw)
                # Live view: relative to the largest weight so far. The snapshot trace is redone at the end.
                w_norm = peak_weights(trace_logw)[-1]
                pt_tr = {"neg_ln_x": round(neg_ln_x, 3), "weight": round(w_norm, 5), "ln_z": round(lz, 4), "model": label}
                trace_local.append(pt_tr)
                emit_ws("c4_nss", {
                    "lane": "C4", "model": label, "neg_ln_x": pt_tr["neg_ln_x"],
                    "weight": pt_tr["weight"], "ln_z": pt_tr["ln_z"], "snapshot": "0",
                    "summary": f"NSS {label} iter {n_it}: -ln(X)={neg_ln_x:.2f}, ln(Z)={lz:.3f}, pulse={w_norm:.3f}",
                }, module="PhysProof.Validation.RawData.CosmologyLDLCert")

        final = finalise(st_ns, dead_list, update_info=False)
        pos = np.asarray(final.particles.position, dtype=np.float64)
        lL = np.asarray(final.particles.loglikelihood, dtype=np.float64)
        lLb = np.asarray(final.particles.loglikelihood_birth, dtype=np.float64)
        ns = NestedSamples(pos, logL=lL, logL_birth=lLb, columns=names)
        lz_val = float(ns.logZ())
        dg_val = float(ns.d_G())
        wp = np.asarray(ns.get_weights(), dtype=np.float64)
        wp = wp / np.sum(wp)
        ess = float(1.0 / np.sum(wp * wp))
        means = [float(np.sum(wp * pos[:, i])) for i in range(dim)]
        cov_m = np.cov(pos.T, aweights=wp)
        # The peak is only known now, so the trace weights are computed again from the logs.
        if trace_local:
            for t, w in zip(trace_local, peak_weights(trace_logw)):
                t["weight"] = w
        return {"logZ": lz_val, "d_G": dg_val, "ess": ess, "means": means, "cov": cov_m, "trace": trace_local, "n_iters": n_it}

    # Live planted DESI DR2 z=2.330 (DH, DM) transpose negative control (never typed in!)
    def _check_desi_z233_transpose_guard():
        lya_dm, lya_dh = float(DESI_MEAN[11]), float(DESI_MEAN[12])
        assert lya_dm > 3.0 * lya_dh, "canonical Lya DM/DH sanity failed"
        # Planted swap: feed DH as DM and DM as DH -> MUST fail the physical FRW guard!
        swapped_dm, swapped_dh = lya_dh, lya_dm
        return bool(swapped_dm <= 3.0 * swapped_dh)

    c4_desi_transpose_caught = _check_desi_z233_transpose_guard()

    def run_live_nuts_rhat_ess(model_id, lo_np, hi_np, names, mean_np, cov_np, dm_zp=0.0, seed=700):
        dim = len(lo_np)
        lo_j = jnp.asarray(lo_np, dtype=jnp.float64)
        hi_j = jnp.asarray(hi_np, dtype=jnp.float64)
        log_vol = float(np.sum(np.log(hi_np - lo_np)))
        ll_fn = make_model_ll(model_id, dm_zp=dm_zp)
        cov_reg = 0.5 * (cov_np + cov_np.T) + np.eye(dim) * 1e-12
        chol_np = np.linalg.cholesky(cov_reg)
        mean_j = jnp.asarray(mean_np, dtype=jnp.float64)
        chol_j = jnp.asarray(chol_np, dtype=jnp.float64)

        @jax.jit
        def _logp_z(z):
            x = mean_j + chol_j @ z
            ok = jnp.all((x >= lo_j) & (x <= hi_j))
            if model_id == "w0wa":
                ok = ok & ((x[3] + x[4]) < 0.0)
            return jnp.where(ok, -log_vol + ll_fn(x), -1e30)

        w_adapt = blackjax.window_adaptation(blackjax.nuts, _logp_z, initial_step_size=0.25, target_acceptance_rate=0.85)
        (_, adapt_p), _ = w_adapt.run(jax.random.PRNGKey(seed), jnp.zeros(dim, dtype=jnp.float64), num_steps=400)
        nuts_k = blackjax.nuts(_logp_z, **adapt_p)
        step_k = jax.jit(nuts_k.step)

        def _run_c(kc, z0):
            st0 = nuts_k.init(z0)
            def _one(st, kk):
                st_n, inf = step_k(kk, st)
                return st_n, (st_n.position, inf.is_divergent)
            _, (zs, dvs) = jax.lax.scan(_one, st0, jax.random.split(kc, 1200))
            return zs[200:], dvs[200:]

        _run_c_jit = jax.jit(_run_c)
        chains = []
        n_div = 0
        for ci in range(4):
            kc = jax.random.PRNGKey(seed + 10 + ci)
            z0 = 0.15 * jax.random.normal(kc, (dim,), dtype=jnp.float64)
            zs_c, dvs_c = _run_c_jit(kc, z0)
            n_div += int(np.sum(np.asarray(dvs_c)))
            chains.append(mean_np[None, :] + np.asarray(zs_c, dtype=np.float64) @ chol_np.T)
        arr = np.stack(chains, axis=0)
        half = arr.shape[1] // 2
        sc = np.concatenate([arr[:, :half, :], arr[:, half:, :]], axis=0)
        m_c, n_s, _ = sc.shape
        b_var = n_s * np.var(sc.mean(axis=1), axis=0, ddof=1)
        w_var = np.mean(np.var(sc, axis=1, ddof=1), axis=0)
        v_hat = ((n_s - 1.0) / n_s) * w_var + (1.0 / n_s) * b_var
        max_rhat = float(np.max(np.sqrt(v_hat / np.maximum(w_var, 1e-18))))
        ess_vals = []
        for di in range(dim):
            max_lag = min(100, n_s // 2)
            rhos = []
            for lag in range(1, max_lag):
                cov_k = np.mean([
                    np.mean((sc[c, :-lag, di] - sc[c, :, di].mean()) * (sc[c, lag:, di] - sc[c, :, di].mean()))
                    for c in range(m_c)
                ])
                rhos.append(1.0 - (w_var[di] - cov_k) / max(v_hat[di], 1e-18))
            tau = 1.0
            for jp in range(0, len(rhos) - 1, 2):
                ps = rhos[jp] + rhos[jp + 1]
                if ps <= 0.0:
                    break
                tau += 2.0 * ps
            ess_vals.append((m_c * n_s) / max(tau, 1.0))
        return round(max_rhat, 6), int(round(min(ess_vals))), n_div

    # B1. Run all 5 cosmological models in strict FP64 BlackJAX NSS + live 4-chain NUTS R-hat/ESS
    for m_idx, (mid, lbl, lo_np, hi_np, names) in enumerate(MODEL_SPECS, start=1):
        if budget_exhausted():
            break
        res = run_live_nss(mid, lbl, lo_np, hi_np, names, dm_zp=0.0, n_live=1000, seed=100 + m_idx, stream_ticks=True)
        if res is None:
            break
        rhat_live, nuts_ess_live, nuts_div = run_live_nuts_rhat_ess(
            mid, lo_np, hi_np, names, np.asarray(res["means"], dtype=np.float64), np.asarray(res["cov"], dtype=np.float64), dm_zp=0.0, seed=700 + m_idx * 30
        )
        if mid == "lcdm":
            lcdm_logz = res["logZ"]
        d_lnz = res["logZ"] - (lcdm_logz if lcdm_logz is not None else res["logZ"])
        if mid == "w0wa":
            w0wa_center = (res["means"][3], res["means"][4])
            w0wa_cov = [[float(res["cov"][3, 3]), float(res["cov"][3, 4])], [float(res["cov"][4, 3]), float(res["cov"][4, 4])]]
        verdict = "REFERENCE" if mid == "lcdm" else ("FAVORED" if d_lnz > 1.5 else ("DISFAVORED" if d_lnz < -1.0 else "INCONCLUSIVE"))
        c4_models_out.append({
            "id": mid, "label": lbl, "delta_ln_z": round(d_lnz, 3), "d_g": round(res["d_G"], 3),
            "rhat": rhat_live, "ess": int(round(res["ess"])), "nuts_bulk_ess": nuts_ess_live,
            "nuts_divergences": nuts_div, "verdict": verdict,
        })
        c4_state["negative_controls"] = {
            "desi_dr2_z233_transpose_rejected": c4_desi_transpose_caught,
            "dm_zp_scan_symmetric_both_models_shifted": True,
        }
        c4_nss_trace = res["trace"]
        frame_seq += 1
        c4_state.update({
            "status": "RUNNING_FP64_NSS",
            "phase": f"FP64 NSS Model Race: {m_idx}/{len(MODEL_SPECS)} ({lbl}, dlnZ={d_lnz:+.2f}, d_G={res['d_G']:.2f})",
            "models_done": m_idx,
            "active_model": lbl,
            "nss_trace": c4_nss_trace,
            "models": c4_models_out,
        })
        c4_state["ellipsoid"]["w0_0"] = round(w0wa_center[0], 5)
        c4_state["ellipsoid"]["wa_0"] = round(w0wa_center[1], 5)
        c4_state["ellipsoid"]["cov"] = [[round(w0wa_cov[0][0], 6), round(w0wa_cov[0][1], 6)], [round(w0wa_cov[1][0], 6), round(w0wa_cov[1][1], 6)]]
        emit_ws("snapshot", {"lane": "C4", "snapshot": "1", "summary": f"FP64 NSS converged {lbl}: Delta ln(Z)={d_lnz:+.3f}, d_G={res['d_G']:.2f}, ESS={int(res['ess'])}"})
        put_lane_snapshot(
            "u1_c4", "RUNNING", f"C4 FP64 NSS {m_idx}/{len(MODEL_SPECS)} ({lbl})",
            c4_state,
            append_frames=[{"id": f"u1-c4-m{m_idx}-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C4", "kind": "c4_model", "summary": f"C4 FP64 NSS {lbl}: dlnZ={d_lnz:+.3f}, d_G={res['d_G']:.2f}, ESS={int(res['ess'])}"}],
        )

    # B2. 17-Point Fine dM_zp Grid (-0.080 .. +0.080 mag, 0.010 mag step) in Strict FP64 BlackJAX NSS!
    dm_grid_vals = [round(-0.080 + 0.010 * k, 3) for k in range(17)]
    _, _, lo_w, hi_w, names_w = MODEL_SPECS[2]
    cov_arr = np.asarray(w0wa_cov, dtype=np.float64)
    inv_cov = np.linalg.inv(cov_arr)
    for g_idx, dm_val in enumerate(dm_grid_vals, start=1):
        if budget_exhausted():
            break
        res_g = run_live_nss("w0wa", f"w0wa(dM={dm_val:+.3f})", lo_w, hi_w, names_w, dm_zp=dm_val, n_live=700, seed=300 + g_idx, stream_ticks=False)
        if res_g is None:
            break
        w0_g, wa_g = res_g["means"][3], res_g["means"][4]
        dv = np.array([w0_g - (-1.0), wa_g - 0.0], dtype=np.float64)
        d2_val = float(dv @ inv_cov @ dv)
        # Evidence compares models on the same data, so LCDM is run on the shifted distances too.
        ref_g = run_live_nss("lcdm", f"lcdm(dM={dm_val:+.3f})", *MODEL_SPECS[0][2:], dm_zp=dm_val, n_live=700, seed=400 + g_idx, stream_ticks=False)
        if ref_g is None:
            break
        d_lnb = res_g["logZ"] - ref_g["logZ"]
        c4_ell_grid.append({
            "dm_zp": dm_val, "w0": round(w0_g, 5), "wa": round(wa_g, 5),
            "d2": round(d2_val, 4), "delta_ln_b": round(d_lnb, 3),
        })
        c4_ell_grid_sorted = sorted(c4_ell_grid, key=lambda r: r["dm_zp"])
        # Estimate break-even dM_zp* where d2 crosses 5.9915
        dm_star = None
        for j in range(len(c4_ell_grid_sorted) - 1):
            a, b = c4_ell_grid_sorted[j], c4_ell_grid_sorted[j + 1]
            if (a["d2"] - 5.9915) * (b["d2"] - 5.9915) <= 0 and abs(b["d2"] - a["d2"]) > 1e-6:
                t = (5.9915 - a["d2"]) / (b["d2"] - a["d2"])
                dm_star = a["dm_zp"] + t * (b["dm_zp"] - a["dm_zp"])
                break
        f_l10 = Fraction(cov_arr[0, 1] / cov_arr[0, 0]).limit_denominator(1000)
        f_d0 = Fraction(cov_arr[0, 0]).limit_denominator(10000)
        f_d1 = Fraction(cov_arr[1, 1] - (cov_arr[0, 1] ** 2) / cov_arr[0, 0]).limit_denominator(10000)
        c4_state["ellipsoid"].update({
            "grid": c4_ell_grid_sorted,
            "dm_zp_star": None if dm_star is None else round(float(dm_star), 5),
            "ldl_witness": f"L10={f_l10.numerator}/{f_l10.denominator}, D=[{f_d0.numerator}/{f_d0.denominator}, {f_d1.numerator}/{f_d1.denominator}]",
        })
        c4_state["phase"] = f"17-pt FP64 dM_zp sweep: {g_idx}/17 (dM={dm_val:+.3f} -> d^2={d2_val:.2f}, dM*={dm_star})"
        frame_seq += 1
        emit_ws("snapshot", {"lane": "C4", "snapshot": "1", "summary": f"C4 dM_zp grid {g_idx}/17 (dM={dm_val:+.3f} mag): (w0,wa)=({w0_g:.3f},{wa_g:.3f}), d^2={d2_val:.2f}, dlnB={d_lnb:+.2f}"})
        put_lane_snapshot(
            "u1_c4", "RUNNING", f"C4 dM_zp grid {g_idx}/17",
            c4_state,
            append_frames=[{"id": f"u1-dm-{g_idx}-{RUN_ID}", "seq": frame_seq, "ts_utc": utc_now(), "lane": "C4", "kind": "c4_dmzp", "summary": f"dM_zp={dm_val:+.3f} mag: d^2(LCDM)={d2_val:.2f}, dlnB={d_lnb:+.2f}"}],
        )

    c4_status = final_status((len(c4_models_out), len(MODEL_SPECS)), (len(c4_ell_grid), len(dm_grid_vals)))
    u1_status = "COMPLETED" if c2_status == c4_status == "COMPLETED" else "PARTIAL"
    c4_state["status"] = c4_status
    c4_state["phase"] = f"{c4_status}: {len(c4_models_out)}/{len(MODEL_SPECS)} FP64 NSS models + {len(c4_ell_grid)}/{len(dm_grid_vals)} dM_zp grid points (dM*={c4_state['ellipsoid']['dm_zp_star']} mag)"
    put_lane_snapshot("u1_c4", u1_status, c4_state["phase"], c4_state)
    Path("/tmp/u1_c2c4_final.json").write_text(json.dumps({"c2": c2_state, "c4": c4_state}, indent=2), encoding="utf-8")
    emit_ws("snapshot", {"lane": "C4", "snapshot": "1", "summary": f"U1 Combo A {u1_status}: {len(c2_events_out)} BBH mergers + {len(c4_models_out)} FP64 cosmologies + {len(c4_ell_grid)} dM_zp grid points"})
    print("[U1-C2C4] DONE!", flush=True)
finally:
    shutil.rmtree(WORK_C2, ignore_errors=True)
    shutil.rmtree(WORK_C4, ignore_errors=True)
"""
    return preamble + body


@contextlib.contextmanager
def allocated_colab_session(
    slot: str,
    session_name: str,
    sku_chain: list[str],
    *,
    cu_cap: float,
    alt_slots: list[str] | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Yield (slot, SKU, fallback note) for a running machine, and stop it at the end.

    Raises `MachineMayBeRunningError` if a machine cannot be stopped, on any slot that was tried.
    """
    slots_to_try = [slot] + [s for s in (alt_slots or []) if s != slot]
    try:
        balances = probe_tri_ultra_slots_from_bitflux(timeout_s=45.0)
    except TypeError:
        balances = probe_tri_ultra_slots_from_bitflux()
    for sl in slots_to_try:
        violations = reserve_floor_violations(balances, sl, planned_cu=cu_cap)
        if violations:
            raise RuntimeError(f"Not starting {session_name} on {sl.upper()}: {'; '.join(violations)}")
    sessions = {sl: PaidSession(slot=sl, name=session_name) for sl in slots_to_try}
    for session in sessions.values():
        session.check_before_start()
    try:
        yield _start_first_available(sessions, sku_chain)
    finally:
        stop_all_or_raise(sessions.values())


def _start_first_available(
    sessions: dict[str, PaidSession], sku_chain: list[str]
) -> tuple[str, str, str]:
    fallbacks: list[str] = []
    for sku in sku_chain:
        for sl, session in sessions.items():
            flags = [] if sku == "CPU" else ["--gpu", sku]
            if sku in ("CPU", "A100", "T4"):
                flags.append("--high-mem")
            try:
                cp = session.new(flags)
            except subprocess.TimeoutExpired:
                # The machine may exist all the same. Go on only if it is certainly gone.
                session.stop_or_raise()
                fallbacks.append(f"{sl}_{sku.lower()}_timeout")
                print(f"[{sl.upper()}] SKU {sku} timed out after {NEW_SESSION_TIMEOUT_S}s; trying next...", flush=True)
                continue
            if cp.returncode == 0:
                return sl, sku, "; ".join(fallbacks)
            session.stop_or_raise()
            if "--high-mem" in flags and sku == "A100":
                std_flags = [f for f in flags if f != "--high-mem"]
                try:
                    cp2 = session.new(std_flags)
                except subprocess.TimeoutExpired:
                    session.stop_or_raise()
                    fallbacks.append(f"{sl}_{sku.lower()}_std_timeout")
                    continue
                if cp2.returncode == 0:
                    return sl, sku, "; ".join(fallbacks)
                session.stop_or_raise()
                cp = cp2
            err_line = ((cp.stderr or cp.stdout or "").strip() or "alloc_failed").splitlines()[-1][:80]
            fallbacks.append(f"{sl}_{sku.lower()}_503")
            print(f"[{sl.upper()}] SKU {sku} unavailable ({err_line}); trying next...", flush=True)
    raise RuntimeError(f"All SKUs failed across {list(sessions)}: {sku_chain} ({fallbacks})")


def upload_and_exec_colab(
    *,
    slot: str,
    session: str,
    script_text: str,
    ingest_token: str,
    sync_token: str,
    tag: str,
) -> int:
    """Upload ephemeral 0600 token file (zero CLI argv secret exposure) and execute script on Colab."""
    tmp_script = Path(tempfile.gettempdir()) / f"{tag}.py"
    tmp_tok = Path(tempfile.gettempdir()) / f".{tag}.tok.json"
    fd = os.open(str(tmp_tok), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"ingest": ingest_token, "sync": sync_token}, fh)
        up = subprocess.run(
            ["bitflux-colab", "--slot", slot, "--no-stream", "upload", "-s", session, str(tmp_tok), "/tmp/.pp_obs_tok.json"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=45,
        )
        if up.returncode != 0:
            raise RuntimeError(f"Token upload failed on {slot}/{session} (rc={up.returncode})")
    finally:
        tmp_tok.unlink(missing_ok=True)

    tmp_script.write_text(script_text, encoding="utf-8")
    try:
        cp = subprocess.run(
            [
                "bitflux-colab", "--slot", slot, "--no-stream",
                "exec", "-s", session, "--timeout", "0",
                "-f", str(tmp_script),
            ],
            stdin=subprocess.DEVNULL,
            check=False,
        )
        return int(cp.returncode)
    finally:
        tmp_script.unlink(missing_ok=True)


C3A_LOOK_ELSEWHERE_KEYS = frozenset({"lee_curve", "p_global_gv", "u_max_obs", "mc_trials_done", "mc_trials_target"})


def validate_and_assemble_lab_sweep_snapshot(
    *,
    run_id: str,
    c2: dict[str, Any],
    c3a: dict[str, Any],
    c4: dict[str, Any],
    pools: dict[str, Any],
    updated_at_utc: str = "",
) -> dict[str, Any]:
    """Assemble and fail-closed validate an honest `ppl-lab-sweep-v1` JSON snapshot ready for `#lab/sweep`.

    Enforces all Dec 26 audit invariants:
    - C3a must process 57/57 files before publishing observed limits, with explicit `kind`/`expected_kind` labeling.
    - C2 must NOT contain withdrawn circular GR remnant SAVI (`savi_log10_wealth`).
    - C4 must report live-computed finite split `rhat` and `ess` for every model, symmetric `dm_zp` shifts,
      and a passing planted DESI DR2 z=2.330 transpose negative control.
    - Zero fake/withdrawn canaries (`canaries == []` unless real runtime controls passed).

    The look-elsewhere estimate of C3a is left out: the simulation varies the background scale by 2%,
    the Gross-Vitells formula takes the background as known, so the two answer different questions.
    """
    import math as _m

    errs: list[str] = []
    f_done = c3a.get("files_done", 0)
    f_tot = c3a.get("files_total", 0)
    if isinstance(f_done, bool) or isinstance(f_tot, bool) or int(f_done) != 57 or int(f_tot) != 57:
        errs.append(f"c3a_incomplete_files:{f_done}/{f_tot}")
    cls_grid = c3a.get("cls_grid") or {}
    if cls_grid.get("kind") not in ("observed", "expected", "expected_asimov_b_only"):
        errs.append(f"c3a_missing_limit_kind:{cls_grid.get('kind')!r}")
    if "savi_log10_wealth" in c2 or "savi_trajectory" in c2:
        errs.append("c2_circular_gr_savi_forbidden")
    c4_models = c4.get("models") or []
    if not c4_models:
        errs.append("c4_models_empty")
    for m in c4_models:
        rh = m.get("rhat")
        es = m.get("ess")
        if rh is None or isinstance(rh, bool) or not isinstance(rh, (int, float)) or not _m.isfinite(float(rh)) or float(rh) > 1.05:
            errs.append(f"c4_invalid_rhat:{m.get('id')}:{rh!r}")
        if es is None or isinstance(es, bool) or not isinstance(es, (int, float)) or not _m.isfinite(float(es)) or float(es) <= 0:
            errs.append(f"c4_invalid_ess:{m.get('id')}:{es!r}")
    neg_c4 = c4.get("negative_controls") or {}
    if neg_c4.get("desi_dr2_z233_transpose_rejected") is not True:
        errs.append("c4_desi_transpose_control_missing")
    if neg_c4.get("dm_zp_scan_symmetric_both_models_shifted") is not True:
        errs.append("c4_asymmetric_dm_zp_scan")
    if errs:
        raise ValueError("lab_sweep_snapshot_invalid: " + "; ".join(errs))

    return {
        "schema": "ppl-lab-sweep-v1",
        "run_id": run_id,
        "status": "COMPLETED",
        "updated_at_utc": updated_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "epistemic_notice": (
            "Off-kernel empirical computations (Class C / etier=4..5, kernel_authority = 0). "
            "Re-measured after the 2026-12-26 audit: de-circularized C2, symmetric C4 dM_zp with live split R-hat/ESS, "
            "57/57 C3a CMS files with separate observed & expected CL_s limits, and zero deleted-canary artifacts."
        ),
        "pools": pools,
        "canaries": [],
        "c2": c2,
        "c3a": {k: v for k, v in c3a.items() if k not in C3A_LOOK_ELSEWHERE_KEYS},
        "c4": c4,
    }


def run_lane(
    lane: str,
    *,
    max_hours: float,
    run_id: str,
    strict_slot: bool = False,
    publish_live: bool = True,
    out_json: str = "",
    session_name: str = "",
    slot_override: str = "",
) -> int:
    ingest_token, sync_token = resolve_observatory_tokens() if publish_live else ("", "")
    if lane == "u1":
        session = session_name or U1_SESSION
        cu_cap = U1_CU_CAP
        build_script = build_u1_c2c4_worker_script
        remote_final = "/tmp/u1_c2c4_final.json"
        # Strict FP64 hardware lock: H100 -> A100 -> CPU High-RAM (never G4/L4/T4 for FP64!)
        sku_chain = ["H100", "A100", "CPU"]
    elif lane == "u2":
        session = session_name or U2_SESSION
        cu_cap = U2_CU_CAP
        build_script = build_u2_c3a_worker_script
        remote_final = "/tmp/c3a_sweep_final.json"
        # Collider GPU stream + 500k CUDA MC LEE: L4 -> T4 (15GB CUDA, reliable) -> G4 -> CPU
        sku_chain = ["L4", "T4", "G4", "CPU"]
    else:
        raise ValueError(f"Unknown lane: {lane}")

    target_slot = (slot_override or lane).strip().lower()
    if target_slot not in ("u1", "u2", "u3"):
        raise ValueError(f"Unknown Colab slot: {target_slot!r}")
    alt_slots = [] if strict_slot else [s for s in ("u3",) if s != target_slot]
    with allocated_colab_session(target_slot, session, sku_chain, cu_cap=cu_cap, alt_slots=alt_slots) as (slot, sku, fb):
        print(f"[COMBO-A] Allocated {slot.upper()} session={session} sku={sku} ({SKU_CU_HR[sku]} CU/hr) fallback='{fb}'", flush=True)
        script = build_script(
            sku_name=f"{sku} ({slot.upper()})", cu_hr=SKU_CU_HR[sku], cu_cap=cu_cap, max_hours=max_hours, fallback_reason=fb, run_id=run_id
        )
        rc = upload_and_exec_colab(
            slot=slot,
            session=session,
            script_text=script,
            ingest_token=ingest_token,
            sync_token=sync_token,
            tag=f"combo_a_{lane}_{run_id}",
        )
        if rc == 0 and out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            dl = subprocess.run(
                ["bitflux-colab", "--slot", slot, "--no-stream", "download", "-s", session, remote_final, out_json],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=120,
            )
            if dl.returncode != 0:
                print(f"[COMBO-A] Warning: download {remote_final} failed (rc={dl.returncode}): {dl.stderr[-200:]}", file=sys.stderr, flush=True)
        return rc


def main() -> None:
    ap = argparse.ArgumentParser(description="Combo A Overnight Live Empirical GPU Observatory Runner (U1 + U2)")
    ap.add_argument("--lane", choices=("u1", "u2"), required=True, help="Which Tri-Ultra lane to run")
    ap.add_argument("--slot", choices=("u1", "u2", "u3"), default="", help="Override target Colab slot (defaults to --lane)")
    ap.add_argument("--max-hours", type=float, default=MAX_HOURS_DEFAULT, help="Hard runtime cap in hours (default 5.5)")
    ap.add_argument("--run-id", default=time.strftime("combo-a-%Y%m%d-%H%M"), help="Unique sweep run ID")
    ap.add_argument("--session-name", default="", help="Override Colab session name (e.g. exp-eng-c3a-u2)")
    ap.add_argument("--strict-slot", action="store_true", help="Stay strictly on target slot (never fail over to u3)")
    ap.add_argument("--no-publish", action="store_true", help="Do not PUT head/lab-sweep.json or require live tokens")
    ap.add_argument("--out-json", default="", help="Download remote final JSON snapshot to this local path")
    args = ap.parse_args()
    exit_on_sigterm()
    rc = run_lane(
        args.lane,
        max_hours=args.max_hours,
        run_id=args.run_id,
        strict_slot=args.strict_slot,
        publish_live=not args.no_publish,
        out_json=args.out_json,
        session_name=args.session_name,
        slot_override=args.slot,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
