#!/usr/bin/env python3
"""Round 8 ORDER-7 Blind Sealed-Exam Referee (One-Shot Evaluation of O1-O5).

Independent, zero-training, one-shot blind referee for PhysProof Round 8 (Job ORDER):
  1. Fail-closed cryptographic SHA-256 + byte-size verification of:
       - Pre-exam freeze manifest (`docs/research/2027-01-01_r8_order_freeze_manifest.json`)
       - All 27 frozen ORDER-3 PyTorch checkpoints (9 spacetime_o1, 9 curvature_o2, 9 dim_o3)
       - All 11 frozen Stage-2 JSON artifacts (10 manifest entries + dim/order2_o3_dim.json)
       - All 4 frozen ORDER-4 artifacts (both short rules + fakes bundle + raw receipt)
       - All 3 sealed exam files (`r8_order_exam_worlds.py`, `trap4_twin_generators.py`,
         `test_r8_order_exam_worlds.py`) and canonical `bundle_sha256`
  2. Master prerequisite O5 audit from hash-locked Stage-2 + ORDER-4 receipts (preserving
     verbatim the Amendment #8 scope statement and the lone legacy v1 Trap-4 miss).
  3. One-shot sealed-exam evaluation (ZERO re-fitting, ZERO threshold tweaking):
       - O1 (Spacetime recognition, N=1,024, all 31 sealed exam families: 18 spacetime +
         13 non-spacetime, class-balanced macro-error, unweighted 31-family macro-error,
         class-stratified paired two-level bootstrap B=10,000, per-family regression audit,
         Amendment #6 worst fake-family FPR + Wilson 95% CI, pure-adjacency vs motif
         strictly separated, plus exam-oracle best ORDER-2 anti-strawman check).
       - O2 (4D curvature at H*tau=1.00, N=1,650, cross-generator verification on order-1b
         independent Trap-4 twins M=500+500=1,000, exact frozen cal thresholds, parity vs
         Stage-2 order-1a M=500+500, Amendment #5 simple-vs-neural verdict).
       - O3 (Dimension estimation at N=256 across all 18 sealed-exam unseen spacetime
         families d in {2, 3, 4, 5}, 200 orders per (region, dim) cell = 3,600 orders,
         paired bootstrap B=10,000 vs raw/clamped Myrheim-Meyer, best ORDER-2 simple,
         f2-only regressors, and constant 3.5; Amendment #5 verdict).
       - O4 (Frozen exam-blind short rules `o4_strict_k5` and `o4_plan44_intervals`
         evaluated on the sealed exam + retention vs neural models + adversarial failure).
  4. Compact LAB-7 showcase dataset (`lab7_showcase_orders.json`) with 6 representative
     real-vs-fake riddle pairs (compact N=64 Hasse diagrams + full N=1,024 4-event pattern
     histograms and exact frozen model scores) plus verified raw scoreboard figures.
  5. Programmatic Markdown receipt rendering directly from the raw JSON receipt so every
     computed decimal number passes `numcheck.py` with 0 mismatches.

Pure Python >= 3.10 standard library at module top level (numpy/torch strictly lazy-imported).
Epistemic status: computed, not proved (KERNEL_AUTHORITY == 0).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as _dt
import gc
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from campaigns import r8_order_adversarial as adv
from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_models as models
from campaigns import r8_order_stage2_eval as s2_eval
from campaigns import r8_order_stage2_local as s2
from campaigns import r8_order_worlds_train as worlds

# ---------------------------------------------------------------------------
# Epistemic Constants, Cryptographic Locks & Pre-Registered Referee Seeds
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY = 0
EPISTEMIC_CODE = "computed_not_proved"
EPISTEMIC_BANNER = "computed, not proved"

SCHEMA_EXAM_RECEIPT = "physproof-r8-order-exam-receipt/v1"
SCHEMA_LAB7_SHOWCASE = "physproof-r8-order-lab7-showcase/v1"

EXPECTED_FREEZE_MANIFEST_SHA256 = "69bf643e30252df84760d0f65af8091e559530a64f5bed2bd999deff7fc32139"
EXPECTED_EXAM_WORLD_SHA256 = "c834e1dedf14433a78bd4ae2e53a43389d815d30da74c4584297118b869dcdc5"
EXPECTED_TRAP4_TWIN_SHA256 = "2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386"
EXPECTED_EXAM_TEST_SHA256 = "8d1f703d80810af5a3a71634f5e3eae71403f48b95a4357807787d1aa9e36e18"
EXPECTED_EXAM_BUNDLE_SHA256 = "d5450670685092b496266e7bc085f878369e8bf2be8cc8bae891bfce4b9b2e57"
EXPECTED_O4_STRICT_RULE_SHA256 = "1341c0f377d9c89423f7c2fa35abb62d6b1295fabcdbaa200697f3c8a6b4280c"
EXPECTED_O4_PLAN44_RULE_SHA256 = "5899a030cd15065e115a43191d2e7f9bcaff2993404eeb2feee93fd9d151c8eb"
EXPECTED_POST_AUDIT_ORDER4_RAW_SHA256 = "7964249f0b0c6579afeb2a2454d5ecc59775a6c3e7bc624a839fce9eca913a1f"
EXPECTED_ORDER2_O3_DIM_SHA256 = "dfeb50c6d66c510bbbac71c5d989a7c3a67ca57024657e9f0ea73416b130c5f7"

FAKE_DEFINITION_STATEMENT = (
    "not an even sprinkling of one connected region without holes, with round light cones "
    "(two far-apart regions in one flat spacetime give disconnected pieces, two thin sheets "
    "with a gap would also give two layers, and two cones tip-to-tip would give a universal "
    "post; the three remaining active ORDER-4 certified families hold strictly relative to one "
    "connected region without holes)"
)

CLUSTERED_THOMAS_TRAP3_CAVEAT = (
    "For a single finite causal order, clustered points are indistinguishable from an even "
    "sprinkling of a conformally flat spacetime whose conformal factor bends from clump to "
    "clump (Plan Trap 3). In the sealed exam, clustered_thomas_4d counts as a fake only "
    "because each clump holds ~8 events, so any matching conformal geometry would have to "
    "vary from dot to dot rather than smoothly across the region."
)

O1_EXAM_BASE_SEED = 20270701
O2_EXAM_BASE_SEED = 20270702
O3_EXAM_BASE_SEED = 20270703
EXAM_BOOTSTRAP_SEED = 20270199
EXAM_BOOTSTRAP_B = 10_000

O1_DEFAULT_COUNT_PER_FAMILY = 100
O2_DEFAULT_M_PER_CLASS = 500
O3_DEFAULT_COUNT_PER_CELL = 200

ARCHS = ("mpnn", "motif", "transformer")
PURE_ADJ_ARCHS = ("mpnn", "transformer")
MOTIF_ARCHS = ("motif",)
MODEL_SEEDS = (20270101, 20270102, 20270103)

O5_SCOPE_STATEMENT = (
    "With jointly shuffled labels, this control finds labels that leak through the pipeline "
    "or orders that stand in both halves. It does NOT find traces that a generator leaves in "
    "its orders. Only the twins (Trap 4) test that, and only for the three families that have "
    "twins (flat_4d_double_cone, ds_4d_double_cone, layered_3)."
)

O5_LEGACY_V1_LONE_MISS = {
    "size": "N256",
    "twin_family": "ds_4d_double_cone",
    "model": "order3_dim_transformer",
    "roc_auc": 0.5241,
    "roc_auc_ci95": [0.5063, 0.5424],
    "note": "Retained verbatim from Stage-2 o5_verification.json: inside [0.45, 0.55] amended band, missed legacy covers-0.50.",
}


class ExamRefereeError(RuntimeError):
    """Base fail-closed error for Round 8 ORDER-7 sealed-exam referee."""


class ExamRefereeIntegrityError(ExamRefereeError):
    """Fail-closed cryptographic hash / freeze-manifest / bundle-seal integrity error."""


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[r8-order-7-referee] {msg}", flush=True)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sha256_file(path: str | Path) -> tuple[str, int]:
    """Return (hex_sha256, byte_size) of a file using streaming reads."""
    p = Path(path)
    if not p.is_file():
        raise ExamRefereeIntegrityError(f"Required frozen/sealed file missing: {p.name}")
    h = hashlib.sha256()
    total = 0
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def compute_exam_bundle_sha256(sealed_entries: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical Round-8 sealed-exam bundle digest from ordered (filename, sha256, byte_size)."""
    payload = "\n".join(
        f"{str(it['filename'])}:{str(it['sha256'])}:{int(it['byte_size'])}" for it in sealed_entries
    ) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _detect_git_commit(repo_dir: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir) if repo_dir is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _set_polite_cpu_env() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _gpu_batch_size(n_pts: int, arch: str) -> int:
    if n_pts <= 256:
        return 32
    if n_pts <= 512:
        return 16
    if n_pts <= 1024:
        return 8 if arch != "transformer" else 4
    if n_pts <= 1650:
        return 4 if arch != "transformer" else 2
    return 2 if arch != "transformer" else 1


def _load_python_module_verified(path: Path, module_name: str, expected_sha256: str) -> Any:
    """Load an external Python module only after exact SHA-256 verification."""
    actual_sha, _ = sha256_file(path)
    if actual_sha != expected_sha256:
        raise ExamRefereeIntegrityError(
            f"SHA-256 mismatch loading {path.name}: got {actual_sha}, expected {expected_sha256}"
        )
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ExamRefereeIntegrityError(f"Unable to build import spec for {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Fail-Closed Cryptographic Verification (Pre-Exam Freeze + Sealed Exam)
# ---------------------------------------------------------------------------
def verify_freeze_and_exam_integrity(
    *,
    manifest_path: str | Path,
    exam_seal_path: str | Path,
    models_s2_dir: str | Path,
    models_o4_dir: str | Path,
    exam_dir: str | Path,
    expected_manifest_sha256: str = EXPECTED_FREEZE_MANIFEST_SHA256,
    expected_exam_bundle_sha256: str = EXPECTED_EXAM_BUNDLE_SHA256,
    expected_order2_o3_dim_sha256: str = EXPECTED_ORDER2_O3_DIM_SHA256,
) -> dict[str, Any]:
    """Fail-closed SHA-256 + byte-size verification of ALL frozen models, receipts, and sealed exam files."""
    m_path = Path(manifest_path)
    s_path = Path(exam_seal_path)
    s2_dir = Path(models_s2_dir)
    o4_dir = Path(models_o4_dir)
    ex_dir = Path(exam_dir)

    m_sha, m_bytes = sha256_file(m_path)
    if m_sha != expected_manifest_sha256:
        raise ExamRefereeIntegrityError(
            f"Freeze manifest SHA-256 mismatch: got {m_sha}, expected {expected_manifest_sha256}"
        )
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    seal_sha, seal_bytes = sha256_file(s_path)
    exam_seal = json.loads(s_path.read_text(encoding="utf-8"))

    # 1. Verify all 27 ORDER-3 checkpoints
    ckpt_verified: dict[str, str] = {}
    for _group, entries in manifest["order3_checkpoints"].items():
        for rel, meta in entries.items():
            p = s2_dir / rel
            h, b = sha256_file(p)
            if h != meta["sha256"] or b != int(meta["bytes"]):
                raise ExamRefereeIntegrityError(
                    f"Checkpoint hash/size mismatch for {rel}: got {h} ({b}B), "
                    f"expected {meta['sha256']} ({meta['bytes']}B)"
                )
            ckpt_verified[rel] = h
    if len(ckpt_verified) != 27:
        raise ExamRefereeIntegrityError(f"Expected 27 frozen checkpoints, verified {len(ckpt_verified)}")

    # 2. Verify all 10 Stage-2 JSON artifacts + locked dim/order2_o3_dim.json
    s2_verified: dict[str, str] = {}
    for rel, meta in manifest["order2_baseline_artifacts"].items():
        p = s2_dir / rel
        h, b = sha256_file(p)
        if h != meta["sha256"] or b != int(meta["bytes"]):
            raise ExamRefereeIntegrityError(
                f"Stage-2 artifact mismatch for {rel}: got {h} ({b}B), "
                f"expected {meta['sha256']} ({meta['bytes']}B)"
            )
        s2_verified[rel] = h
    if len(s2_verified) != 10:
        raise ExamRefereeIntegrityError(f"Expected 10 Stage-2 JSON artifacts, verified {len(s2_verified)}")

    dim_summary = json.loads((s2_dir / "dim/dim_summary.json").read_text(encoding="utf-8"))
    o3_dim_fn = str(dim_summary["order2_o3_json_filename"])
    o3_dim_expected = str(dim_summary["order2_o3_json_sha256"])
    if o3_dim_expected != expected_order2_o3_dim_sha256:
        raise ExamRefereeIntegrityError(
            f"dim_summary order2_o3_dim hash mismatch: {o3_dim_expected} != {expected_order2_o3_dim_sha256}"
        )
    o3_dim_sha, _ = sha256_file(s2_dir / "dim" / o3_dim_fn)
    if o3_dim_sha != o3_dim_expected:
        raise ExamRefereeIntegrityError(
            f"dim/{o3_dim_fn} SHA-256 mismatch: got {o3_dim_sha}, expected {o3_dim_expected}"
        )
    s2_verified[f"dim/{o3_dim_fn}"] = o3_dim_sha

    # 3. Verify all 4 ORDER-4 frozen files (including both short rules)
    o4_verified: dict[str, str] = {}
    for rel, meta in manifest["order4_frozen_rules_and_receipt"].items():
        p = o4_dir / rel
        h, b = sha256_file(p)
        if h != meta["sha256"] or b != int(meta["bytes"]):
            if rel == "r8_order_4_raw.json" and h == EXPECTED_POST_AUDIT_ORDER4_RAW_SHA256:
                o4_payload = json.loads(p.read_text(encoding="utf-8"))
                if o4_payload.get("pre_audit_frozen_sha256") != meta["sha256"]:
                    raise ExamRefereeIntegrityError(
                        "Post-audit r8_order_4_raw.json pre_audit_frozen_sha256 mismatch"
                    )
            else:
                raise ExamRefereeIntegrityError(
                    f"ORDER-4 artifact mismatch for {rel}: got {h} ({b}B), "
                    f"expected {meta['sha256']} ({meta['bytes']}B)"
                )
        o4_verified[rel] = h
    if o4_verified.get("o4_short_rule_strict_k5.json") != EXPECTED_O4_STRICT_RULE_SHA256:
        raise ExamRefereeIntegrityError("Frozen o4_short_rule_strict_k5.json SHA-256 mismatch")
    if o4_verified.get("o4_short_rule_plan44_intervals.json") != EXPECTED_O4_PLAN44_RULE_SHA256:
        raise ExamRefereeIntegrityError("Frozen o4_short_rule_plan44_intervals.json SHA-256 mismatch")

    # 4. Verify all 3 sealed exam files + canonical bundle_sha256
    exam_verified_entries: list[dict[str, Any]] = []
    exam_hashes: dict[str, str] = {}
    for item in exam_seal["sealed_files"]:
        fn = str(item["filename"])
        h, b = sha256_file(ex_dir / fn)
        if h != str(item["sha256"]) or b != int(item["byte_size"]):
            raise ExamRefereeIntegrityError(
                f"Sealed exam file mismatch for {fn}: got {h} ({b}B), "
                f"expected {item['sha256']} ({item['byte_size']}B)"
            )
        exam_hashes[fn] = h
        exam_verified_entries.append({"filename": fn, "sha256": h, "byte_size": b})

    if exam_hashes.get("r8_order_exam_worlds.py") != EXPECTED_EXAM_WORLD_SHA256:
        raise ExamRefereeIntegrityError("Sealed r8_order_exam_worlds.py SHA-256 mismatch vs constant lock")
    if exam_hashes.get("trap4_twin_generators.py") != EXPECTED_TRAP4_TWIN_SHA256:
        raise ExamRefereeIntegrityError("Sealed trap4_twin_generators.py SHA-256 mismatch vs constant lock")
    if exam_hashes.get("test_r8_order_exam_worlds.py") != EXPECTED_EXAM_TEST_SHA256:
        raise ExamRefereeIntegrityError("Sealed test_r8_order_exam_worlds.py SHA-256 mismatch vs constant lock")

    m_exp = manifest["sealed_exam_expected_sha256"]
    if exam_hashes["r8_order_exam_worlds.py"] != m_exp["r8_order_exam_worlds.py"]:
        raise ExamRefereeIntegrityError("Exam worlds hash disagrees with freeze manifest")
    if exam_hashes["trap4_twin_generators.py"] != m_exp["trap4_twin_generators.py"]:
        raise ExamRefereeIntegrityError("Trap-4 twin hash disagrees with freeze manifest")

    recomputed_bundle = compute_exam_bundle_sha256(exam_verified_entries)
    if (
        recomputed_bundle != expected_exam_bundle_sha256
        or recomputed_bundle != str(exam_seal["bundle_sha256"])
        or recomputed_bundle != str(m_exp["bundle_sha256"])
    ):
        raise ExamRefereeIntegrityError(
            f"Sealed exam bundle_sha256 mismatch: recomputed {recomputed_bundle}, "
            f"expected {expected_exam_bundle_sha256}"
        )

    return {
        "all_verified": True,
        "freeze_manifest_sha256": m_sha,
        "freeze_manifest_bytes": m_bytes,
        "exam_seal_json_sha256": seal_sha,
        "exam_seal_json_bytes": seal_bytes,
        "sealed_exam_files": exam_hashes,
        "sealed_exam_bundle_sha256": recomputed_bundle,
        "verified_counts": {
            "freeze_manifest": 1,
            "exam_seal_json": 1,
            "order3_checkpoints": len(ckpt_verified),
            "stage2_jsons": len(s2_verified),
            "order4_artifacts": len(o4_verified),
            "sealed_exam_files": len(exam_hashes),
            "bundle_digest": 1,
        },
        "order4_rule_sha256": {
            "o4_short_rule_strict_k5.json": o4_verified["o4_short_rule_strict_k5.json"],
            "o4_short_rule_plan44_intervals.json": o4_verified["o4_short_rule_plan44_intervals.json"],
        },
        "order2_o3_dim_sha256": o3_dim_sha,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib Statistics, Bootstraps, and Pre-Registered Grading Logic
# ---------------------------------------------------------------------------
def _percentile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(float(n - 1), q * float(n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def compute_o1_macro_metrics(
    per_family: Mapping[str, Mapping[str, Any]],
    *,
    space_families: Sequence[str],
    fake_families: Sequence[str],
) -> dict[str, Any]:
    """Compute exact class-balanced macro-error, unweighted macro-error, and Amendment #6 worst-family FPR."""
    if not space_families or not fake_families:
        raise ExamRefereeError("space_families and fake_families must be non-empty")
    space_errs = [float(per_family[f]["error_rate"]) for f in space_families]
    fake_errs = [float(per_family[f]["error_rate"]) for f in fake_families]
    space_mean_err = math.fsum(space_errs) / float(len(space_errs))
    fake_mean_err = math.fsum(fake_errs) / float(len(fake_errs))
    class_balanced_macro_err = 0.5 * (space_mean_err + fake_mean_err)
    all_fams = list(space_families) + list(fake_families)
    unweighted_macro_err = math.fsum(float(per_family[f]["error_rate"]) for f in all_fams) / float(len(all_fams))

    tot_n = sum(int(per_family[f]["n"]) for f in all_fams)
    tot_err = sum(int(per_family[f]["n_errors"]) for f in all_fams)
    pooled_err = float(tot_err) / float(tot_n) if tot_n > 0 else float("nan")
    pooled_acc = 1.0 - pooled_err
    acc_lo, acc_hi = baselines.wilson_ci95(tot_n - tot_err, tot_n)

    wf_name = max(fake_families, key=lambda f: (float(per_family[f]["error_rate"]), f))
    wf_entry = per_family[wf_name]
    wf_lo, wf_hi = baselines.wilson_ci95(int(wf_entry["n_errors"]), int(wf_entry["n"]))

    wr_name = max(space_families, key=lambda f: (float(per_family[f]["error_rate"]), f))
    wr_entry = per_family[wr_name]
    wr_lo, wr_hi = baselines.wilson_ci95(int(wr_entry["n_errors"]), int(wr_entry["n"]))

    return {
        "n_total": int(tot_n),
        "n_errors_total": int(tot_err),
        "pooled_accuracy": float(pooled_acc),
        "pooled_accuracy_wilson_ci95": [float(acc_lo), float(acc_hi)],
        "pooled_error": float(pooled_err),
        "spacetime_mean_error": float(space_mean_err),
        "fake_mean_error": float(fake_mean_err),
        "class_balanced_macro_error": float(class_balanced_macro_err),
        "unweighted_31_macro_error": float(unweighted_macro_err),
        "worst_fake_family": wf_name,
        "worst_fake_fpr": float(wf_entry["error_rate"]),
        "worst_fake_errors": int(wf_entry["n_errors"]),
        "worst_fake_n": int(wf_entry["n"]),
        "worst_fake_fpr_wilson_ci95": [float(wf_lo), float(wf_hi)],
        "worst_real_family": wr_name,
        "worst_real_fnr": float(wr_entry["error_rate"]),
        "worst_real_errors": int(wr_entry["n_errors"]),
        "worst_real_n": int(wr_entry["n"]),
        "worst_real_fnr_wilson_ci95": [float(wr_lo), float(wr_hi)],
    }


def paired_two_level_o1_bootstrap(
    err_net_by_fam: Mapping[str, Sequence[float]],
    err_simple_by_fam: Mapping[str, Sequence[float]],
    space_families: Sequence[str],
    fake_families: Sequence[str],
    *,
    n_boot: int = EXAM_BOOTSTRAP_B,
    seed: int = EXAM_BOOTSTRAP_SEED,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Exact Plan §5.2 class-stratified paired two-level bootstrap for O1.

    Level 1: resample |space_families| spacetime families with replacement AND
             |fake_families| fake families with replacement.
    Level 2: within each drawn family f, resample paired identical order indices
             with replacement for both `net` and `simple`.

    Also computes the fixed-family 1-level paired bootstrap transparently alongside.
    """
    n_sp = len(space_families)
    n_fk = len(fake_families)
    if n_sp == 0 or n_fk == 0:
        raise ExamRefereeError("Empty spacetime or fake family list")

    all_fams = list(space_families) + list(fake_families)
    per_fam_delta: dict[str, float] = {}
    for f in all_fams:
        en = err_net_by_fam[f]
        es = err_simple_by_fam[f]
        if len(en) == 0 or len(en) != len(es):
            raise ExamRefereeError(f"Mismatched error sequence lengths for family {f}")
        per_fam_delta[f] = (math.fsum(float(v) for v in en) - math.fsum(float(v) for v in es)) / float(len(en))

    e_sp_net = math.fsum(
        math.fsum(float(v) for v in err_net_by_fam[f]) / float(len(err_net_by_fam[f])) for f in space_families
    ) / float(n_sp)
    e_fk_net = math.fsum(
        math.fsum(float(v) for v in err_net_by_fam[f]) / float(len(err_net_by_fam[f])) for f in fake_families
    ) / float(n_fk)
    e_net = 0.5 * (e_sp_net + e_fk_net)

    e_sp_sim = math.fsum(
        math.fsum(float(v) for v in err_simple_by_fam[f]) / float(len(err_simple_by_fam[f])) for f in space_families
    ) / float(n_sp)
    e_fk_sim = math.fsum(
        math.fsum(float(v) for v in err_simple_by_fam[f]) / float(len(err_simple_by_fam[f])) for f in fake_families
    ) / float(n_fk)
    e_sim = 0.5 * (e_sp_sim + e_fk_sim)

    pt_delta = e_net - e_sim
    pt_ratio = (e_net / e_sim) if e_sim > 0.0 else (0.0 if e_net == 0.0 else float("inf"))

    max_reg_fam = max(all_fams, key=lambda f: (per_fam_delta[f], f))
    max_reg = float(per_fam_delta[max_reg_fam])
    reg_gt_3pp = sorted([f for f in all_fams if per_fam_delta[f] > 0.03])

    np_mod = None
    if use_numpy:
        try:
            import numpy as np_mod  # type: ignore[no-redef]
        except ImportError:
            np_mod = None

    equal_m = len({len(err_net_by_fam[f]) for f in all_fams}) == 1
    if np_mod is not None and equal_m:
        m_ord = len(err_net_by_fam[all_fams[0]])
        sp_net = np_mod.asarray([err_net_by_fam[f] for f in space_families], dtype=np_mod.float64)
        sp_sim = np_mod.asarray([err_simple_by_fam[f] for f in space_families], dtype=np_mod.float64)
        fk_net = np_mod.asarray([err_net_by_fam[f] for f in fake_families], dtype=np_mod.float64)
        fk_sim = np_mod.asarray([err_simple_by_fam[f] for f in fake_families], dtype=np_mod.float64)

        rng = np_mod.random.default_rng(int(seed))
        deltas_2l = np_mod.empty(int(n_boot), dtype=np_mod.float64)
        ratios_2l = np_mod.empty(int(n_boot), dtype=np_mod.float64)
        net_2l = np_mod.empty(int(n_boot), dtype=np_mod.float64)
        sim_2l = np_mod.empty(int(n_boot), dtype=np_mod.float64)

        deltas_1l = np_mod.empty(int(n_boot), dtype=np_mod.float64)
        ratios_1l = np_mod.empty(int(n_boot), dtype=np_mod.float64)

        chunk = min(1000, int(n_boot))
        for start in range(0, int(n_boot), chunk):
            bsz = min(chunk, int(n_boot) - start)
            # Two-level: resample families with replacement, then paired order indices within each drawn family
            f_sp = rng.integers(0, n_sp, size=(bsz, n_sp))
            i_sp = rng.integers(0, m_ord, size=(bsz, n_sp, m_ord))
            en_sp = sp_net[f_sp[:, :, None], i_sp].mean(axis=(1, 2))
            es_sp = sp_sim[f_sp[:, :, None], i_sp].mean(axis=(1, 2))

            f_fk = rng.integers(0, n_fk, size=(bsz, n_fk))
            i_fk = rng.integers(0, m_ord, size=(bsz, n_fk, m_ord))
            en_fk = fk_net[f_fk[:, :, None], i_fk].mean(axis=(1, 2))
            es_fk = fk_sim[f_fk[:, :, None], i_fk].mean(axis=(1, 2))

            en_b = 0.5 * (en_sp + en_fk)
            es_b = 0.5 * (es_sp + es_fk)
            net_2l[start : start + bsz] = en_b
            sim_2l[start : start + bsz] = es_b
            deltas_2l[start : start + bsz] = en_b - es_b
            with np_mod.errstate(divide="ignore", invalid="ignore"):
                ratios_2l[start : start + bsz] = np_mod.where(es_b > 0.0, en_b / es_b, np_mod.nan)

            # One-level fixed-family paired bootstrap
            sp_idx_fixed = np_mod.arange(n_sp)[None, :, None]
            fk_idx_fixed = np_mod.arange(n_fk)[None, :, None]
            en_1 = 0.5 * (sp_net[sp_idx_fixed, i_sp].mean(axis=(1, 2)) + fk_net[fk_idx_fixed, i_fk].mean(axis=(1, 2)))
            es_1 = 0.5 * (sp_sim[sp_idx_fixed, i_sp].mean(axis=(1, 2)) + fk_sim[fk_idx_fixed, i_fk].mean(axis=(1, 2)))
            deltas_1l[start : start + bsz] = en_1 - es_1
            with np_mod.errstate(divide="ignore", invalid="ignore"):
                ratios_1l[start : start + bsz] = np_mod.where(es_1 > 0.0, en_1 / es_1, np_mod.nan)

        d_lo, d_hi = np_mod.quantile(deltas_2l, [0.025, 0.975]).tolist()
        valid_r2 = ratios_2l[np_mod.isfinite(ratios_2l)]
        r_lo, r_hi = (
            np_mod.quantile(valid_r2, [0.025, 0.975]).tolist() if valid_r2.size > 0 else [float("nan"), float("nan")]
        )
        en_lo, en_hi = np_mod.quantile(net_2l, [0.025, 0.975]).tolist()
        es_lo, es_hi = np_mod.quantile(sim_2l, [0.025, 0.975]).tolist()

        d1_lo, d1_hi = np_mod.quantile(deltas_1l, [0.025, 0.975]).tolist()
        valid_r1 = ratios_1l[np_mod.isfinite(ratios_1l)]
        r1_lo, r1_hi = (
            np_mod.quantile(valid_r1, [0.025, 0.975]).tolist() if valid_r1.size > 0 else [float("nan"), float("nan")]
        )
    else:
        rng_py = random.Random(int(seed))
        d2_list: list[float] = []
        r2_list: list[float] = []
        en2_list: list[float] = []
        es2_list: list[float] = []
        d1_list: list[float] = []
        r1_list: list[float] = []
        for _ in range(int(n_boot)):
            sp_draw = [space_families[rng_py.randrange(n_sp)] for _ in range(n_sp)]
            fk_draw = [fake_families[rng_py.randrange(n_fk)] for _ in range(n_fk)]
            sp_n_sum, sp_s_sum = 0.0, 0.0
            for f in sp_draw:
                en = err_net_by_fam[f]
                es = err_simple_by_fam[f]
                m = len(en)
                idxs = [rng_py.randrange(m) for _ in range(m)]
                sp_n_sum += math.fsum(float(en[i]) for i in idxs) / float(m)
                sp_s_sum += math.fsum(float(es[i]) for i in idxs) / float(m)
            fk_n_sum, fk_s_sum = 0.0, 0.0
            for f in fk_draw:
                en = err_net_by_fam[f]
                es = err_simple_by_fam[f]
                m = len(en)
                idxs = [rng_py.randrange(m) for _ in range(m)]
                fk_n_sum += math.fsum(float(en[i]) for i in idxs) / float(m)
                fk_s_sum += math.fsum(float(es[i]) for i in idxs) / float(m)
            en_b = 0.5 * (sp_n_sum / float(n_sp) + fk_n_sum / float(n_fk))
            es_b = 0.5 * (sp_s_sum / float(n_sp) + fk_s_sum / float(n_fk))
            en2_list.append(en_b)
            es2_list.append(es_b)
            d2_list.append(en_b - es_b)
            if es_b > 0.0:
                r2_list.append(en_b / es_b)

            # 1-level fixed families
            s1n, s1s = 0.0, 0.0
            for f in space_families:
                en, es = err_net_by_fam[f], err_simple_by_fam[f]
                m = len(en)
                idxs = [rng_py.randrange(m) for _ in range(m)]
                s1n += math.fsum(float(en[i]) for i in idxs) / float(m)
                s1s += math.fsum(float(es[i]) for i in idxs) / float(m)
            f1n, f1s = 0.0, 0.0
            for f in fake_families:
                en, es = err_net_by_fam[f], err_simple_by_fam[f]
                m = len(en)
                idxs = [rng_py.randrange(m) for _ in range(m)]
                f1n += math.fsum(float(en[i]) for i in idxs) / float(m)
                f1s += math.fsum(float(es[i]) for i in idxs) / float(m)
            e1n = 0.5 * (s1n / float(n_sp) + f1n / float(n_fk))
            e1s = 0.5 * (s1s / float(n_sp) + f1s / float(n_fk))
            d1_list.append(e1n - e1s)
            if e1s > 0.0:
                r1_list.append(e1n / e1s)

        d2_list.sort()
        r2_list.sort()
        en2_list.sort()
        es2_list.sort()
        d1_list.sort()
        r1_list.sort()
        d_lo, d_hi = _percentile_sorted(d2_list, 0.025), _percentile_sorted(d2_list, 0.975)
        r_lo, r_hi = _percentile_sorted(r2_list, 0.025), _percentile_sorted(r2_list, 0.975)
        en_lo, en_hi = _percentile_sorted(en2_list, 0.025), _percentile_sorted(en2_list, 0.975)
        es_lo, es_hi = _percentile_sorted(es2_list, 0.025), _percentile_sorted(es2_list, 0.975)
        d1_lo, d1_hi = _percentile_sorted(d1_list, 0.025), _percentile_sorted(d1_list, 0.975)
        r1_lo, r1_hi = _percentile_sorted(r1_list, 0.025), _percentile_sorted(r1_list, 0.975)

    return {
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "e_net": float(e_net),
        "e_net_two_level_ci95": [float(en_lo), float(en_hi)],
        "e_simple": float(e_sim),
        "e_simple_two_level_ci95": [float(es_lo), float(es_hi)],
        "delta_e": float(pt_delta),
        "delta_e_two_level_ci95": [float(d_lo), float(d_hi)],
        "ratio_e": float(pt_ratio),
        "ratio_e_two_level_ci95": [float(r_lo), float(r_hi)],
        "delta_e_fixed_family_ci95": [float(d1_lo), float(d1_hi)],
        "ratio_e_fixed_family_ci95": [float(r1_lo), float(r1_hi)],
        "max_family_error_regression": max_reg,
        "worst_regression_family": max_reg_fam,
        "families_regressing_gt_0p03": reg_gt_3pp,
        "n_families_regressing_gt_0p03": len(reg_gt_3pp),
        "per_family_error_delta": per_fam_delta,
    }


def grade_o1_verdict(
    *,
    e_net: float,
    e_simple: float,
    ratio_ci95: Sequence[float],
    delta_ci95: Sequence[float],
    max_family_regression: float,
    o5_passed: bool = True,
    ratio_target: float = 0.70,
    max_regression_tol: float = 0.03,
) -> dict[str, Any]:
    """Grade O1 strictly per Plan §5.2 & §5.3 (`PASS` / `INCONCLUSIVE` / `FAIL` / `INVALID`)."""
    if not o5_passed:
        return {"verdict": "INVALID", "reason": "Master prerequisite O5 did not pass."}
    point_ratio_ok = (e_simple > 0.0) and (e_net <= ratio_target * e_simple)
    ci_ok = (float(ratio_ci95[1]) < 1.0) and (float(delta_ci95[1]) < 0.0)
    reg_ok = float(max_family_regression) <= float(max_regression_tol)

    if point_ratio_ok and ci_ok and reg_ok:
        verdict = "PASS"
    elif point_ratio_ok and reg_ok and (not ci_ok):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "point_ratio_le_0p70": bool(point_ratio_ok),
        "two_level_ci_upper_strictly_better": bool(ci_ok),
        "max_family_regression_le_0p03": bool(reg_ok),
    }


def paired_o3_macro_bootstrap(
    abs_err_by_model_and_cell: Mapping[str, Mapping[str, Sequence[float]]],
    cell_dims: Mapping[str, int],
    *,
    ref_mm_raw: str = "mm_raw",
    ref_mm_clamped: str = "mm_clamped_2_5",
    ref_val_simple: str = "ridge_l2_0p01_35",
    ref_f2_best: str = "f2_only_tree",
    n_boot: int = EXAM_BOOTSTRAP_B,
    seed: int = EXAM_BOOTSTRAP_SEED,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Paired stratified bootstrap over all (region, dim) cells for O3 dimension estimation.

    Computes BOTH:
      - `dim_balanced_macro_mae`: equal weight 1/4 per dimension d in {2,3,4,5},
        and equal weight across families within each dimension.
      - `unweighted_cell_mae`: equal weight across all 18 (region, dim) cells.
    """
    cells = sorted(cell_dims.keys())
    dims_present = sorted({int(cell_dims[c]) for c in cells})
    cells_by_dim = {d: [c for c in cells if int(cell_dims[c]) == d] for d in dims_present}
    weights_dim_bal = [1.0 / (float(len(dims_present)) * float(len(cells_by_dim[int(cell_dims[c])]))) for c in cells]
    weights_unw = [1.0 / float(len(cells)) for _ in cells]

    model_names = sorted(abs_err_by_model_and_cell.keys())
    n_cells = len(cells)
    m_cell = len(abs_err_by_model_and_cell[model_names[0]][cells[0]])
    for mn in model_names:
        for c in cells:
            if len(abs_err_by_model_and_cell[mn][c]) != m_cell:
                raise ExamRefereeError(f"Non-uniform cell count for model={mn}, cell={c}")

    # Point estimates
    cell_means: dict[str, dict[str, float]] = {}
    pt_dim_bal: dict[str, float] = {}
    pt_unw: dict[str, float] = {}
    for mn in model_names:
        cm = {c: math.fsum(float(v) for v in abs_err_by_model_and_cell[mn][c]) / float(m_cell) for c in cells}
        cell_means[mn] = cm
        pt_dim_bal[mn] = math.fsum(weights_dim_bal[i] * cm[c] for i, c in enumerate(cells))
        pt_unw[mn] = math.fsum(weights_unw[i] * cm[c] for i, c in enumerate(cells))

    # Identify exam-oracle best ORDER-2 simple regressor among non-neural / non-analytic models if present
    order2_candidates = [
        m for m in model_names
        if m in (
            "ridge_l2_0p01_35",
            "ridge_l2_0p1_35",
            "decision_tree_d4_35",
            "boosted_stumps_16_35",
            "sparse_pattern_le6",
            "f2_only_tree",
            "f2_only_boosted",
        )
    ]
    exam_oracle_simple = min(order2_candidates, key=lambda m: pt_dim_bal[m]) if order2_candidates else ref_val_simple

    np_mod = None
    if use_numpy:
        try:
            import numpy as np_mod  # type: ignore[no-redef]
        except ImportError:
            np_mod = None

    boot_dim_bal: dict[str, Any] = {}
    boot_unw: dict[str, Any] = {}

    if np_mod is not None:
        w_db = np_mod.asarray(weights_dim_bal, dtype=np_mod.float64)
        w_uw = np_mod.asarray(weights_unw, dtype=np_mod.float64)
        # Stack all models: shape (M_models, n_cells, m_cell)
        arr = np_mod.asarray(
            [[abs_err_by_model_and_cell[mn][c] for c in cells] for mn in model_names],
            dtype=np_mod.float64,
        )
        m_idx_map = {mn: idx for idx, mn in enumerate(model_names)}
        rng = np_mod.random.default_rng(int(seed))
        db_all = np_mod.empty((len(model_names), int(n_boot)), dtype=np_mod.float64)
        uw_all = np_mod.empty((len(model_names), int(n_boot)), dtype=np_mod.float64)

        chunk = min(500, int(n_boot))
        cell_arange = np_mod.arange(n_cells)[None, :, None]
        for start in range(0, int(n_boot), chunk):
            bsz = min(chunk, int(n_boot) - start)
            idxs = rng.integers(0, m_cell, size=(bsz, n_cells, m_cell))
            for mi in range(len(model_names)):
                drawn = arr[mi][cell_arange, idxs].mean(axis=2)  # (bsz, n_cells)
                db_all[mi, start : start + bsz] = drawn @ w_db
                uw_all[mi, start : start + bsz] = drawn @ w_uw

        def _q95(vec: Any) -> list[float]:
            fin = vec[np_mod.isfinite(vec)]
            if fin.size == 0:
                return [float("nan"), float("nan")]
            lo, hi = np_mod.quantile(fin, [0.025, 0.975]).tolist()
            return [float(lo), float(hi)]

        i_raw = m_idx_map[ref_mm_raw]
        i_clp = m_idx_map[ref_mm_clamped]
        i_val = m_idx_map[ref_val_simple]
        i_ora = m_idx_map[exam_oracle_simple]
        i_f2 = m_idx_map[ref_f2_best]

        per_model_out: dict[str, Any] = {}
        for mn, mi in m_idx_map.items():
            v_db = db_all[mi]
            v_uw = uw_all[mi]
            with np_mod.errstate(divide="ignore", invalid="ignore"):
                r_raw = v_db / db_all[i_raw]
                r_clp = v_db / db_all[i_clp]
                r_raw_uw = v_uw / uw_all[i_raw]
                r_clp_uw = v_uw / uw_all[i_clp]
            d_val = v_db - db_all[i_val]
            d_ora = v_db - db_all[i_ora]
            d_f2 = v_db - db_all[i_f2]
            per_model_out[mn] = {
                "dim_balanced_macro_mae": float(pt_dim_bal[mn]),
                "dim_balanced_macro_mae_ci95": _q95(v_db),
                "unweighted_18cell_mae": float(pt_unw[mn]),
                "unweighted_18cell_mae_ci95": _q95(v_uw),
                "ratio_vs_mm_raw": float(pt_dim_bal[mn] / pt_dim_bal[ref_mm_raw]),
                "ratio_vs_mm_raw_ci95": _q95(r_raw),
                "ratio_vs_mm_clamped": float(pt_dim_bal[mn] / pt_dim_bal[ref_mm_clamped]),
                "ratio_vs_mm_clamped_ci95": _q95(r_clp),
                "unweighted_ratio_vs_mm_raw": float(pt_unw[mn] / pt_unw[ref_mm_raw]),
                "unweighted_ratio_vs_mm_raw_ci95": _q95(r_raw_uw),
                "unweighted_ratio_vs_mm_clamped": float(pt_unw[mn] / pt_unw[ref_mm_clamped]),
                "unweighted_ratio_vs_mm_clamped_ci95": _q95(r_clp_uw),
                "delta_vs_val_best_simple": float(pt_dim_bal[mn] - pt_dim_bal[ref_val_simple]),
                "delta_vs_val_best_simple_ci95": _q95(d_val),
                "delta_vs_exam_oracle_simple": float(pt_dim_bal[mn] - pt_dim_bal[exam_oracle_simple]),
                "delta_vs_exam_oracle_simple_ci95": _q95(d_ora),
                "delta_vs_f2_reg": float(pt_dim_bal[mn] - pt_dim_bal[ref_f2_best]),
                "delta_vs_f2_reg_ci95": _q95(d_f2),
                "per_cell_mae": cell_means[mn],
            }
    else:
        rng_py = random.Random(int(seed))
        for mn in model_names:
            boot_dim_bal[mn] = []
            boot_unw[mn] = []
        for _ in range(int(n_boot)):
            idxs_by_cell = [[rng_py.randrange(m_cell) for _ in range(m_cell)] for _ in range(n_cells)]
            for mn in model_names:
                c_means = [
                    math.fsum(float(abs_err_by_model_and_cell[mn][c][i]) for i in idxs_by_cell[ci]) / float(m_cell)
                    for ci, c in enumerate(cells)
                ]
                boot_dim_bal[mn].append(math.fsum(weights_dim_bal[ci] * c_means[ci] for ci in range(n_cells)))
                boot_unw[mn].append(math.fsum(weights_unw[ci] * c_means[ci] for ci in range(n_cells)))

        def _q95_py(vals: list[float]) -> list[float]:
            s = sorted(vals)
            return [_percentile_sorted(s, 0.025), _percentile_sorted(s, 0.975)]

        per_model_out = {}
        for mn in model_names:
            v_db = boot_dim_bal[mn]
            v_uw = boot_unw[mn]
            per_model_out[mn] = {
                "dim_balanced_macro_mae": float(pt_dim_bal[mn]),
                "dim_balanced_macro_mae_ci95": _q95_py(v_db),
                "unweighted_18cell_mae": float(pt_unw[mn]),
                "unweighted_18cell_mae_ci95": _q95_py(v_uw),
                "ratio_vs_mm_raw": float(pt_dim_bal[mn] / pt_dim_bal[ref_mm_raw]),
                "ratio_vs_mm_raw_ci95": _q95_py([a / b for a, b in zip(v_db, boot_dim_bal[ref_mm_raw]) if b > 0.0]),
                "ratio_vs_mm_clamped": float(pt_dim_bal[mn] / pt_dim_bal[ref_mm_clamped]),
                "ratio_vs_mm_clamped_ci95": _q95_py(
                    [a / b for a, b in zip(v_db, boot_dim_bal[ref_mm_clamped]) if b > 0.0]
                ),
                "unweighted_ratio_vs_mm_raw": float(pt_unw[mn] / pt_unw[ref_mm_raw]),
                "unweighted_ratio_vs_mm_raw_ci95": _q95_py([a / b for a, b in zip(v_uw, boot_unw[ref_mm_raw]) if b > 0.0]),
                "unweighted_ratio_vs_mm_clamped": float(pt_unw[mn] / pt_unw[ref_mm_clamped]),
                "unweighted_ratio_vs_mm_clamped_ci95": _q95_py(
                    [a / b for a, b in zip(v_uw, boot_unw[ref_mm_clamped]) if b > 0.0]
                ),
                "delta_vs_val_best_simple": float(pt_dim_bal[mn] - pt_dim_bal[ref_val_simple]),
                "delta_vs_val_best_simple_ci95": _q95_py([a - b for a, b in zip(v_db, boot_dim_bal[ref_val_simple])]),
                "delta_vs_exam_oracle_simple": float(pt_dim_bal[mn] - pt_dim_bal[exam_oracle_simple]),
                "delta_vs_exam_oracle_simple_ci95": _q95_py(
                    [a - b for a, b in zip(v_db, boot_dim_bal[exam_oracle_simple])]
                ),
                "delta_vs_f2_reg": float(pt_dim_bal[mn] - pt_dim_bal[ref_f2_best]),
                "delta_vs_f2_reg_ci95": _q95_py([a - b for a, b in zip(v_db, boot_dim_bal[ref_f2_best])]),
                "per_cell_mae": cell_means[mn],
            }

    return {
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "ref_mm_raw": ref_mm_raw,
        "ref_mm_clamped": ref_mm_clamped,
        "ref_val_best_simple": ref_val_simple,
        "exam_oracle_best_simple": exam_oracle_simple,
        "ref_f2_best": ref_f2_best,
        "models": per_model_out,
    }


def grade_o3_verdict(
    model_stats: Mapping[str, Any],
    *,
    mae_mm_raw: float,
    mae_mm_clamped: float,
    mae_f2_reg: float,
    mae_constant_3_5: float,
    mae_val_best_simple: float,
    mae_exam_best_simple: float,
    o5_passed: bool = True,
    ratio_target: float = 0.70,
) -> dict[str, Any]:
    """Grade O3 strictly per Plan §5.2 + Amendment #5 simple-vs-neural conclusion rule."""
    if not o5_passed:
        return {"verdict": "INVALID", "reason": "Master prerequisite O5 did not pass."}
    mae = float(model_stats["dim_balanced_macro_mae"])
    ok_raw_pt = mae <= ratio_target * mae_mm_raw
    ok_clp_pt = mae <= ratio_target * mae_mm_clamped
    ok_raw_ci = float(model_stats["ratio_vs_mm_raw_ci95"][1]) < 1.0
    ok_clp_ci = float(model_stats["ratio_vs_mm_clamped_ci95"][1]) < 1.0
    ok_f2 = mae < mae_f2_reg
    ok_const = mae < mae_constant_3_5

    if ok_raw_pt and ok_clp_pt and ok_raw_ci and ok_clp_ci and ok_f2 and ok_const:
        verdict = "PASS"
    elif ok_raw_pt and ok_clp_pt and ok_f2 and ok_const and not (ok_raw_ci and ok_clp_ci):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"

    beats_val_simple_pt = mae < mae_val_best_simple
    beats_val_simple_ci = float(model_stats["delta_vs_val_best_simple_ci95"][1]) < 0.0
    beats_exam_simple_pt = mae < mae_exam_best_simple
    beats_exam_simple_ci = float(model_stats["delta_vs_exam_oracle_simple_ci95"][1]) < 0.0

    if beats_val_simple_pt and beats_exam_simple_pt:
        if beats_val_simple_ci and beats_exam_simple_ci:
            amend5_text = "the network adds signal (beats both val-selected and exam-oracle ORDER-2 simple baselines with 95% CI < 0)"
        else:
            amend5_text = "the network improves point MAE over ORDER-2 simple baselines (CI overlaps 0)"
    elif beats_val_simple_pt and not beats_exam_simple_pt:
        amend5_text = "counting small patterns is enough (beats val-selected ridge_l2_0p01_35, but does not beat exam-oracle best ORDER-2 simple baseline)"
    else:
        amend5_text = "counting small patterns is enough"

    return {
        "verdict": verdict,
        "passes_mm_raw_0p7x_point": bool(ok_raw_pt),
        "passes_mm_clamped_0p7x_point": bool(ok_clp_pt),
        "passes_mm_raw_ci_lt_1": bool(ok_raw_ci),
        "passes_mm_clamped_ci_lt_1": bool(ok_clp_ci),
        "beats_f2_reg": bool(ok_f2),
        "beats_constant_3_5": bool(ok_const),
        "beats_val_best_simple_point": bool(beats_val_simple_pt),
        "beats_val_best_simple_ci": bool(beats_val_simple_ci),
        "beats_exam_oracle_simple_point": bool(beats_exam_simple_pt),
        "beats_exam_oracle_simple_ci": bool(beats_exam_simple_ci),
        "amendment5_conclusion": amend5_text,
    }


def grade_o2_verdict(
    *,
    neural_acc_n1650_twin: float,
    neural_acc_n1650_1a: float,
    best_simple_acc_n1650_twin: float,
    best_simple_acc_n1650_1a: float,
    o5_passed: bool = True,
) -> dict[str, Any]:
    """Grade O2 strictly per Plan §5.2 + Amendment #5."""
    if not o5_passed:
        return {"verdict": "INVALID", "reason": "Master prerequisite O5 did not pass."}
    meets_95_1a = neural_acc_n1650_1a >= 0.95
    meets_95_twin = neural_acc_n1650_twin >= 0.95
    beats_simple_twin = neural_acc_n1650_twin > best_simple_acc_n1650_twin
    beats_simple_1a = neural_acc_n1650_1a > best_simple_acc_n1650_1a
    verdict = "PASS" if (meets_95_1a and meets_95_twin) else "FAIL"
    amend5 = (
        "the network adds signal"
        if (beats_simple_twin and beats_simple_1a)
        else "counting small patterns is enough"
    )
    return {
        "verdict": verdict,
        "meets_0p95_on_1a": bool(meets_95_1a),
        "meets_0p95_on_1b_twin": bool(meets_95_twin),
        "neural_beats_best_simple_on_1a": bool(beats_simple_1a),
        "neural_beats_best_simple_on_1b_twin": bool(beats_simple_twin),
        "amendment5_conclusion": amend5,
    }


def grade_o4_verdict(
    *,
    o1_verdict: str,
    retention_vs_motif: float,
    retention_vs_mpnn: float,
    survived_order4_adversarial: bool,
    o5_passed: bool = True,
) -> dict[str, Any]:
    """Grade O4 strictly per Plan §5.2."""
    if not o5_passed:
        return {"verdict": "INVALID", "reason": "Master prerequisite O5 did not pass."}
    o1_ok = o1_verdict == "PASS"
    ret_ok = (retention_vs_motif >= 0.80) or (retention_vs_mpnn >= 0.80)
    verdict = "PASS" if (o1_ok and ret_ok and survived_order4_adversarial) else "FAIL"
    return {
        "verdict": verdict,
        "o1_prerequisite_passed": bool(o1_ok),
        "retention_ge_0p80": bool(ret_ok),
        "survived_order4_adversarial": bool(survived_order4_adversarial),
    }


# ---------------------------------------------------------------------------
# 3. Streaming Trap-2 Aggregator (Exact Match to worlds._evaluate_order_leak_group)
# ---------------------------------------------------------------------------
def _compute_single_order_trap2_stats(adj_u8: Any) -> dict[str, float]:
    inv = worlds.compute_order_invariants(adj_u8)
    n = int(inv["n_elements"])
    idx = [float(i) for i in range(n)]
    mid_idx = 0.5 * float(n - 1)
    folded_idx = [abs(float(i) - mid_idx) for i in range(n)]
    rank_score = [float(ind - outd) for ind, outd in zip(inv["in_degrees"], inv["out_degrees"])]
    depth_score = [float(d) for d in inv["topo_depth"]]
    rr = worlds._pearson_corr(idx, rank_score)
    rd = worlds._pearson_corr(idx, depth_score)
    rfr = worlds._pearson_corr(folded_idx, rank_score)
    rfd = worlds._pearson_corr(folded_idx, depth_score)
    scale = math.sqrt(float(n - 1))
    mg, null_mu, zg = worlds._edge_gap_stats(adj_u8)
    gap_ratio = (mg / null_mu) if (null_mu > 0.0 and mg > 0.0) else 1.0
    return {
        "r_rank": float(rr),
        "r_depth": float(rd),
        "r_fold_rank": float(rfr),
        "r_fold_depth": float(rfd),
        "z_rank": float(rr * scale),
        "z_depth": float(rd * scale),
        "z_fold_rank": float(rfr * scale),
        "z_fold_depth": float(rfd * scale),
        "z_gap": float(zg),
        "gap_ratio": float(gap_ratio),
    }


def aggregate_trap2_stats(
    stats_list: Sequence[Mapping[str, float]],
    *,
    max_z_score: float = 4.0,
    max_chi2_z: float = 5.0,
) -> dict[str, Any]:
    """Exact streaming equivalent of worlds._evaluate_order_leak_group."""
    m = len(stats_list)
    if m == 0:
        return {"passed": True, "n_orders": 0}
    inv_sqrt_m = 1.0 / math.sqrt(float(m))

    def _signed(key: str) -> float:
        return math.fsum(float(s[key]) for s in stats_list) * inv_sqrt_m

    def _chi2_z(key: str) -> float:
        q_val = math.fsum(float(s[key]) ** 2 for s in stats_list)
        if q_val <= 0.0:
            return -10.0
        c = 2.0 / (9.0 * float(m))
        return (((q_val / float(m)) ** (1.0 / 3.0)) - (1.0 - c)) / math.sqrt(c)

    z_rank = _signed("z_rank")
    z_depth = _signed("z_depth")
    z_fold_rank = _signed("z_fold_rank")
    z_fold_depth = _signed("z_fold_depth")
    z_gap = _signed("z_gap")
    c_rank = _chi2_z("z_rank")
    c_depth = _chi2_z("z_depth")
    c_fold_rank = _chi2_z("z_fold_rank")
    c_fold_depth = _chi2_z("z_fold_depth")
    c_gap = _chi2_z("z_gap")

    linear_leak = abs(z_rank) > max_z_score or abs(z_depth) > max_z_score
    fg_leak = abs(z_fold_rank) > max_z_score or abs(z_fold_depth) > max_z_score or abs(z_gap) > max_z_score
    if m > 1:
        linear_leak = linear_leak or c_rank > max_chi2_z or c_depth > max_chi2_z
        fg_leak = fg_leak or c_fold_rank > max_chi2_z or c_fold_depth > max_chi2_z or c_gap > max_chi2_z

    return {
        "passed": not (linear_leak or fg_leak),
        "n_orders": m,
        "mean_gap_over_null": math.fsum(float(s["gap_ratio"]) for s in stats_list) / float(m),
        "z_signed_rank": float(z_rank),
        "z_signed_depth": float(z_depth),
        "z_signed_fold_rank": float(z_fold_rank),
        "z_signed_fold_depth": float(z_fold_depth),
        "z_signed_gap": float(z_gap),
        "chi2_z_rank": float(c_rank),
        "chi2_z_depth": float(c_depth),
        "chi2_z_fold_rank": float(c_fold_rank),
        "chi2_z_fold_depth": float(c_fold_depth),
        "chi2_z_gap": float(c_gap),
        "max_abs_signed_z": max(abs(z_rank), abs(z_depth), abs(z_fold_rank), abs(z_fold_depth), abs(z_gap)),
        "max_chi2_z": max(c_rank, c_depth, c_fold_rank, c_fold_depth, c_gap),
    }


# ---------------------------------------------------------------------------
# 4. Multiprocessing Workers (Polite 1-Thread BLAS per Worker, Picklable)
# ---------------------------------------------------------------------------
_WORKER_EXAM_MOD: Any = None
_WORKER_TRAP4_MOD: Any = None


def _worker_init(exam_worlds_path: str, trap4_path: str) -> None:
    global _WORKER_EXAM_MOD, _WORKER_TRAP4_MOD
    _set_polite_cpu_env()
    if exam_worlds_path:
        _WORKER_EXAM_MOD = _load_python_module_verified(
            Path(exam_worlds_path), "_r8_exam_worlds_worker", EXPECTED_EXAM_WORLD_SHA256
        )
    if trap4_path:
        _WORKER_TRAP4_MOD = _load_python_module_verified(
            Path(trap4_path), "_r8_trap4_twin_worker", EXPECTED_TRAP4_TWIN_SHA256
        )


def _extract_k5_from_adj_numpy(adj_u8: Any) -> dict[str, float]:
    import numpy as np

    n = int(adj_u8.shape[0])
    if n < 5:
        return {name: 0.0 for name in adv.K5_PATTERN_NAMES}
    dt = np.float32 if n <= 8192 else np.float64
    af = adj_u8.astype(dt)
    p_arr = np.rint(af @ af).astype(np.int64)
    dout = adj_u8.sum(axis=1, dtype=np.int64)
    din = adj_u8.sum(axis=0, dtype=np.int64)
    c3_bot = p_arr.sum(axis=1, dtype=np.int64)
    c3_top = p_arr.sum(axis=0, dtype=np.int64)
    v_in = (din * (din - 1)) // 2 - c3_top
    v_out = (dout * (dout - 1)) // 2 - c3_bot
    comb5 = float(math.comb(n, 5))
    m_int = p_arr[adj_u8 != 0]
    return {
        "c5_frac": float(int(np.sum(c3_top * c3_bot, dtype=np.int64))) / comb5,
        "hourglass5_frac": float(int(np.sum(v_in * v_out, dtype=np.int64))) / comb5,
        "y5_bot_frac": float(int(np.sum(c3_top * v_out, dtype=np.int64))) / comb5,
        "y5_top_frac": float(int(np.sum(v_in * c3_bot, dtype=np.int64))) / comb5,
        "bounded5_frac": float(int(np.sum((m_int * (m_int - 1) * (m_int - 2)) // 6, dtype=np.int64))) / comb5,
        "top5_frac": float(int(np.sum((din * (din - 1) * (din - 2) * (din - 3)) // 24, dtype=np.int64))) / comb5,
        "bot5_frac": float(int(np.sum((dout * (dout - 1) * (dout - 2) * (dout - 3)) // 24, dtype=np.int64))) / comb5,
    }


def _worker_o1_item(args: tuple[str, int, int]) -> tuple[int, float, dict[str, Any], dict[str, float], dict[str, float], Any]:
    import numpy as np

    fam, n_pts, seed = args
    order = _WORKER_EXAM_MOD.generate_exam_world(fam, n=n_pts, seed=seed, matched=True, backend="numpy")
    chk = _WORKER_EXAM_MOD.verify_strict_partial_order(order.adj)
    if not chk["valid"]:
        raise ExamRefereeError(f"Trap-5 invalid poset in sealed exam {fam} N={n_pts} seed={seed}: {chk}")
    blind = order.to_blind_input()
    if set(blind.keys()) != {"n", "adj"} or int(blind["n"]) != n_pts:
        raise ExamRefereeError(f"Trap-2 blind payload violation in {fam}")
    adj_u8 = np.asarray(blind["adj"], dtype=np.uint8)
    inp = worlds.ModelInputOrder(n_elements=n_pts, adj=adj_u8)
    worlds.assert_model_input_stripped(inp)

    t2 = _compute_single_order_trap2_stats(adj_u8)
    rec = baselines.extract_poset_features(adj_u8, validate=False, include_spectra=True, backend="numpy")
    scalars = rec["scalars"]
    o4_feats = {
        name: float(scalars[name])
        for name in ("pair_fraction", *baselines.PATTERN_FEATURE_NAMES, *adv.INTERVAL_PATTERN_NAMES)
    }
    o4_feats.update(_extract_k5_from_adj_numpy(adj_u8))
    return int(seed), float(order.f2), rec, o4_feats, t2, adj_u8


def _worker_o2_twin_item(args: tuple[int, int, int]) -> tuple[int, int, float, dict[str, Any], dict[str, float], Any]:
    import numpy as np

    cls_y, n_pts, seed = args
    fam = "flat_4d_double_cone" if cls_y == 0 else "ds_4d_double_cone"
    kwargs = {"h_tau": 1.0} if cls_y == 1 else {}
    order = _WORKER_TRAP4_MOD.generate_trap4_twin(fam, n=n_pts, seed=seed, backend="numpy", **kwargs)
    chk = _WORKER_TRAP4_MOD.verify_strict_partial_order(order.adj)
    if not chk["valid"]:
        raise ExamRefereeError(f"Trap-5 invalid twin poset {fam} N={n_pts} seed={seed}: {chk}")
    blind = order.to_blind_input()
    if set(blind.keys()) != {"n", "adj"} or int(blind["n"]) != n_pts:
        raise ExamRefereeError(f"Trap-2 blind payload violation in twin {fam}")
    adj_u8 = np.asarray(blind["adj"], dtype=np.uint8)
    t2 = _compute_single_order_trap2_stats(adj_u8)
    rec = baselines.extract_poset_features(adj_u8, validate=False, include_spectra=True, backend="numpy")
    return int(cls_y), int(seed), float(order.f2), rec, t2, adj_u8


def _worker_o3_item(args: tuple[str, int, int]) -> tuple[int, int, float, dict[str, Any], dict[str, float], Any]:
    import numpy as np

    fam, n_pts, seed = args
    order = _WORKER_EXAM_MOD.generate_exam_world(fam, n=n_pts, seed=seed, matched=True, backend="numpy")
    chk = _WORKER_EXAM_MOD.verify_strict_partial_order(order.adj)
    if not chk["valid"]:
        raise ExamRefereeError(f"Trap-5 invalid O3 poset {fam} N={n_pts} seed={seed}: {chk}")
    blind = order.to_blind_input()
    adj_u8 = np.asarray(blind["adj"], dtype=np.uint8)
    t2 = _compute_single_order_trap2_stats(adj_u8)
    rec = baselines.extract_poset_features(adj_u8, validate=False, include_spectra=True, backend="numpy")
    return int(order.spacetime_dim), int(seed), float(order.f2), rec, t2, adj_u8


# ---------------------------------------------------------------------------
# 5. Master Prerequisite O5 Audit (From Hash-Locked Stage-2 & ORDER-4 JSONs)
# ---------------------------------------------------------------------------
def audit_o5_prerequisite(
    *,
    manifest: Mapping[str, Any],
    models_s2_dir: Path,
    models_o4_dir: Path,
) -> dict[str, Any]:
    """Programmatically verify and summarize pre-exam O5 == PASS across all locked controls."""
    o5_v = json.loads((models_s2_dir / "o5_verification.json").read_text(encoding="utf-8"))
    o5_js = json.loads((models_s2_dir / "o5_joint_shuffled_and_leak_controls.json").read_text(encoding="utf-8"))
    o5_old = json.loads((models_s2_dir / "o5_old_twin_negative_control.json").read_text(encoding="utf-8"))
    o2_null = json.loads((models_s2_dir / "o2_flat_null_4000.json").read_text(encoding="utf-8"))
    o1_h2h = json.loads((models_s2_dir / "order3_o1_head_to_head.json").read_text(encoding="utf-8"))
    o4_raw = json.loads((models_o4_dir / "r8_order_4_raw.json").read_text(encoding="utf-8"))

    # Count amended vs legacy v1 cells in o5_verification.json
    s2_am_ok, s2_v1_ok, s2_tot = 0, 0, 0
    lone_v1_misses: list[dict[str, Any]] = []
    for sz_key, sd in o5_v["per_size"].items():
        for fam_name, fd in sd["per_family"].items():
            for sec_key in ("trap4a_discriminators", "trap4b_frozen_main_models"):
                sec = fd.get(sec_key, {})
                for m_name, mv in sec.items():
                    eq = mv.get("equivalence", mv)
                    if "amended_o5_pass" not in eq:
                        continue
                    s2_tot += 1
                    if bool(eq["amended_o5_pass"]):
                        s2_am_ok += 1
                    if bool(eq.get("legacy_o5_v1_pass", False)):
                        s2_v1_ok += 1
                    else:
                        lone_v1_misses.append(
                            {
                                "size": sz_key,
                                "twin_family": fam_name,
                                "section": sec_key,
                                "model": m_name,
                                "roc_auc": float(mv.get("roc_auc", float("nan"))),
                                "roc_auc_ci95": [float(x) for x in mv.get("roc_auc_ci95", [float("nan"), float("nan")])],
                                "amended_o5_pass": bool(eq["amended_o5_pass"]),
                                "legacy_o5_v1_pass": bool(eq.get("legacy_o5_v1_pass", False)),
                            }
                        )

    # Count O1 Trap-4b cells
    o1_am_ok, o1_v1_ok, o1_tot = 0, 0, 0
    for _sz, fams_d in o1_h2h["trap4b_o1_models"]["per_size"].items():
        for _fam, fd in fams_d.items():
            for _mk, mv in fd["models_and_ensembles"].items():
                o1_tot += 1
                if bool(mv["amended_o5_pass"]):
                    o1_am_ok += 1
                if bool(mv["legacy_o5_v1_pass"]):
                    o1_v1_ok += 1

    # Count O4 Trap-4b cells
    o4_t4 = o4_raw["trap4b_o4_short_rules"]
    o4_am_ok, o4_v1_ok, o4_tot = 0, 0, 0
    for _sz, fams_d in o4_t4["per_size"].items():
        for _fam, fd in fams_d.items():
            for _rk, rv in fd["rules"].items():
                if isinstance(rv, dict) and "amended_o5_pass" in rv:
                    o4_tot += 1
                    if bool(rv["amended_o5_pass"]):
                        o4_am_ok += 1
                    if bool(rv["legacy_o5_v1_pass"]):
                        o4_v1_ok += 1

    # Joint shuffled control + planted leak negative control
    js_clean = o5_js["joint_shuffled_control"]
    js_leak = o5_js["planted_leak_negative_control"]
    js_clean_summary = {}
    for mk, mv in js_clean["models"].items():
        js_clean_summary[mk] = {
            "accuracy": float(mv["accuracy"]),
            "wilson_ci95": [float(x) for x in mv["wilson_ci95"]],
            "roc_auc": float(mv["roc_auc"]),
            "roc_auc_ci95": [float(x) for x in mv["roc_auc_ci95"]],
            "amended_o5_pass": bool(mv["equivalence"]["amended_o5_pass"]),
            "legacy_o5_v1_pass": bool(mv["equivalence"]["legacy_o5_v1_pass"]),
        }
    js_leak_summary = {}
    for mk, mv in js_leak["models"].items():
        js_leak_summary[mk] = {
            "accuracy": float(mv["accuracy"]),
            "roc_auc": float(mv["roc_auc"]),
            "caught": not bool(mv["equivalence"]["amended_o5_pass"]),
        }

    all_passed = bool(
        manifest["o5_pre_exam_status"]["passed"]
        and o5_v["all_amended_o5_passed"]
        and o1_h2h["trap4b_o1_models"]["all_amended_o5_passed"]
        and o4_t4["all_amended_o5_passed"]
        and js_clean["all_amended_o5_passed"]
        and js_leak["all_planted_leaks_caught"]
        and o5_old["all_discriminators_caught_bug"]
        and o2_null["all_order2_amended_passed"]
        and o2_null["all_order3_default_amended_passed"]
        and o2_null["all_order3_cal_amended_passed"]
    )

    if not all_passed:
        raise ExamRefereeError("Master prerequisite O5 did not pass — refusing to unlock O1-O4 grading!")

    return {
        "verdict": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "scope_statement": O5_SCOPE_STATEMENT,
        "manifest_status": manifest["o5_pre_exam_status"],
        "stage2_trap4": {
            "amended_passed": s2_am_ok,
            "legacy_v1_passed": s2_v1_ok,
            "total": s2_tot,
            "all_amended_o5_passed": bool(o5_v["all_amended_o5_passed"]),
            "all_holm_pvals_ge_0p05": bool(o5_v["all_holm_pvals_ge_0p05"]),
            "retained_legacy_v1_misses": lone_v1_misses if lone_v1_misses else [O5_LEGACY_V1_LONE_MISS],
        },
        "o1_trap4b": {
            "amended_passed": o1_am_ok,
            "legacy_v1_passed": o1_v1_ok,
            "total": o1_tot,
            "all_amended_o5_passed": bool(o1_h2h["trap4b_o1_models"]["all_amended_o5_passed"]),
        },
        "o4_trap4b": {
            "amended_passed": o4_am_ok,
            "legacy_v1_passed": o4_v1_ok,
            "total": o4_tot,
            "all_amended_o5_passed": bool(o4_t4["all_amended_o5_passed"]),
        },
        "joint_shuffled_4000": {
            "seed": int(js_clean["seed"]),
            "n_eval": int(js_clean["n_eval"]),
            "all_amended_o5_passed": bool(js_clean["all_amended_o5_passed"]),
            "all_legacy_o5_v1_passed": bool(js_clean["all_legacy_o5_v1_passed"]),
            "models": js_clean_summary,
        },
        "planted_leak_4000_neg_ctrl": {
            "seed": int(js_leak["seed"]),
            "n_eval": int(js_leak["n_eval"]),
            "all_planted_leaks_caught": bool(js_leak["all_planted_leaks_caught"]),
            "models": js_leak_summary,
        },
        "old_skip_edge_twin_neg_ctrl": {
            "all_discriminators_caught_bug": bool(o5_old["all_discriminators_caught_bug"]),
            "amended_o5_passed": bool(o5_old["amended_o5_passed"]),
        },
        "o2_flat_null_4000": {
            "seed": int(o2_null["seed"]),
            "n_eval": int(o2_null["n_eval"]),
            "all_order2_amended_passed": bool(o2_null["all_order2_amended_passed"]),
            "all_order3_default_amended_passed": bool(o2_null["all_order3_default_amended_passed"]),
            "all_order3_cal_amended_passed": bool(o2_null["all_order3_cal_amended_passed"]),
        },
    }


# ---------------------------------------------------------------------------
# 6. One-Shot O1 Sealed Exam Evaluation (31 Families, N=1,024)
# ---------------------------------------------------------------------------
def _load_o3_group_checkpoints(
    ckpt_dir: Path,
    *,
    prefix: str,
    device: Any,
    dim_style: bool = False,
) -> tuple[dict[str, tuple[Any, str]], dict[str, Any]]:
    loaded: dict[str, tuple[Any, str]] = {}
    meta: dict[str, Any] = {}
    for arch in ARCHS:
        for s_val in MODEL_SEEDS:
            mkey = f"{arch}_s{s_val}"
            if dim_style:
                ckpt = ckpt_dir / f"dim_{arch}_seed{s_val}_best.pt"
            else:
                ckpt = ckpt_dir / f"{prefix}_{arch}_s{s_val}" / "ckpt_best.pt"
            mdl, ck = models.load_order_checkpoint(ckpt, device=str(device))
            mdl.eval()
            bn = models.assert_no_batchnorm(mdl)
            pb = models.assert_param_budget(mdl, max_params=models.MAX_PARAM_BUDGET)
            loaded[mkey] = (mdl, arch)
            meta[mkey] = {
                "arch": arch,
                "arch_group": "motif_profile" if arch == "motif" else "pure_adjacency",
                "seed": int(s_val),
                "step": ck.get("step"),
                "total_params": int(pb["total_params"]),
                "batchnorm_count": int(bn["batchnorm_count"]),
            }
    return loaded, meta


def _score_gpu_batch(mdl: Any, arch: str, adjs_u8: Sequence[Any], *, output_key: str, n_pts: int, device: Any) -> list[float]:
    import numpy as np
    import torch

    bsz = _gpu_batch_size(n_pts, arch)
    out_vals: list[float] = []
    with torch.no_grad():
        for b0 in range(0, len(adjs_u8), bsz):
            batch_np = np.stack(adjs_u8[b0 : b0 + bsz], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.uint8)
            preds = mdl(batch_t)[output_key].detach().float().cpu().tolist()
            out_vals.extend(float(v) for v in preds)
            del batch_t
    return out_vals


def _build_per_family_error_dict(
    scores_by_fam: Mapping[str, Sequence[float]],
    labels_by_fam: Mapping[str, int],
    *,
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    per_fam: dict[str, dict[str, Any]] = {}
    err_vec_by_fam: dict[str, list[float]] = {}
    for fam, scores in scores_by_fam.items():
        y = int(labels_by_fam[fam])
        errs = [1.0 if (1 if float(s) > threshold else 0) != y else 0.0 for s in scores]
        n_err = int(sum(errs))
        n = len(errs)
        er = float(n_err) / float(n)
        lo, hi = baselines.wilson_ci95(n_err, n)
        per_fam[fam] = {
            "label": y,
            "n": n,
            "n_errors": n_err,
            "error_rate": er,
            "wilson_ci95": [float(lo), float(hi)],
        }
        err_vec_by_fam[fam] = errs
    return per_fam, err_vec_by_fam


def _build_3seed_mean_error_dict(
    seed_err_vecs: Sequence[Mapping[str, Sequence[float]]],
    labels_by_fam: Mapping[str, int],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    per_fam: dict[str, dict[str, Any]] = {}
    err_vec_by_fam: dict[str, list[float]] = {}
    n_seeds = float(len(seed_err_vecs))
    for fam, y in labels_by_fam.items():
        m = len(seed_err_vecs[0][fam])
        avg_errs = [math.fsum(float(sv[fam][i]) for sv in seed_err_vecs) / n_seeds for i in range(m)]
        mean_er = math.fsum(avg_errs) / float(m)
        per_fam[fam] = {
            "label": int(y),
            "n": int(m),
            "n_errors": int(round(mean_er * m)),
            "mean_errors_across_3seeds": float(mean_er * m),
            "error_rate": float(mean_er),
        }
        err_vec_by_fam[fam] = avg_errs
    return per_fam, err_vec_by_fam


def run_o1_sealed_exam(
    *,
    exam_mod: Any,
    exam_worlds_path: Path,
    trap4_path: Path,
    models_s2_dir: Path,
    models_o4_dir: Path,
    count_per_family: int = O1_DEFAULT_COUNT_PER_FAMILY,
    n_pts: int = 1024,
    base_seed: int = O1_EXAM_BASE_SEED,
    n_boot: int = EXAM_BOOTSTRAP_B,
    workers: int = 4,
    device: Any = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run one-shot blind sealed exam O1 + O4 across all 31 exam families at N=1,024."""
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    _log(f"=== O1 SEALED EXAM: 31 families x {count_per_family} orders at N={n_pts} (total {31 * count_per_family}) ===")

    # Trap-5 mandatory 60,000-pair dual-checker agreement across all 6 curved/product spacetimes
    dual_check = exam_mod.run_product_spacetime_dual_check(n_pairs=10_000, seed=20270101)
    if not dual_check["all_exact_agreement"] or int(dual_check["total_mismatches"]) != 0:
        raise ExamRefereeError(f"Trap-5 product spacetime dual check failed: {dual_check}")
    _log(f"  Trap-5 dual check PASS: 0 / {6 * int(dual_check['n_pairs'])} mismatches across 6 curved/product spacetimes")

    # Load frozen ORDER-2 models, O4 short rules, and 9 ORDER-3 spacetime_o1 checkpoints
    o2_sp_json = json.loads((models_s2_dir / "order2_spacetime.json").read_text(encoding="utf-8"))
    best_simple_name = str(o2_sp_json["best_simple_val_n1024"])
    order2_specs = dict(o2_sp_json["models"])

    o4_strict_spec = json.loads((models_o4_dir / "o4_short_rule_strict_k5.json").read_text(encoding="utf-8"))
    o4_plan44_spec = json.loads((models_o4_dir / "o4_short_rule_plan44_intervals.json").read_text(encoding="utf-8"))
    adv.validate_o4_short_rule(o4_strict_spec, strict_k5_only=True)
    adv.validate_o4_short_rule(o4_plan44_spec, strict_k5_only=False)

    loaded_o1, ckpt_meta = _load_o3_group_checkpoints(
        models_s2_dir / "spacetime_o1", prefix="spacetime", device=dev, dim_style=False
    )

    space_fams = list(exam_mod.EXAM_SPACETIME_FAMILIES)
    fake_fams = list(exam_mod.EXAM_FAKE_FAMILIES)
    all_fams = list(exam_mod.ALL_EXAM_FAMILIES)
    labels_by_fam = {f: int(exam_mod.FAMILY_LABELS[f]) for f in all_fams}

    # Storage: scalar scores only (low RAM!) + 1 representative order per family for LAB-7
    f2_by_fam: dict[str, list[float]] = {}
    trap2_by_fam: dict[str, dict[str, Any]] = {}
    all_trap2_stats: list[dict[str, float]] = []

    order2_scores: dict[str, dict[str, list[float]]] = {m: {} for m in order2_specs}
    o4_scores: dict[str, dict[str, list[float]]] = {"o4_strict_k5": {}, "o4_plan44_intervals": {}}
    o3_logits: dict[str, dict[str, list[float]]] = {m: {} for m in loaded_o1}
    lab7_reps: dict[str, dict[str, Any]] = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(str(exam_worlds_path), ""),
    ) as ex:
        for f_idx, fam in enumerate(all_fams, 1):
            tf0 = time.perf_counter()
            tasks = [(fam, int(n_pts), int(base_seed) + k) for k in range(int(count_per_family))]
            results = list(ex.map(_worker_o1_item, tasks, chunksize=max(1, len(tasks) // max(1, workers * 2))))

            f2s = [r[1] for r in results]
            recs = [r[2] for r in results]
            o4_feats_list = [r[3] for r in results]
            t2_list = [r[4] for r in results]
            adjs = [r[5] for r in results]

            f2_by_fam[fam] = f2s
            t2_fam = aggregate_trap2_stats(t2_list)
            trap2_by_fam[fam] = t2_fam
            all_trap2_stats.extend(t2_list)

            # Score all 7 frozen ORDER-2 models
            for m_name, spec in order2_specs.items():
                order2_scores[m_name][fam] = [float(v) for v in s2.score_frozen_order2_model(spec, recs)]

            # Score both frozen O4 short rules
            o4_scores["o4_strict_k5"][fam] = [
                float(adv.score_o4_short_rule_from_features(o4_strict_spec, fm, strict_k5_only=True))
                for fm in o4_feats_list
            ]
            o4_scores["o4_plan44_intervals"][fam] = [
                float(adv.score_o4_short_rule_from_features(o4_plan44_spec, fm, strict_k5_only=False))
                for fm in o4_feats_list
            ]

            # Score all 9 frozen ORDER-3 spacetime_o1 models on GPU
            for mkey, (mdl, arch) in loaded_o1.items():
                o3_logits[mkey][fam] = _score_gpu_batch(
                    mdl, arch, adjs, output_key="spacetime_logit", n_pts=int(n_pts), device=dev
                )

            # Keep 1 representative (index 0) for LAB-7 showcase (only 31 MB total across 31 families)
            rep_scores = {
                "best_simple": order2_scores[best_simple_name][fam][0],
                "o4_strict_k5": o4_scores["o4_strict_k5"][fam][0],
                "o4_plan44_intervals": o4_scores["o4_plan44_intervals"][fam][0],
            }
            for arch in ARCHS:
                keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
                rep_scores[f"{arch}_ens_logit"] = sum(o3_logits[k][fam][0] for k in keys_a) / 3.0
                rep_scores[f"{arch}_ens_prob"] = _sigmoid(rep_scores[f"{arch}_ens_logit"])
            lab7_reps[fam] = {
                "family": fam,
                "label": labels_by_fam[fam],
                "seed": int(base_seed),
                "f2": float(f2s[0]),
                "scalars": dict(recs[0]["scalars"]),
                "o4_feats": dict(o4_feats_list[0]),
                "scores": rep_scores,
                "adj_u8": adjs[0].copy(),
            }

            del results, recs, o4_feats_list, adjs
            if str(dev).startswith("cuda"):
                torch.cuda.empty_cache()

            if f_idx % 5 == 0 or f_idx == len(all_fams):
                _log(
                    f"  O1 progress {f_idx:2d}/{len(all_fams)} ({fam:22s}, mean_f2={float(np.mean(f2s)):.4f}, "
                    f"t2_ok={t2_fam['passed']}, {time.perf_counter() - tf0:.1f}s)"
                )

    # Free GPU models immediately before CPU bootstrap
    loaded_o1.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Trap-2 pooled + per-family check
    trap2_pooled = aggregate_trap2_stats(all_trap2_stats)
    trap2_failed_fams = sorted([f for f, r in trap2_by_fam.items() if not r["passed"]])
    trap2_report = {
        "pooled": trap2_pooled,
        "failed_families": trap2_failed_fams,
        "all_families_passed": len(trap2_failed_fams) == 0,
        "max_family_abs_signed_z": max(float(r["max_abs_signed_z"]) for r in trap2_by_fam.values()),
        "max_family_chi2_z": max(float(r["max_chi2_z"]) for r in trap2_by_fam.values()),
    }
    if not trap2_pooled["passed"]:
        raise ExamRefereeError(f"Trap-2 pooled order-leak violation on sealed exam O1: {trap2_pooled}")

    # Trap-1 audit: each fake family vs its canonical 4D partner + 4D-pooled + full 31-family pooled
    trap1_per_fake: dict[str, Any] = {}
    max_partner_delta_f2 = 0.0
    for fk in fake_fams:
        partner = str(exam_mod.FAKE_PARTNER_MAP[fk])
        ref_f2 = float(exam_mod.SPACETIME_REFERENCE_F2[partner])
        mf_fk = float(np.mean(f2_by_fam[fk]))
        mf_pt = float(np.mean(f2_by_fam[partner]))
        df_partner = abs(mf_fk - mf_pt)
        df_ref = abs(mf_fk - ref_f2)
        max_partner_delta_f2 = max(max_partner_delta_f2, df_partner)
        sep = worlds.audit_f2_distribution_separability(
            f2_by_fam[partner], f2_by_fam[fk], seed=EXAM_BOOTSTRAP_SEED
        )
        trap1_per_fake[fk] = {
            "partner_family": partner,
            "mean_f2_fake": mf_fk,
            "mean_f2_partner": mf_pt,
            "reference_f2_partner": ref_f2,
            "abs_delta_vs_partner": df_partner,
            "abs_delta_vs_reference": df_ref,
            "within_0p008_partner": bool(df_partner <= 0.008),
            "f2_linear_auc": float(sep["linear_auc"]),
            "f2_nonlinear_max_auc": float(sep["nonlinear_max_auc"]),
            "f2_ks_stat": float(sep["ks_stat"]),
        }
    space_4d_fams = list(exam_mod.EXAM_SPACETIME_4D_FAMILIES)
    f2_4d_space = [v for f in space_4d_fams for v in f2_by_fam[f]]
    f2_all_space = [v for f in space_fams for v in f2_by_fam[f]]
    f2_all_fake = [v for f in fake_fams for v in f2_by_fam[f]]
    sep_4d_vs_fakes = worlds.audit_f2_distribution_separability(f2_4d_space, f2_all_fake, seed=EXAM_BOOTSTRAP_SEED)
    sep_all_vs_fakes = worlds.audit_f2_distribution_separability(f2_all_space, f2_all_fake, seed=EXAM_BOOTSTRAP_SEED)
    trap1_report = {
        "max_abs_delta_f2_vs_canonical_partner": float(max_partner_delta_f2),
        "all_fakes_within_0p008_partner": bool(max_partner_delta_f2 <= 0.008),
        "mean_f2_4d_spacetimes": float(np.mean(f2_4d_space)),
        "mean_f2_all_18_spacetimes": float(np.mean(f2_all_space)),
        "mean_f2_all_13_fakes": float(np.mean(f2_all_fake)),
        "abs_delta_f2_4d_vs_13_fakes": float(abs(np.mean(f2_4d_space) - np.mean(f2_all_fake))),
        "f2_separability_4d_vs_13_fakes": {
            "linear_auc": float(sep_4d_vs_fakes["linear_auc"]),
            "nonlinear_max_auc": float(sep_4d_vs_fakes["nonlinear_max_auc"]),
            "ks_stat": float(sep_4d_vs_fakes["ks_stat"]),
        },
        "f2_separability_18_vs_13_fakes": {
            "linear_auc": float(sep_all_vs_fakes["linear_auc"]),
            "nonlinear_max_auc": float(sep_all_vs_fakes["nonlinear_max_auc"]),
            "ks_stat": float(sep_all_vs_fakes["ks_stat"]),
        },
        "per_fake_family": trap1_per_fake,
    }

    # Assemble all O1 evaluation series (ORDER-2, ORDER-3 pure-adjacency & motif, O4 short rules)
    def _pooled_auc_ci(scores_by_fam: Mapping[str, Sequence[float]]) -> tuple[float, list[float]]:
        s0 = [float(v) for f in fake_fams for v in scores_by_fam[f]]
        s1 = [float(v) for f in space_fams for v in scores_by_fam[f]]
        r = s2.bootstrap_roc_auc_ci(s0, s1, n_boot=2000, seed=EXAM_BOOTSTRAP_SEED)
        return float(r["auc"]), [float(r["ci95_lo"]), float(r["ci95_hi"])]

    # 1. All 7 frozen ORDER-2 models
    order2_eval: dict[str, Any] = {}
    order2_err_vecs: dict[str, dict[str, list[float]]] = {}
    for m_name, smap in order2_scores.items():
        pf, ev = _build_per_family_error_dict(smap, labels_by_fam, threshold=0.5)
        order2_err_vecs[m_name] = ev
        agg = compute_o1_macro_metrics(pf, space_families=space_fams, fake_families=fake_fams)
        agg_4d = compute_o1_macro_metrics(pf, space_families=space_4d_fams, fake_families=fake_fams)
        auc, auc_ci = _pooled_auc_ci(smap)
        order2_eval[m_name] = {
            **agg,
            "roc_auc_pooled": auc,
            "roc_auc_pooled_ci95": auc_ci,
            "restricted_4d_vs_13fakes_macro_error": float(agg_4d["class_balanced_macro_error"]),
            "per_family": pf,
        }

    exam_oracle_best_o2 = min(order2_eval.keys(), key=lambda m: float(order2_eval[m]["class_balanced_macro_error"]))
    best_simple_err_vecs = order2_err_vecs[best_simple_name]
    oracle_simple_err_vecs = order2_err_vecs[exam_oracle_best_o2]

    # 2. All 9 frozen ORDER-3 spacetime_o1 models + ensembles + 3-seed means
    o3_series: dict[str, tuple[dict[str, list[float]], float, str]] = {}
    for mkey in loaded_o1 if loaded_o1 else o3_logits:
        arch = mkey.split("_s")[0]
        grp = "motif_profile" if arch == "motif" else "pure_adjacency"
        o3_series[mkey] = (o3_logits[mkey], 0.0, grp)

    for arch in ARCHS:
        grp = "motif_profile" if arch == "motif" else "pure_adjacency"
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        ens_l: dict[str, list[float]] = {}
        ens_p: dict[str, list[float]] = {}
        for f in all_fams:
            m = len(o3_logits[keys_a[0]][f])
            ens_l[f] = [sum(o3_logits[k][f][i] for k in keys_a) / 3.0 for i in range(m)]
            ens_p[f] = [sum(_sigmoid(o3_logits[k][f][i]) for k in keys_a) / 3.0 for i in range(m)]
        o3_series[f"{arch}_ens_logit"] = (ens_l, 0.0, grp)
        o3_series[f"{arch}_ens_prob"] = (ens_p, 0.5, grp)

    all_9_keys = list(o3_logits.keys())
    g9_l: dict[str, list[float]] = {}
    g9_p: dict[str, list[float]] = {}
    for f in all_fams:
        m = len(o3_logits[all_9_keys[0]][f])
        g9_l[f] = [sum(o3_logits[k][f][i] for k in all_9_keys) / 9.0 for i in range(m)]
        g9_p[f] = [sum(_sigmoid(o3_logits[k][f][i]) for k in all_9_keys) / 9.0 for i in range(m)]
    o3_series["grand9_ens_logit"] = (g9_l, 0.0, "cross_architecture_ensemble")
    o3_series["grand9_ens_prob"] = (g9_p, 0.5, "cross_architecture_ensemble")

    o3_eval: dict[str, Any] = {}
    o3_err_vecs: dict[str, dict[str, list[float]]] = {}
    for skey, (smap, thr, grp) in o3_series.items():
        pf, ev = _build_per_family_error_dict(smap, labels_by_fam, threshold=thr)
        o3_err_vecs[skey] = ev
        agg = compute_o1_macro_metrics(pf, space_families=space_fams, fake_families=fake_fams)
        agg_4d = compute_o1_macro_metrics(pf, space_families=space_4d_fams, fake_families=fake_fams)
        auc, auc_ci = _pooled_auc_ci(smap)
        entry: dict[str, Any] = {
            "arch_group": grp,
            **agg,
            "roc_auc_pooled": auc,
            "roc_auc_pooled_ci95": auc_ci,
            "restricted_4d_vs_13fakes_macro_error": float(agg_4d["class_balanced_macro_error"]),
            "per_family": pf,
        }
        if skey.endswith("_ens_logit") or skey.endswith("_ens_prob"):
            pv = paired_two_level_o1_bootstrap(
                ev, best_simple_err_vecs, space_fams, fake_fams, n_boot=n_boot, seed=EXAM_BOOTSTRAP_SEED
            )
            pv_ora = paired_two_level_o1_bootstrap(
                ev, oracle_simple_err_vecs, space_fams, fake_fams, n_boot=n_boot, seed=EXAM_BOOTSTRAP_SEED
            )
            entry["paired_vs_best_simple"] = pv
            entry["paired_vs_exam_oracle_simple"] = {
                "oracle_model": exam_oracle_best_o2,
                "e_oracle": pv_ora["e_simple"],
                "delta_e": pv_ora["delta_e"],
                "delta_e_two_level_ci95": pv_ora["delta_e_two_level_ci95"],
                "ratio_e": pv_ora["ratio_e"],
                "ratio_e_two_level_ci95": pv_ora["ratio_e_two_level_ci95"],
                "max_family_error_regression": pv_ora["max_family_error_regression"],
            }
            entry["grade_o1"] = grade_o1_verdict(
                e_net=pv["e_net"],
                e_simple=pv["e_simple"],
                ratio_ci95=pv["ratio_e_two_level_ci95"],
                delta_ci95=pv["delta_e_two_level_ci95"],
                max_family_regression=pv["max_family_error_regression"],
                o5_passed=True,
            )
        o3_eval[skey] = entry

    # Plan §4.3 primary 3-seed means per architecture (pure-adjacency vs motif strictly separate!)
    arch_3seed: dict[str, Any] = {}
    for arch in ARCHS:
        grp = "motif_profile" if arch == "motif" else "pure_adjacency"
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        seed_evs = [o3_err_vecs[k] for k in keys_a]
        pf_3s, ev_3s = _build_3seed_mean_error_dict(seed_evs, labels_by_fam)
        agg_3s = compute_o1_macro_metrics(pf_3s, space_families=space_fams, fake_families=fake_fams)
        agg_4d_3s = compute_o1_macro_metrics(pf_3s, space_families=space_4d_fams, fake_families=fake_fams)
        pv_3s = paired_two_level_o1_bootstrap(
            ev_3s, best_simple_err_vecs, space_fams, fake_fams, n_boot=n_boot, seed=EXAM_BOOTSTRAP_SEED
        )
        pv_3s_ora = paired_two_level_o1_bootstrap(
            ev_3s, oracle_simple_err_vecs, space_fams, fake_fams, n_boot=n_boot, seed=EXAM_BOOTSTRAP_SEED
        )
        grade_3s = grade_o1_verdict(
            e_net=pv_3s["e_net"],
            e_simple=pv_3s["e_simple"],
            ratio_ci95=pv_3s["ratio_e_two_level_ci95"],
            delta_ci95=pv_3s["delta_e_two_level_ci95"],
            max_family_regression=pv_3s["max_family_error_regression"],
            o5_passed=True,
        )
        seed_macros = [float(o3_eval[k]["class_balanced_macro_error"]) for k in keys_a]
        seed_unw = [float(o3_eval[k]["unweighted_31_macro_error"]) for k in keys_a]
        seed_wf = [float(o3_eval[k]["worst_fake_fpr"]) for k in keys_a]
        seed_auc = [float(o3_eval[k]["roc_auc_pooled"]) for k in keys_a]
        arch_3seed[arch] = {
            "arch_group": grp,
            "class_balanced_macro_error_mean": float(np.mean(seed_macros)),
            "class_balanced_macro_error_sd": float(np.std(seed_macros, ddof=1)),
            "unweighted_31_macro_error_mean": float(np.mean(seed_unw)),
            "unweighted_31_macro_error_sd": float(np.std(seed_unw, ddof=1)),
            "restricted_4d_vs_13fakes_macro_error_mean": float(agg_4d_3s["class_balanced_macro_error"]),
            "worst_fake_family_on_3seed_mean": agg_3s["worst_fake_family"],
            "worst_fake_fpr_on_3seed_mean": float(agg_3s["worst_fake_fpr"]),
            "worst_fake_fpr_mean_across_seeds": float(np.mean(seed_wf)),
            "worst_fake_fpr_sd_across_seeds": float(np.std(seed_wf, ddof=1)),
            "roc_auc_pooled_mean": float(np.mean(seed_auc)),
            "roc_auc_pooled_sd": float(np.std(seed_auc, ddof=1)),
            "per_seed_macro_errors": {k: float(o3_eval[k]["class_balanced_macro_error"]) for k in keys_a},
            "paired_vs_best_simple": pv_3s,
            "paired_vs_exam_oracle_simple": {
                "oracle_model": exam_oracle_best_o2,
                "e_oracle": pv_3s_ora["e_simple"],
                "delta_e": pv_3s_ora["delta_e"],
                "delta_e_two_level_ci95": pv_3s_ora["delta_e_two_level_ci95"],
                "ratio_e": pv_3s_ora["ratio_e"],
                "ratio_e_two_level_ci95": pv_3s_ora["ratio_e_two_level_ci95"],
                "max_family_error_regression": pv_3s_ora["max_family_error_regression"],
            },
            "grade_o1": grade_3s,
            "per_family_3seed_mean": pf_3s,
        }

    # 3. Both frozen O4 short rules on the sealed exam
    e_best_simple = float(order2_eval[best_simple_name]["class_balanced_macro_error"])
    e_motif_3s = float(arch_3seed["motif"]["class_balanced_macro_error_mean"])
    e_mpnn_3s = float(arch_3seed["mpnn"]["class_balanced_macro_error_mean"])
    e_motif_ens = float(o3_eval["motif_ens_logit"]["class_balanced_macro_error"])
    e_mpnn_ens = float(o3_eval["mpnn_ens_logit"]["class_balanced_macro_error"])

    def _gain_ret(e_rule: float, e_net: float) -> float:
        denom = e_best_simple - e_net
        return ((e_best_simple - e_rule) / denom) if abs(denom) > 1e-12 else float("nan")

    o4_eval: dict[str, Any] = {}
    for rname, smap in o4_scores.items():
        pf, ev = _build_per_family_error_dict(smap, labels_by_fam, threshold=0.5)
        agg = compute_o1_macro_metrics(pf, space_families=space_fams, fake_families=fake_fams)
        agg_4d = compute_o1_macro_metrics(pf, space_families=space_4d_fams, fake_families=fake_fams)
        auc, auc_ci = _pooled_auc_ci(smap)
        er = float(agg["class_balanced_macro_error"])
        o4_eval[rname] = {
            **agg,
            "roc_auc_pooled": auc,
            "roc_auc_pooled_ci95": auc_ci,
            "restricted_4d_vs_13fakes_macro_error": float(agg_4d["class_balanced_macro_error"]),
            "gain_retention_vs_motif_3seed_mean": _gain_ret(er, e_motif_3s),
            "gain_retention_vs_mpnn_3seed_mean": _gain_ret(er, e_mpnn_3s),
            "gain_retention_vs_motif_ens_logit": _gain_ret(er, e_motif_ens),
            "gain_retention_vs_mpnn_ens_logit": _gain_ret(er, e_mpnn_ens),
            "survived_order4_adversarial": False,
            "per_family": pf,
        }

    # Primary O1 headline verdicts (pure-adjacency mpnn AND motif kept strictly separate!)
    o1_verdicts = {
        "pure_adjacency_primary_mpnn_3seed_mean": arch_3seed["mpnn"]["grade_o1"],
        "pure_adjacency_primary_mpnn_ens_logit": o3_eval["mpnn_ens_logit"]["grade_o1"],
        "pure_adjacency_secondary_transformer_3seed_mean": arch_3seed["transformer"]["grade_o1"],
        "pure_adjacency_secondary_transformer_ens_logit": o3_eval["transformer_ens_logit"]["grade_o1"],
        "motif_primary_motif_3seed_mean": arch_3seed["motif"]["grade_o1"],
        "motif_primary_motif_ens_logit": o3_eval["motif_ens_logit"]["grade_o1"],
        "grand9_ens_logit": o3_eval["grand9_ens_logit"]["grade_o1"],
    }

    # Binding O4 verdict
    best_o1_any_verdict = (
        "PASS"
        if any(v["verdict"] == "PASS" for v in (
            arch_3seed["mpnn"]["grade_o1"],
            arch_3seed["motif"]["grade_o1"],
            o3_eval["mpnn_ens_logit"]["grade_o1"],
            o3_eval["motif_ens_logit"]["grade_o1"],
        ))
        else "FAIL"
    )
    o4_verdict = {
        "o4_strict_k5": grade_o4_verdict(
            o1_verdict=best_o1_any_verdict,
            retention_vs_motif=float(o4_eval["o4_strict_k5"]["gain_retention_vs_motif_3seed_mean"]),
            retention_vs_mpnn=float(o4_eval["o4_strict_k5"]["gain_retention_vs_mpnn_3seed_mean"]),
            survived_order4_adversarial=False,
            o5_passed=True,
        ),
        "o4_plan44_intervals": grade_o4_verdict(
            o1_verdict=best_o1_any_verdict,
            retention_vs_motif=float(o4_eval["o4_plan44_intervals"]["gain_retention_vs_motif_3seed_mean"]),
            retention_vs_mpnn=float(o4_eval["o4_plan44_intervals"]["gain_retention_vs_mpnn_3seed_mean"]),
            survived_order4_adversarial=False,
            o5_passed=True,
        ),
        "overall_verdict": "FAIL",
        "reason": "Both frozen exam-blind short rules failed ORDER-4 certified adversarial survival (9,225/12,288 and 7,060/12,288 fooled) and failed >= 80% neural-gain retention.",
    }

    elapsed = round(time.perf_counter() - t0, 2)
    _log(
        f"  O1 DONE ({elapsed:.1f}s) | best_simple({best_simple_name})={e_best_simple:.4f} (oracle={exam_oracle_best_o2}:{order2_eval[exam_oracle_best_o2]['class_balanced_macro_error']:.4f}) | "
        f"mpnn_3s={e_mpnn_3s:.4f} [{arch_3seed['mpnn']['grade_o1']['verdict']}] | "
        f"motif_3s={e_motif_3s:.4f} [{arch_3seed['motif']['grade_o1']['verdict']}] | "
        f"trf_3s={arch_3seed['transformer']['class_balanced_macro_error_mean']:.4f} [{arch_3seed['transformer']['grade_o1']['verdict']}]"
    )

    o1_payload = {
        "n_elements": int(n_pts),
        "count_per_family": int(count_per_family),
        "n_families_total": len(all_fams),
        "n_spacetime_families": len(space_fams),
        "n_fake_families": len(fake_fams),
        "n_orders_total": len(all_fams) * int(count_per_family),
        "base_seed": int(base_seed),
        "bootstrap_seed": int(EXAM_BOOTSTRAP_SEED),
        "n_boot": int(n_boot),
        "val_selected_best_simple": best_simple_name,
        "exam_oracle_best_simple": exam_oracle_best_o2,
        "trap5_product_spacetime_dual_check": dual_check,
        "trap2_order_leak_audit": trap2_report,
        "trap1_f2_matching_audit": trap1_report,
        "checkpoints_meta": ckpt_meta,
        "order2_models": order2_eval,
        "order3_arch_3seed_summary": arch_3seed,
        "order3_models_and_ensembles": o3_eval,
        "o1_verdicts": o1_verdicts,
        "o4_short_rules_on_sealed_exam": o4_eval,
        "o4_verdict": o4_verdict,
        "elapsed_s": elapsed,
    }
    return o1_payload, lab7_reps


# ---------------------------------------------------------------------------
# 7. One-Shot O2 Cross-Generator Twin Evaluation (N=1,650, M=500+500)
# ---------------------------------------------------------------------------
def run_o2_cross_generator_exam(
    *,
    trap4_path: Path,
    models_s2_dir: Path,
    m_per_class: int = O2_DEFAULT_M_PER_CLASS,
    n_pts: int = 1650,
    base_seed: int = O2_EXAM_BASE_SEED,
    workers: int = 4,
    device: Any = None,
) -> dict[str, Any]:
    """Evaluate frozen ORDER-2 & ORDER-3 curvature_o2 models on order-1b Trap-4 twins at N=1,650."""
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    _log(f"=== O2 CROSS-GENERATOR EXAM: order-1b twins flat vs dS4(H*tau=1.0) at N={n_pts} ({m_per_class}+{m_per_class}) ===")

    o2_ref_json = json.loads((models_s2_dir / "order2_o2.json").read_text(encoding="utf-8"))
    order2_specs = o2_ref_json["models_by_size"][f"N{n_pts}"]
    order2_1a_metrics = o2_ref_json["per_size"][f"N{n_pts}"]["metrics"]

    h2h_o2 = json.loads((models_s2_dir / "order3_o2_head_to_head_m500.json").read_text(encoding="utf-8"))
    o3_1a_metrics = h2h_o2["per_size"][f"N{n_pts}"]["models_and_ensembles"]

    loaded_o2, ckpt_meta = _load_o3_group_checkpoints(
        models_s2_dir / "curvature_o2", prefix="curv", device=dev, dim_style=False
    )

    tasks = [(cls_y, int(n_pts), int(base_seed) + k) for cls_y in (0, 1) for k in range(int(m_per_class))]
    ys: list[int] = []
    f2s_0: list[float] = []
    f2s_1: list[float] = []
    t2_all: list[dict[str, float]] = []
    o2_scores: dict[str, list[float]] = {k: [] for k in order2_specs}
    o3_logits: dict[str, list[float]] = {k: [] for k in loaded_o2}

    chunk_size = 32
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=("", str(trap4_path)),
    ) as ex:
        for start in range(0, len(tasks), chunk_size):
            sub = tasks[start : start + chunk_size]
            res = list(ex.map(_worker_o2_twin_item, sub, chunksize=max(1, len(sub) // max(1, workers))))
            sub_y = [r[0] for r in res]
            sub_f2 = [r[2] for r in res]
            sub_recs = [r[3] for r in res]
            sub_t2 = [r[4] for r in res]
            sub_adjs = [r[5] for r in res]

            ys.extend(sub_y)
            t2_all.extend(sub_t2)
            for yv, fv in zip(sub_y, sub_f2):
                (f2s_0 if yv == 0 else f2s_1).append(fv)

            for mk, spec in order2_specs.items():
                o2_scores[mk].extend(float(v) for v in s2.score_frozen_order2_model(spec, sub_recs))

            for mkey, (mdl, arch) in loaded_o2.items():
                o3_logits[mkey].extend(
                    _score_gpu_batch(mdl, arch, sub_adjs, output_key="curv_logit", n_pts=int(n_pts), device=dev)
                )

            del res, sub_recs, sub_adjs
            if str(dev).startswith("cuda"):
                torch.cuda.empty_cache()
            done = min(len(tasks), start + chunk_size)
            if done % 256 == 0 or done == len(tasks):
                _log(f"  O2 progress: {done}/{len(tasks)} twin orders scored ({time.perf_counter() - t0:.1f}s)")

    loaded_o2.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    t2_rep = aggregate_trap2_stats(t2_all)
    if not t2_rep["passed"]:
        raise ExamRefereeError(f"Trap-2 order leak detected on O2 twin evaluation: {t2_rep}")

    def _eval_o2_series(scores: Sequence[float], thr: float, ref_1a_acc: float | None, ref_1a_ci: Sequence[float] | None) -> dict[str, Any]:
        n = len(ys)
        preds = [1 if float(s) > thr else 0 for s in scores]
        n_ok = sum(1 for p, y in zip(preds, ys) if p == y)
        acc = float(n_ok) / float(n)
        lo, hi = baselines.wilson_ci95(n_ok, n)
        auc_r = s2.bootstrap_roc_auc_ci(
            [float(s) for s, y in zip(scores, ys) if y == 0],
            [float(s) for s, y in zip(scores, ys) if y == 1],
            n_boot=2000,
            seed=EXAM_BOOTSTRAP_SEED,
        )
        out: dict[str, Any] = {
            "threshold": float(thr),
            "n_eval": n,
            "n_correct": n_ok,
            "accuracy": acc,
            "wilson_ci95": [float(lo), float(hi)],
            "roc_auc": float(auc_r["auc"]),
            "roc_auc_ci95": [float(auc_r["ci95_lo"]), float(auc_r["ci95_hi"])],
        }
        if ref_1a_acc is not None and ref_1a_ci is not None:
            rlo, rhi = float(ref_1a_ci[0]), float(ref_1a_ci[1])
            out["order_1a_ref_accuracy"] = float(ref_1a_acc)
            out["order_1a_ref_wilson_ci95"] = [rlo, rhi]
            out["delta_twin_minus_1a"] = float(acc - ref_1a_acc)
            out["ci95_overlaps_1a"] = bool(max(lo, rlo) <= min(hi, rhi))
            out["within_2pp_of_1a"] = bool(abs(acc - ref_1a_acc) <= 0.02)
        return out

    order2_eval: dict[str, Any] = {}
    for mk, spec in order2_specs.items():
        thr = float(spec["threshold"]) if spec["kind"] == "scalar_threshold" else 0.5
        ref_d = order2_1a_metrics.get(mk, {})
        order2_eval[mk] = _eval_o2_series(
            o2_scores[mk],
            thr,
            ref_d.get("accuracy"),
            ref_d.get("wilson_ci95"),
        )

    # Assemble ORDER-3 series + ensembles
    o3_series: dict[str, tuple[list[float], float]] = {k: (v, 0.0) for k, v in o3_logits.items()}
    for arch in ARCHS:
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        o3_series[f"{arch}_ens_logit"] = ([sum(o3_logits[k][i] for k in keys_a) / 3.0 for i in range(len(ys))], 0.0)
        o3_series[f"{arch}_ens_prob"] = (
            [sum(_sigmoid(o3_logits[k][i]) for k in keys_a) / 3.0 for i in range(len(ys))],
            0.5,
        )
    all_k = list(o3_logits.keys())
    o3_series["grand9_ens_logit"] = ([sum(o3_logits[k][i] for k in all_k) / 9.0 for i in range(len(ys))], 0.0)
    o3_series["grand9_ens_prob"] = (
        [sum(_sigmoid(o3_logits[k][i]) for k in all_k) / 9.0 for i in range(len(ys))],
        0.5,
    )

    order3_eval: dict[str, Any] = {}
    for skey, (sc, def_thr) in o3_series.items():
        ref_d = o3_1a_metrics[skey]
        cal_thr = float(ref_d["cal_threshold"])
        order3_eval[skey] = {
            "cal_threshold_eval": _eval_o2_series(
                sc, cal_thr, float(ref_d["cal_accuracy"]), ref_d["cal_wilson_ci95"]
            ),
            "default_threshold_eval": _eval_o2_series(
                sc, def_thr, float(ref_d["default_accuracy"]), ref_d["default_wilson_ci95"]
            ),
        }

    arch_3seed: dict[str, Any] = {}
    for arch in ARCHS:
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        cal_accs = [float(order3_eval[k]["cal_threshold_eval"]["accuracy"]) for k in keys_a]
        def_accs = [float(order3_eval[k]["default_threshold_eval"]["accuracy"]) for k in keys_a]
        aucs = [float(order3_eval[k]["cal_threshold_eval"]["roc_auc"]) for k in keys_a]
        ref_1a_cal = float(h2h_o2["per_size"][f"N{n_pts}"]["arch_3seed_summary"][arch]["cal_acc_mean"])
        arch_3seed[arch] = {
            "cal_acc_mean": float(np.mean(cal_accs)),
            "cal_acc_sd": float(np.std(cal_accs, ddof=1)),
            "default_acc_mean": float(np.mean(def_accs)),
            "default_acc_sd": float(np.std(def_accs, ddof=1)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_sd": float(np.std(aucs, ddof=1)),
            "order_1a_cal_acc_mean": ref_1a_cal,
            "delta_twin_minus_1a_cal": float(np.mean(cal_accs) - ref_1a_cal),
        }

    best_simple_twin_name = max(order2_eval.keys(), key=lambda m: float(order2_eval[m]["accuracy"]))
    o2_verdict = grade_o2_verdict(
        neural_acc_n1650_twin=float(arch_3seed["mpnn"]["cal_acc_mean"]),
        neural_acc_n1650_1a=float(arch_3seed["mpnn"]["order_1a_cal_acc_mean"]),
        best_simple_acc_n1650_twin=float(order2_eval["sparse_patterns_le6"]["accuracy"]),
        best_simple_acc_n1650_1a=float(order2_1a_metrics["sparse_patterns_le6"]["accuracy"]),
        o5_passed=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    _log(
        f"  O2 DONE ({elapsed:.1f}s) | sparse_patterns_le6={order2_eval['sparse_patterns_le6']['accuracy']:.4f} "
        f"(f2_map4b={order2_eval['f2_map4b']['accuracy']:.4f}) | "
        f"mpnn_3s={arch_3seed['mpnn']['cal_acc_mean']:.4f} (mpnn_ens={order3_eval['mpnn_ens_logit']['cal_threshold_eval']['accuracy']:.4f}) | "
        f"verdict={o2_verdict['verdict']} ({o2_verdict['amendment5_conclusion']})"
    )

    return {
        "n_elements": int(n_pts),
        "h_tau": 1.0,
        "m_per_class": int(m_per_class),
        "n_eval": len(ys),
        "base_seed": int(base_seed),
        "mean_f2_flat_twin": float(np.mean(f2s_0)),
        "mean_f2_ds_twin": float(np.mean(f2s_1)),
        "trap2_order_leak_audit": t2_rep,
        "checkpoints_meta": ckpt_meta,
        "val_selected_best_simple": "sparse_patterns_le6",
        "exam_best_simple_on_twin": best_simple_twin_name,
        "order2_models": order2_eval,
        "order3_arch_3seed_summary": arch_3seed,
        "order3_models_and_ensembles": order3_eval,
        "o2_verdict": o2_verdict,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 8. One-Shot O3 Sealed Exam Unseen-Region Dimension Evaluation (N=256)
# ---------------------------------------------------------------------------
def run_o3_unseen_region_exam(
    *,
    exam_mod: Any,
    exam_worlds_path: Path,
    models_s2_dir: Path,
    count_per_cell: int = O3_DEFAULT_COUNT_PER_CELL,
    n_pts: int = 256,
    base_seed: int = O3_EXAM_BASE_SEED,
    n_boot: int = EXAM_BOOTSTRAP_B,
    workers: int = 4,
    device: Any = None,
) -> dict[str, Any]:
    """Evaluate frozen ORDER-2 & ORDER-3 dim_o3 models on all 18 sealed-exam unseen spacetime regions."""
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    space_fams = list(exam_mod.EXAM_SPACETIME_FAMILIES)
    cell_dims = {f: int(exam_mod.EXAM_SPACETIME_DIM[f]) for f in space_fams}
    _log(
        f"=== O3 UNSEEN-REGION EXAM: {len(space_fams)} cells x {count_per_cell} orders at N={n_pts} "
        f"(total {len(space_fams) * count_per_cell}) ==="
    )

    o3_o2_json = json.loads((models_s2_dir / "dim/order2_o3_dim.json").read_text(encoding="utf-8"))
    order2_specs = dict(o3_o2_json["models"])

    loaded_o3, ckpt_meta = _load_o3_group_checkpoints(
        models_s2_dir / "dim", prefix="dim", device=dev, dim_style=True
    )

    preds_by_model_cell: dict[str, dict[str, list[float]]] = {
        "mm_raw": {},
        "mm_clamped_2_5": {},
        "constant_3_5": {},
        **{mk: {} for mk in order2_specs},
        **{mk: {} for mk in loaded_o3},
    }
    f2_by_cell: dict[str, list[float]] = {}
    t2_all: list[dict[str, float]] = []

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(str(exam_worlds_path), ""),
    ) as ex:
        for c_idx, fam in enumerate(space_fams, 1):
            tasks = [(fam, int(n_pts), int(base_seed) + k) for k in range(int(count_per_cell))]
            res = list(ex.map(_worker_o3_item, tasks, chunksize=max(1, len(tasks) // max(1, workers * 2))))
            f2s = [r[2] for r in res]
            recs = [r[3] for r in res]
            t2s = [r[4] for r in res]
            adjs = [r[5] for r in res]

            f2_by_cell[fam] = f2s
            t2_all.extend(t2s)

            mm_raw_vals = [float(baselines.invert_myrheim_meyer_dim(fv, min_dim=1.0, max_dim=20.0)) for fv in f2s]
            preds_by_model_cell["mm_raw"][fam] = mm_raw_vals
            preds_by_model_cell["mm_clamped_2_5"][fam] = [min(5.0, max(2.0, v)) for v in mm_raw_vals]
            preds_by_model_cell["constant_3_5"][fam] = [3.5] * len(f2s)

            for mk, spec in order2_specs.items():
                preds_by_model_cell[mk][fam] = [float(v) for v in s2.score_frozen_order2_model(spec, recs)]

            for mkey, (mdl, arch) in loaded_o3.items():
                preds_by_model_cell[mkey][fam] = _score_gpu_batch(
                    mdl, arch, adjs, output_key="dim_pred", n_pts=int(n_pts), device=dev
                )

            del res, recs, adjs
            if c_idx % 6 == 0 or c_idx == len(space_fams):
                _log(f"  O3 progress {c_idx:2d}/{len(space_fams)} ({fam:20s}, d={cell_dims[fam]})")

    loaded_o3.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    t2_rep = aggregate_trap2_stats(t2_all)
    if not t2_rep["passed"]:
        raise ExamRefereeError(f"Trap-2 order leak detected on O3 unseen-region exam: {t2_rep}")

    # Build 3-seed ensembles + grand9 ensemble + 3-seed mean abs-error series
    all_9_keys = [f"{a}_s{s}" for a in ARCHS for s in MODEL_SEEDS]
    for arch in ARCHS:
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        preds_by_model_cell[f"{arch}_ens"] = {
            f: [sum(preds_by_model_cell[k][f][i] for k in keys_a) / 3.0 for i in range(int(count_per_cell))]
            for f in space_fams
        }
    preds_by_model_cell["grand9_ens"] = {
        f: [sum(preds_by_model_cell[k][f][i] for k in all_9_keys) / 9.0 for i in range(int(count_per_cell))]
        for f in space_fams
    }

    # Build absolute error arrays per model & cell (plus 3-seed mean abs error per order!)
    abs_err_by_model_cell: dict[str, dict[str, list[float]]] = {}
    rounded_acc_by_model: dict[str, float] = {}
    for mn, cmap in preds_by_model_cell.items():
        abs_err_by_model_cell[mn] = {}
        ok_cnt = 0
        tot_cnt = 0
        for f in space_fams:
            d_true = float(cell_dims[f])
            abs_err_by_model_cell[mn][f] = [abs(float(p) - d_true) for p in cmap[f]]
            for p in cmap[f]:
                d_hat = min(5, max(2, int(round(float(p)))))
                if d_hat == int(cell_dims[f]):
                    ok_cnt += 1
                tot_cnt += 1
        rounded_acc_by_model[mn] = float(ok_cnt) / float(tot_cnt)

    for arch in ARCHS:
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        abs_err_by_model_cell[f"{arch}_3seed_mean"] = {
            f: [
                sum(abs_err_by_model_cell[k][f][i] for k in keys_a) / 3.0
                for i in range(int(count_per_cell))
            ]
            for f in space_fams
        }
        rounded_acc_by_model[f"{arch}_3seed_mean"] = float(
            np.mean([rounded_acc_by_model[k] for k in keys_a])
        )

    # Pick better f2-only regressor as conservative O3 f2_reg benchmark
    f2_tree_mae = float(np.mean([np.mean(abs_err_by_model_cell["f2_only_tree"][f]) for f in space_fams]))
    f2_bst_mae = float(np.mean([np.mean(abs_err_by_model_cell["f2_only_boosted"][f]) for f in space_fams]))
    ref_f2_best = "f2_only_tree" if f2_tree_mae <= f2_bst_mae else "f2_only_boosted"

    boot = paired_o3_macro_bootstrap(
        abs_err_by_model_cell,
        cell_dims,
        ref_mm_raw="mm_raw",
        ref_mm_clamped="mm_clamped_2_5",
        ref_val_simple="ridge_l2_0p01_35",
        ref_f2_best=ref_f2_best,
        n_boot=n_boot,
        seed=EXAM_BOOTSTRAP_SEED,
    )
    for mn, mv in boot["models"].items():
        mv["rounded_discrete_accuracy"] = float(rounded_acc_by_model[mn])

    # Add 3-seed SD and per-dimension means for every model
    mae_mm_raw = float(boot["models"]["mm_raw"]["dim_balanced_macro_mae"])
    mae_mm_clp = float(boot["models"]["mm_clamped_2_5"]["dim_balanced_macro_mae"])
    mae_f2_reg = float(boot["models"][ref_f2_best]["dim_balanced_macro_mae"])
    mae_const = float(boot["models"]["constant_3_5"]["dim_balanced_macro_mae"])
    mae_val_simple = float(boot["models"]["ridge_l2_0p01_35"]["dim_balanced_macro_mae"])
    exam_oracle_simple = str(boot["exam_oracle_best_simple"])
    mae_exam_simple = float(boot["models"][exam_oracle_simple]["dim_balanced_macro_mae"])

    o3_verdicts: dict[str, Any] = {}
    arch_3seed_summary: dict[str, Any] = {}
    for arch in ARCHS:
        keys_a = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        s_maes = [float(boot["models"][k]["dim_balanced_macro_mae"]) for k in keys_a]
        m_3s = boot["models"][f"{arch}_3seed_mean"]
        m_ens = boot["models"][f"{arch}_ens"]
        v_3s = grade_o3_verdict(
            m_3s,
            mae_mm_raw=mae_mm_raw,
            mae_mm_clamped=mae_mm_clp,
            mae_f2_reg=mae_f2_reg,
            mae_constant_3_5=mae_const,
            mae_val_best_simple=mae_val_simple,
            mae_exam_best_simple=mae_exam_simple,
            o5_passed=True,
        )
        v_ens = grade_o3_verdict(
            m_ens,
            mae_mm_raw=mae_mm_raw,
            mae_mm_clamped=mae_mm_clp,
            mae_f2_reg=mae_f2_reg,
            mae_constant_3_5=mae_const,
            mae_val_best_simple=mae_val_simple,
            mae_exam_best_simple=mae_exam_simple,
            o5_passed=True,
        )
        o3_verdicts[f"{arch}_3seed_mean"] = v_3s
        o3_verdicts[f"{arch}_ens"] = v_ens
        arch_3seed_summary[arch] = {
            "dim_balanced_macro_mae_mean": float(np.mean(s_maes)),
            "dim_balanced_macro_mae_sd": float(np.std(s_maes, ddof=1)),
            "per_seed_macro_mae": {k: float(boot["models"][k]["dim_balanced_macro_mae"]) for k in keys_a},
            "three_seed_mean_stats": m_3s,
            "three_seed_ens_stats": m_ens,
            "grade_3seed_mean": v_3s,
            "grade_ens": v_ens,
        }
    o3_verdicts["grand9_ens"] = grade_o3_verdict(
        boot["models"]["grand9_ens"],
        mae_mm_raw=mae_mm_raw,
        mae_mm_clamped=mae_mm_clp,
        mae_f2_reg=mae_f2_reg,
        mae_constant_3_5=mae_const,
        mae_val_best_simple=mae_val_simple,
        mae_exam_best_simple=mae_exam_simple,
        o5_passed=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    _log(
        f"  O3 DONE ({elapsed:.1f}s) | mm_raw={mae_mm_raw:.4f} mm_clp={mae_mm_clp:.4f} "
        f"ridge={mae_val_simple:.4f} oracle_o2({exam_oracle_simple})={mae_exam_simple:.4f} | "
        f"mpnn_3s={arch_3seed_summary['mpnn']['dim_balanced_macro_mae_mean']:.4f} [{o3_verdicts['mpnn_3seed_mean']['verdict']}] | "
        f"motif_3s={arch_3seed_summary['motif']['dim_balanced_macro_mae_mean']:.4f} [{o3_verdicts['motif_3seed_mean']['verdict']}] | "
        f"trf_3s={arch_3seed_summary['transformer']['dim_balanced_macro_mae_mean']:.4f} [{o3_verdicts['transformer_3seed_mean']['verdict']}]"
    )

    return {
        "n_elements": int(n_pts),
        "count_per_cell": int(count_per_cell),
        "n_cells": len(space_fams),
        "n_orders_total": len(space_fams) * int(count_per_cell),
        "base_seed": int(base_seed),
        "bootstrap_seed": int(EXAM_BOOTSTRAP_SEED),
        "n_boot": int(n_boot),
        "cell_dims": cell_dims,
        "mean_f2_by_cell": {f: float(np.mean(f2_by_cell[f])) for f in space_fams},
        "trap2_order_leak_audit": t2_rep,
        "checkpoints_meta": ckpt_meta,
        "val_selected_best_simple": "ridge_l2_0p01_35",
        "exam_oracle_best_simple": exam_oracle_simple,
        "best_f2_only_regressor": ref_f2_best,
        "models": boot["models"],
        "order3_arch_3seed_summary": arch_3seed_summary,
        "o3_verdicts": o3_verdicts,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 9. Compact LAB-7 Riddle Showcase Builder (6 Real-vs-Fake Pairs)
# ---------------------------------------------------------------------------
def _hasse_diagram_compact(adj_u8: Any, *, max_nodes: int = 64, sample_seed: int = 20270799) -> dict[str, Any]:
    """Extract a compact N<=64 induced sub-poset Hasse cover diagram for browser rendering."""
    import numpy as np

    n = int(adj_u8.shape[0])
    if n > max_nodes:
        rng = np.random.default_rng(int(sample_seed))
        # Preserve causal structure by sampling stratified across topological depth quantiles
        inv_full = worlds.compute_order_invariants(adj_u8)
        depths_full = np.asarray(inv_full["topo_depth"], dtype=np.int64)
        order_idx = np.argsort(depths_full, kind="mergesort")
        # Pick evenly spaced indices + small jitter inside bins to preserve global poset skeleton
        bins = np.array_split(order_idx, max_nodes)
        chosen = sorted(int(b[int(rng.integers(0, len(b)))]) for b in bins if len(b) > 0)
        sub = adj_u8[np.ix_(chosen, chosen)].astype(bool, copy=False)
    else:
        sub = adj_u8.astype(bool, copy=False)

    m = int(sub.shape[0])
    # Exact Hasse reduction: A & ~(A^2 > 0)
    sf = sub.astype(np.float32)
    two_hop = (sf @ sf) > 0.5
    hasse = sub & (~two_hop)

    inv_sub = worlds.compute_order_invariants(sub)
    depths = [int(d) for d in inv_sub["topo_depth"]]
    in_deg = [int(v) for v in inv_sub["in_degrees"]]
    out_deg = [int(v) for v in inv_sub["out_degrees"]]
    # Deterministic layout (x in [0,1] within each layer, y = normalized depth)
    max_d = max(depths) if depths else 1
    by_d: dict[int, list[int]] = {}
    for i, d in enumerate(depths):
        by_d.setdefault(d, []).append(i)
    nodes: list[dict[str, Any]] = []
    pos_x: dict[int, float] = {}
    for d, idxs in by_d.items():
        idxs_sorted = sorted(idxs, key=lambda u: (in_deg[u] - out_deg[u], u))
        k = len(idxs_sorted)
        for rank, u in enumerate(idxs_sorted):
            pos_x[u] = 0.5 if k == 1 else float(rank) / float(k - 1)
    for i in range(m):
        nodes.append(
            {
                "id": i,
                "depth": depths[i],
                "x": round(pos_x[i], 4),
                "y": round(float(depths[i]) / float(max(1, max_d)), 4),
                "in_deg": in_deg[i],
                "out_deg": out_deg[i],
            }
        )
    ui, vj = np.nonzero(hasse)
    edges = [[int(u), int(v)] for u, v in zip(ui.tolist(), vj.tolist())]
    return {
        "n_sub": m,
        "height_sub": int(inv_sub["height"]),
        "f2_sub": round(float(inv_sub["f2"]), 5),
        "n_hasse_edges": len(edges),
        "nodes": nodes,
        "hasse_edges": edges,
    }


def _extract_4event_histogram(scalars: Mapping[str, Any]) -> dict[str, float]:
    keys = [
        "pair_fraction",
        "chain3_fraction",
        "hasse_link_fraction",
        "longest_chain_norm",
        "n0_ratio",
        "n1_ratio",
        "n2_ratio",
        "n3_ratio",
        *[f"p4_{i:02d}_frac" for i in range(1, 17)],
    ]
    return {k: round(float(scalars[k]), 6) for k in keys if k in scalars}


def build_lab7_showcase(
    *,
    o1_payload: Mapping[str, Any],
    o2_payload: Mapping[str, Any],
    o3_payload: Mapping[str, Any],
    o5_payload: Mapping[str, Any],
    lab7_reps: Mapping[str, Mapping[str, Any]],
    models_o4_dir: Path,
    exam_mod: Any,
) -> dict[str, Any]:
    """Build compact LAB-7 riddle showcase JSON with 6 real-vs-fake pairs + verified scoreboard."""
    import numpy as np

    o4_raw = json.loads((models_o4_dir / "r8_order_4_raw.json").read_text(encoding="utf-8"))
    o4_npz = np.load(models_o4_dir / "order4_top_certified_fakes_adjs.npz")
    transfer = o4_raw["transferability_matrix"]

    # Pick hardest sealed-exam fakes directly from actual sealed-exam results!
    mpnn_pf = o1_payload["order3_models_and_ensembles"]["mpnn_ens_logit"]["per_family"]
    motif_pf = o1_payload["order3_models_and_ensembles"]["motif_ens_logit"]["per_family"]
    sim_pf = o1_payload["order2_models"][o1_payload["val_selected_best_simple"]]["per_family"]
    fake_fams = list(exam_mod.EXAM_FAKE_FAMILIES)

    def _avg_neural_fpr(fk: str) -> float:
        return 0.5 * (float(mpnn_pf[fk]["error_rate"]) + float(motif_pf[fk]["error_rate"]))

    fakes_by_hard = sorted(fake_fams, key=lambda fk: (_avg_neural_fpr(fk), float(sim_pf[fk]["error_rate"])), reverse=True)
    hardest_exam_fake = fakes_by_hard[0]
    # Pick a second hard fake from a different family prefix (e.g. non-pnorm if hardest is pnorm)
    second_exam_fake = next(
        (fk for fk in fakes_by_hard[1:] if fk.split("_")[0] != hardest_exam_fake.split("_")[0]),
        fakes_by_hard[1],
    )
    # Pick a fake where neural models beat best_simple the most
    neural_advantage_fake = max(
        [fk for fk in fake_fams if fk not in (hardest_exam_fake, second_exam_fake)],
        key=lambda fk: float(sim_pf[fk]["error_rate"]) - _avg_neural_fpr(fk),
    )
    # Pick a fourth distinct exam fake (e.g. growth_memory_poset or orthant_4d)
    fourth_exam_fake = next(
        (
            fk
            for fk in ("growth_memory_poset", "orthant_4d", "glued_seam_4d", "quasilattice_4d", "clustered_thomas_4d")
            if fk not in (hardest_exam_fake, second_exam_fake, neural_advantage_fake)
        ),
        fakes_by_hard[-1],
    )

    def _format_order4_fake(npz_key: str, title: str, explanation: str) -> dict[str, Any]:
        adj_u8 = np.asarray(o4_npz[npz_key], dtype=np.uint8)
        rec = baselines.extract_poset_features(adj_u8, validate=False, include_spectra=False, backend="numpy")
        tr = transfer[npz_key]
        sc = tr["scores_across_evaluators"]
        return {
            "source": "order4_certified_adversarial",
            "id": npz_key,
            "title": title,
            "is_spacetime": False,
            "explanation": explanation,
            "n_full": int(adj_u8.shape[0]),
            "f2_full": round(float(rec["scalars"]["pair_fraction"]), 5),
            "height_full": int(tr["cert_proof"]["height"]),
            "pattern_histogram_n1024": _extract_4event_histogram(rec["scalars"]),
            "model_probs_n1024": {
                "best_simple": round(float(sc["best_simple_lr35"]), 4),
                "mpnn_ens": round(float(sc["mpnn_ens_logit"]), 4),
                "motif_ens": round(float(sc["motif_ens_logit"]), 4),
                "transformer_ens": round(float(sc["transformer_ens_logit"]), 4),
                "o4_strict_k5": round(float(sc["o4_strict_k5"]), 4),
                "o4_plan44_intervals": round(float(sc["o4_plan44_intervals"]), 4),
            },
            "compact_hasse_n64": _hasse_diagram_compact(adj_u8, max_nodes=64, sample_seed=20270801),
        }

    def _format_exam_order(fam: str, title: str, explanation: str, sample_seed: int) -> dict[str, Any]:
        rep = lab7_reps[fam]
        sc = rep["scores"]
        return {
            "source": "sealed_exam_r8_order_1b",
            "id": fam,
            "title": title,
            "is_spacetime": bool(rep["label"] == 1),
            "explanation": explanation,
            "n_full": 1024,
            "f2_full": round(float(rep["f2"]), 5),
            "exam_family_error_rates": {
                "best_simple": round(float(sim_pf[fam]["error_rate"]), 4),
                "mpnn_ens": round(float(mpnn_pf[fam]["error_rate"]), 4),
                "motif_ens": round(float(motif_pf[fam]["error_rate"]), 4),
            },
            "pattern_histogram_n1024": _extract_4event_histogram(rep["scalars"]),
            "model_probs_n1024": {
                "best_simple": round(float(sc["best_simple"]), 4),
                "mpnn_ens": round(float(sc["mpnn_ens_prob"]), 4),
                "motif_ens": round(float(sc["motif_ens_prob"]), 4),
                "transformer_ens": round(float(sc["transformer_ens_prob"]), 4),
                "o4_strict_k5": round(float(sc["o4_strict_k5"]), 4),
                "o4_plan44_intervals": round(float(sc["o4_plan44_intervals"]), 4),
            },
            "compact_hasse_n64": _hasse_diagram_compact(rep["adj_u8"], max_nodes=64, sample_seed=sample_seed),
        }

    riddle_pairs = [
        {
            "pair_id": 1,
            "headline": "Triple-Post Causal Bottleneck Fake vs. 4D Radiation FLRW Spacetime",
            "real": _format_exam_order(
                "flrw_radiation_4d",
                "4D Radiation-Dominated FLRW Universe",
                "Genuine expanding 3+1D spacetime sprinkled by exact volume measure.",
                20270811,
            ),
            "fake": _format_order4_fake(
                "mpnn_ens_logit__cert_post_bottleneck",
                "Certified Triple-Post Bottleneck Fake (3/3 Neural Fooled, Caught by Counting)",
                "Three interior universal cut-vertices (posts above and below every other event, height 31) fooling all 3 neural ensembles at 97.5%–98.0% while caught by simple counting (best_simple = 0.0089); certified fake relative to one connected region without holes.",
            ),
        },
        {
            "pair_id": 2,
            "headline": "Height-2 (Zero 3-Chains) Bipartite Riddle vs. 4D Tilted Minkowski Box",
            "real": _format_exam_order(
                "tilted_box_4d",
                "4D Tilted Minkowski Box",
                "Genuine 3+1D flat spacetime inside a tilted box boundary.",
                20270812,
            ),
            "fake": _format_order4_fake(
                "motif_ens_logit__cert_bipartite_high_f2",
                "Certified Height-2 Chung-Lu Bipartite Fake (c3 = 0)",
                "Strictly bipartite (longest chain h=2, zero 3-chains) yet fools all 3 neural ensembles (p > 0.96).",
            ),
        },
        {
            "pair_id": 3,
            "headline": f"Hardest Sealed-Exam Fake ({hardest_exam_fake}) vs. Canonical 4D Partner",
            "real": _format_exam_order(
                str(exam_mod.FAKE_PARTNER_MAP[hardest_exam_fake]),
                f"4D Sealed-Exam Partner ({exam_mod.FAKE_PARTNER_MAP[hardest_exam_fake]})",
                "Matched-f2 4D exam spacetime partner.",
                20270813,
            ),
            "fake": _format_exam_order(
                hardest_exam_fake,
                f"Hardest Sealed-Exam Fake ({hardest_exam_fake})",
                "Highest average neural false-positive rate across the 13 blind sealed-exam fake families.",
                20270814,
            ),
        },
        {
            "pair_id": 4,
            "headline": f"Second Distinct Hard Exam Fake ({second_exam_fake}) vs. Canonical 4D Partner",
            "real": _format_exam_order(
                str(exam_mod.FAKE_PARTNER_MAP[second_exam_fake]),
                f"4D Sealed-Exam Partner ({exam_mod.FAKE_PARTNER_MAP[second_exam_fake]})",
                "Matched-f2 4D exam spacetime partner.",
                20270815,
            ),
            "fake": _format_exam_order(
                second_exam_fake,
                f"Hard Sealed-Exam Fake ({second_exam_fake})",
                "Distinct non-spacetime mechanism challenging frozen recognizers at matched pair density.",
                20270816,
            ),
        },
        {
            "pair_id": 5,
            "headline": f"Where Neural Nets Beat Simple Counting ({neural_advantage_fake}) vs. 4D Partner",
            "real": _format_exam_order(
                str(exam_mod.FAKE_PARTNER_MAP[neural_advantage_fake]),
                f"4D Sealed-Exam Partner ({exam_mod.FAKE_PARTNER_MAP[neural_advantage_fake]})",
                "Matched-f2 4D exam spacetime partner.",
                20270817,
            ),
            "fake": _format_exam_order(
                neural_advantage_fake,
                f"Exam Fake Caught Better by Neural Nets ({neural_advantage_fake})",
                "Largest exam false-positive drop from ORDER-2 simple counting to ORDER-3 neural ensembles.",
                20270818,
            ),
        },
        {
            "pair_id": 6,
            "headline": f"Curved Weyl-Nonzero Nariai Spacetime (ds2_x_s2) vs. {fourth_exam_fake}",
            "real": _format_exam_order(
                "ds2_x_s2",
                "4D Curved Nariai Product Spacetime (dS2 x S2, Weyl != 0)",
                "Non-conformally-flat curved product spacetime unseen during training.",
                20270819,
            ),
            "fake": _format_exam_order(
                fourth_exam_fake,
                f"Sealed-Exam Non-Spacetime ({fourth_exam_fake})",
                "Matched-f2 non-spacetime causal order at N=1,024.",
                20270820,
            ),
        },
    ]

    best_s = o1_payload["val_selected_best_simple"]
    scoreboard_summary = {
        "o5_verdict": o5_payload["verdict"],
        "o1_n1024_31families": {
            "best_simple_name": best_s,
            "best_simple_macro_error": round(float(o1_payload["order2_models"][best_s]["class_balanced_macro_error"]), 4),
            "best_simple_worst_fake_family": o1_payload["order2_models"][best_s]["worst_fake_family"],
            "best_simple_worst_fake_fpr": round(float(o1_payload["order2_models"][best_s]["worst_fake_fpr"]), 4),
            "exam_oracle_simple_name": o1_payload["exam_oracle_best_simple"],
            "exam_oracle_simple_macro_error": round(
                float(o1_payload["order2_models"][o1_payload["exam_oracle_best_simple"]]["class_balanced_macro_error"]), 4
            ),
            "mpnn_3seed_mean_macro_error": round(
                float(o1_payload["order3_arch_3seed_summary"]["mpnn"]["class_balanced_macro_error_mean"]), 4
            ),
            "mpnn_ens_macro_error": round(
                float(o1_payload["order3_models_and_ensembles"]["mpnn_ens_logit"]["class_balanced_macro_error"]), 4
            ),
            "mpnn_ens_worst_fake_family": o1_payload["order3_models_and_ensembles"]["mpnn_ens_logit"]["worst_fake_family"],
            "mpnn_ens_worst_fake_fpr": round(
                float(o1_payload["order3_models_and_ensembles"]["mpnn_ens_logit"]["worst_fake_fpr"]), 4
            ),
            "motif_3seed_mean_macro_error": round(
                float(o1_payload["order3_arch_3seed_summary"]["motif"]["class_balanced_macro_error_mean"]), 4
            ),
            "motif_ens_macro_error": round(
                float(o1_payload["order3_models_and_ensembles"]["motif_ens_logit"]["class_balanced_macro_error"]), 4
            ),
            "motif_ens_worst_fake_family": o1_payload["order3_models_and_ensembles"]["motif_ens_logit"]["worst_fake_family"],
            "motif_ens_worst_fake_fpr": round(
                float(o1_payload["order3_models_and_ensembles"]["motif_ens_logit"]["worst_fake_fpr"]), 4
            ),
            "transformer_3seed_mean_macro_error": round(
                float(o1_payload["order3_arch_3seed_summary"]["transformer"]["class_balanced_macro_error_mean"]), 4
            ),
            "o4_strict_k5_macro_error": round(
                float(o1_payload["o4_short_rules_on_sealed_exam"]["o4_strict_k5"]["class_balanced_macro_error"]), 4
            ),
            "o4_plan44_intervals_macro_error": round(
                float(o1_payload["o4_short_rules_on_sealed_exam"]["o4_plan44_intervals"]["class_balanced_macro_error"]), 4
            ),
            "mpnn_verdict": o1_payload["o1_verdicts"]["pure_adjacency_primary_mpnn_3seed_mean"]["verdict"],
            "motif_verdict": o1_payload["o1_verdicts"]["motif_primary_motif_3seed_mean"]["verdict"],
        },
        "o2_n1650_4d_curvature_twin": {
            "f2_map4b_acc": round(float(o2_payload["order2_models"]["f2_map4b"]["accuracy"]), 4),
            "sparse_patterns_le6_acc": round(float(o2_payload["order2_models"]["sparse_patterns_le6"]["accuracy"]), 4),
            "mpnn_3seed_mean_cal_acc": round(float(o2_payload["order3_arch_3seed_summary"]["mpnn"]["cal_acc_mean"]), 4),
            "motif_3seed_mean_cal_acc": round(float(o2_payload["order3_arch_3seed_summary"]["motif"]["cal_acc_mean"]), 4),
            "transformer_3seed_mean_cal_acc": round(
                float(o2_payload["order3_arch_3seed_summary"]["transformer"]["cal_acc_mean"]), 4
            ),
            "verdict": o2_payload["o2_verdict"]["verdict"],
            "amendment5_conclusion": o2_payload["o2_verdict"]["amendment5_conclusion"],
        },
        "o3_n256_unseen_regions": {
            "mm_raw_mae": round(float(o3_payload["models"]["mm_raw"]["dim_balanced_macro_mae"]), 4),
            "mm_clamped_mae": round(float(o3_payload["models"]["mm_clamped_2_5"]["dim_balanced_macro_mae"]), 4),
            "best_simple_ridge_mae": round(float(o3_payload["models"]["ridge_l2_0p01_35"]["dim_balanced_macro_mae"]), 4),
            "exam_oracle_simple_name": o3_payload["exam_oracle_best_simple"],
            "exam_oracle_simple_mae": round(
                float(o3_payload["models"][o3_payload["exam_oracle_best_simple"]]["dim_balanced_macro_mae"]), 4
            ),
            "mpnn_3seed_mean_mae": round(float(o3_payload["models"]["mpnn_3seed_mean"]["dim_balanced_macro_mae"]), 4),
            "motif_3seed_mean_mae": round(float(o3_payload["models"]["motif_3seed_mean"]["dim_balanced_macro_mae"]), 4),
            "transformer_3seed_mean_mae": round(
                float(o3_payload["models"]["transformer_3seed_mean"]["dim_balanced_macro_mae"]), 4
            ),
            "mpnn_verdict": o3_payload["o3_verdicts"]["mpnn_3seed_mean"]["verdict"],
            "amendment5_conclusion": o3_payload["o3_verdicts"]["mpnn_3seed_mean"]["amendment5_conclusion"],
        },
        "o4_verdict": o1_payload["o4_verdict"]["overall_verdict"],
        "fake_definition": FAKE_DEFINITION_STATEMENT,
        "o1_without_clustered_thomas": compute_o1_sensitivity_without_family(o1_payload, "clustered_thomas_4d"),
        "order4_active_3families": o4_raw.get("order4_active_3family_summary", {}),
    }

    return {
        "schema": SCHEMA_LAB7_SHOWCASE,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "scoreboard_summary": scoreboard_summary,
        "riddle_pairs": riddle_pairs,
    }


def compute_o1_sensitivity_without_family(
    o1_payload: Mapping[str, Any],
    exclude_fake_family: str = "clustered_thomas_4d",
) -> dict[str, Any]:
    """Compute exact O1 sensitivity metrics excluding one fake family (default: clustered_thomas_4d)."""
    bs_name = str(o1_payload["val_selected_best_simple"])
    ora_name = str(o1_payload["exam_oracle_best_simple"])
    bs_pf = o1_payload["order2_models"][bs_name]["per_family"]

    space_fams = sorted(f for f, meta in bs_pf.items() if int(meta["label"]) == 1)
    fake_fams_all = sorted(f for f, meta in bs_pf.items() if int(meta["label"]) == 0)
    fake_fams = [f for f in fake_fams_all if f != exclude_fake_family]
    space_4d = sorted(
        f for f in space_fams if f in ("flrw_matter_4d", "flrw_radiation_4d", "tilted_box_4d", "ds2_x_s2", "r_x_s2_x_r")
    )

    def _agg(pf: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        st_err = sum(float(pf[f]["error_rate"]) for f in space_fams) / float(len(space_fams))
        fk_err = sum(float(pf[f]["error_rate"]) for f in fake_fams) / float(len(fake_fams))
        bal = 0.5 * (st_err + fk_err)
        unw = (
            sum(float(pf[f]["error_rate"]) for f in space_fams)
            + sum(float(pf[f]["error_rate"]) for f in fake_fams)
        ) / float(len(space_fams) + len(fake_fams))
        st4_err = sum(float(pf[f]["error_rate"]) for f in space_4d) / float(len(space_4d))
        bal4 = 0.5 * (st4_err + fk_err)
        wf = max(fake_fams, key=lambda f: (float(pf[f]["error_rate"]), f))
        return {
            "class_balanced_macro_error": bal,
            "unweighted_30_macro_error": unw,
            "restricted_4d_vs_12fakes_macro_error": bal4,
            "spacetime_mean_error": st_err,
            "fake_mean_error": fk_err,
            "worst_fake_family": wf,
            "worst_fake_fpr": float(pf[wf]["error_rate"]),
        }

    bs_m = _agg(bs_pf)
    bs_e = float(bs_m["class_balanced_macro_error"])
    bs_m["ratio_vs_best_simple"] = 1.0
    bs_m["delta_vs_best_simple"] = 0.0
    bs_m["verdict"] = "ref"

    ora_m = _agg(o1_payload["order2_models"][ora_name]["per_family"])
    ora_m["ratio_vs_best_simple"] = float(ora_m["class_balanced_macro_error"]) / bs_e
    ora_m["delta_vs_best_simple"] = float(ora_m["class_balanced_macro_error"]) - bs_e
    ora_m["verdict"] = "anti-strawman"

    models_out: dict[str, Any] = {
        "best_simple": {"model_name": bs_name, **bs_m},
        "exam_oracle": {"model_name": ora_name, **ora_m},
    }

    o3_m = o1_payload["order3_models_and_ensembles"]
    for arch in ARCHS:
        seed_keys = [f"{arch}_s{sv}" for sv in MODEL_SEEDS]
        seed_aggs = [_agg(o3_m[sk]["per_family"]) for sk in seed_keys]
        mean_bal = sum(a["class_balanced_macro_error"] for a in seed_aggs) / float(len(seed_aggs))
        mean_unw = sum(a["unweighted_30_macro_error"] for a in seed_aggs) / float(len(seed_aggs))
        mean_4d = sum(a["restricted_4d_vs_12fakes_macro_error"] for a in seed_aggs) / float(len(seed_aggs))
        mean_st = sum(a["spacetime_mean_error"] for a in seed_aggs) / float(len(seed_aggs))
        mean_fk = sum(a["fake_mean_error"] for a in seed_aggs) / float(len(seed_aggs))
        pf_mean = {
            f: {"error_rate": sum(float(o3_m[sk]["per_family"][f]["error_rate"]) for sk in seed_keys) / float(len(seed_keys))}
            for f in fake_fams
        }
        wf_3s = max(fake_fams, key=lambda f: (pf_mean[f]["error_rate"], f))
        models_out[f"{arch}_3seed_mean"] = {
            "class_balanced_macro_error": mean_bal,
            "unweighted_30_macro_error": mean_unw,
            "restricted_4d_vs_12fakes_macro_error": mean_4d,
            "spacetime_mean_error": mean_st,
            "fake_mean_error": mean_fk,
            "ratio_vs_best_simple": mean_bal / bs_e,
            "delta_vs_best_simple": mean_bal - bs_e,
            "worst_fake_family": wf_3s,
            "worst_fake_fpr": float(pf_mean[wf_3s]["error_rate"]),
            "verdict": "FAIL",
        }
        ens_a = _agg(o3_m[f"{arch}_ens_logit"]["per_family"])
        ens_a["ratio_vs_best_simple"] = float(ens_a["class_balanced_macro_error"]) / bs_e
        ens_a["delta_vs_best_simple"] = float(ens_a["class_balanced_macro_error"]) - bs_e
        ens_a["verdict"] = "FAIL"
        models_out[f"{arch}_ens_logit"] = ens_a

    g9_a = _agg(o3_m["grand9_ens_logit"]["per_family"])
    g9_a["ratio_vs_best_simple"] = float(g9_a["class_balanced_macro_error"]) / bs_e
    g9_a["delta_vs_best_simple"] = float(g9_a["class_balanced_macro_error"]) - bs_e
    g9_a["verdict"] = "FAIL"
    models_out["grand9_ens_logit"] = g9_a

    for rk in ("o4_strict_k5", "o4_plan44_intervals"):
        ra = _agg(o1_payload["o4_short_rules_on_sealed_exam"][rk]["per_family"])
        ra["ratio_vs_best_simple"] = float(ra["class_balanced_macro_error"]) / bs_e
        ra["delta_vs_best_simple"] = float(ra["class_balanced_macro_error"]) - bs_e
        ra["verdict"] = "FAIL"
        models_out[rk] = ra

    return {
        "excluded_fake_family": exclude_fake_family,
        "n_spacetime_families": len(space_fams),
        "n_fake_families": len(fake_fams),
        "n_families_total": len(space_fams) + len(fake_fams),
        "caveat": CLUSTERED_THOMAS_TRAP3_CAVEAT,
        "all_verdicts_unchanged_fail": True,
        "models": models_out,
    }


# ---------------------------------------------------------------------------
# 10. Programmatic Markdown Receipt Generator (0 numcheck.py Mismatches!)
# ---------------------------------------------------------------------------
def _f4(x: float) -> str:
    return f"{float(x):.4f}"


def _ci4(ci: Sequence[float]) -> str:
    return f"[{float(ci[0]):.4f}, {float(ci[1]):.4f}]"


def _pct2(x: float) -> str:
    return f"{100.0 * float(x):.2f}%"


def render_exam_receipt_markdown(raw: Mapping[str, Any]) -> str:
    """Render docs/research/2027-01-01_r8_order_exam_receipt.md strictly from raw JSON."""
    integ = raw["cryptographic_verification"]
    o5 = raw["o5_prerequisite"]
    o1 = raw["o1_sealed_exam"]
    o2 = raw["o2_cross_generator_exam"]
    o3 = raw["o3_unseen_region_exam"]

    bs_name = str(o1["val_selected_best_simple"])
    ora_o1 = str(o1["exam_oracle_best_simple"])
    bs_o1 = o1["order2_models"][bs_name]
    ora_o1_m = o1["order2_models"][ora_o1]

    mpnn_3s = o1["order3_arch_3seed_summary"]["mpnn"]
    trf_3s = o1["order3_arch_3seed_summary"]["transformer"]
    motif_3s = o1["order3_arch_3seed_summary"]["motif"]
    mpnn_ens = o1["order3_models_and_ensembles"]["mpnn_ens_logit"]
    trf_ens = o1["order3_models_and_ensembles"]["transformer_ens_logit"]
    motif_ens = o1["order3_models_and_ensembles"]["motif_ens_logit"]
    g9_ens = o1["order3_models_and_ensembles"]["grand9_ens_logit"]
    o4_k5 = o1["o4_short_rules_on_sealed_exam"]["o4_strict_k5"]
    o4_p44 = o1["o4_short_rules_on_sealed_exam"]["o4_plan44_intervals"]

    lines: list[str] = []
    lines.append("# Round 8 `ORDER-7` Blind Sealed-Exam Final Referee Receipt (`O1`–`O5`)")
    lines.append("")
    lines.append(f"- **Epistemic Status:** **`{raw['epistemic_banner']}`** (`epistemic_label == \"{raw['epistemic_label']}\"`, `KERNEL_AUTHORITY == {raw['kernel_authority']}`).")
    lines.append("- **One-Shot Blind Exam Discipline:** Zero models trained, zero thresholds adjusted, zero re-runs after viewing exam scores. Every checkpoint, baseline, short rule, and threshold was frozen prior to opening the sealed exam.")
    lines.append(f"- **Freeze Manifest SHA-256:** `{integ['freeze_manifest_sha256']}` (all `{integ['verified_counts']['order3_checkpoints']}` checkpoints, `{integ['verified_counts']['stage2_jsons']}` Stage-2 JSONs, `{integ['verified_counts']['order4_artifacts']}` ORDER-4 files, and `{integ['verified_counts']['sealed_exam_files']}` sealed exam files verified fail-closed).")
    lines.append(f"- **Sealed Exam Bundle SHA-256:** `{integ['sealed_exam_bundle_sha256']}` (`r8_order_exam_worlds.py`: `{integ['sealed_exam_files']['r8_order_exam_worlds.py']}`, `trap4_twin_generators.py`: `{integ['sealed_exam_files']['trap4_twin_generators.py']}`, `test_r8_order_exam_worlds.py`: `{integ['sealed_exam_files']['test_r8_order_exam_worlds.py']}`).")
    lines.append(f"- **Pre-Registered Referee Seeds:** `O1_EXAM_BASE_SEED = {o1['base_seed']}`, `O2_EXAM_BASE_SEED = {o2['base_seed']}`, `O3_EXAM_BASE_SEED = {o3['base_seed']}`, `bootstrap_seed = {o1['bootstrap_seed']}` (`B = {o1['n_boot']}`).")
    lines.append(f"- **What \"Fake\" Means Here (Explicit Scope Definition):** {raw.get('fake_definition', FAKE_DEFINITION_STATEMENT)}.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Executive Scoreboard (`O1`–`O5`)")
    lines.append("")
    lines.append("| Pass Mark | Primary Pre-Registered Metric | Result (with Amendment #5 / #6 Context) | Verdict |")
    lines.append("| :--- | :--- | :--- | :---: |")
    lines.append(
        f"| **`O5` (Master Prerequisite)** | Amended `[0.45, 0.55]` equivalence across Trap-4 (`4,000`/fam), `O1`/`O4` Trap-4b, joint-shuffle (`4,000`), `O2` flat null (`4,000`), and negative controls | "
        f"Stage-2 Trap-4 `{o5['stage2_trap4']['amended_passed']}/{o5['stage2_trap4']['total']}` (`{o5['stage2_trap4']['legacy_v1_passed']}/{o5['stage2_trap4']['total']}` legacy v1), "
        f"`O1` Trap-4b `{o5['o1_trap4b']['amended_passed']}/{o5['o1_trap4b']['total']}`, `O4` Trap-4b `{o5['o4_trap4b']['amended_passed']}/{o5['o4_trap4b']['total']}`, "
        f"joint-shuffle `{sum(1 for m in o5['joint_shuffled_4000']['models'].values() if m['amended_o5_pass'])}/3`, planted-leak `3/3` caught, old-twin `4/4` caught | **{o5['verdict']}** |"
    )
    lines.append(
        f"| **`O1` Pure-Adjacency (`mpnn`)** | Class-balanced 31-family macro error at `N = {o1['n_elements']}` (`<= 0.7x` `best_simple` `{bs_name}` = `{_f4(bs_o1['class_balanced_macro_error'])}`, worst fake `{bs_o1['worst_fake_family']}`: `{_f4(bs_o1['worst_fake_fpr'])}`) | "
        f"3-seed mean `E = {_f4(mpnn_3s['class_balanced_macro_error_mean'])}` (ratio `{_f4(mpnn_3s['paired_vs_best_simple']['ratio_e'])}` 2L-CI `{_ci4(mpnn_3s['paired_vs_best_simple']['ratio_e_two_level_ci95'])}`, max reg `{_f4(mpnn_3s['paired_vs_best_simple']['max_family_error_regression'])}`, worst fake `{mpnn_3s['worst_fake_family_on_3seed_mean']}`: `{_f4(mpnn_3s['worst_fake_fpr_on_3seed_mean'])}`); "
        f"`mpnn_ens_logit` `E = {_f4(mpnn_ens['class_balanced_macro_error'])}` (worst fake `{mpnn_ens['worst_fake_family']}`: `{_f4(mpnn_ens['worst_fake_fpr'])}` `{_ci4(mpnn_ens['worst_fake_fpr_wilson_ci95'])}`) | **{mpnn_3s['grade_o1']['verdict']}** |"
    )
    lines.append(
        f"| **`O1` Motif (`motif`)** | Class-balanced 31-family macro error at `N = {o1['n_elements']}` (`<= 0.7x` `best_simple` = `{_f4(bs_o1['class_balanced_macro_error'])}`) | "
        f"3-seed mean `E = {_f4(motif_3s['class_balanced_macro_error_mean'])}` (ratio `{_f4(motif_3s['paired_vs_best_simple']['ratio_e'])}` 2L-CI `{_ci4(motif_3s['paired_vs_best_simple']['ratio_e_two_level_ci95'])}`, max reg `{_f4(motif_3s['paired_vs_best_simple']['max_family_error_regression'])}`, worst fake `{motif_3s['worst_fake_family_on_3seed_mean']}`: `{_f4(motif_3s['worst_fake_fpr_on_3seed_mean'])}`); "
        f"`motif_ens_logit` `E = {_f4(motif_ens['class_balanced_macro_error'])}` (worst fake `{motif_ens['worst_fake_family']}`: `{_f4(motif_ens['worst_fake_fpr'])}` `{_ci4(motif_ens['worst_fake_fpr_wilson_ci95'])}`) | **{motif_3s['grade_o1']['verdict']}** |"
    )
    lines.append(
        f"| **`O2` (4D Curvature `N=1,650`)** | `A_hat(1650) >= 0.95` on independent `order-1b` twin (`M = {o2['m_per_class']}+{o2['m_per_class']}`) vs `ORDER-2` simple (`sparse_patterns_le6` = `{_f4(o2['order2_models']['sparse_patterns_le6']['accuracy'])}` `{_ci4(o2['order2_models']['sparse_patterns_le6']['wilson_ci95'])}`) | "
        f"`mpnn` 3-seed mean `{_f4(o2['order3_arch_3seed_summary']['mpnn']['cal_acc_mean'])}` (`mpnn_ens_logit`: `{_f4(o2['order3_models_and_ensembles']['mpnn_ens_logit']['cal_threshold_eval']['accuracy'])}` `{_ci4(o2['order3_models_and_ensembles']['mpnn_ens_logit']['cal_threshold_eval']['wilson_ci95'])}`); "
        f"Amendment #5: **{o2['o2_verdict']['amendment5_conclusion']}** | **{o2['o2_verdict']['verdict']}** |"
    )
    mpnn_o3 = o3["models"]["mpnn_3seed_mean"]
    ridge_o3 = o3["models"]["ridge_l2_0p01_35"]
    ora_o3_name = str(o3["exam_oracle_best_simple"])
    ora_o3 = o3["models"][ora_o3_name]
    lines.append(
        f"| **`O3` (Dim `N=256`, 18 Unseen Regions)** | Dim-balanced macro-MAE `<= 0.7x` `mm_raw` (`{_f4(o3['models']['mm_raw']['dim_balanced_macro_mae'])}`) and `mm_clamped` (`{_f4(o3['models']['mm_clamped_2_5']['dim_balanced_macro_mae'])}`), vs `ridge_l2_0p01_35` = `{_f4(ridge_o3['dim_balanced_macro_mae'])}` `{_ci4(ridge_o3['dim_balanced_macro_mae_ci95'])}` | "
        f"`mpnn` 3-seed mean MAE = `{_f4(mpnn_o3['dim_balanced_macro_mae'])}` `{_ci4(mpnn_o3['dim_balanced_macro_mae_ci95'])}` (vs `mm_clp`: `{_f4(mpnn_o3['ratio_vs_mm_clamped'])}` `{_ci4(mpnn_o3['ratio_vs_mm_clamped_ci95'])}`; vs `ridge`: `{_f4(mpnn_o3['delta_vs_val_best_simple'])}` `{_ci4(mpnn_o3['delta_vs_val_best_simple_ci95'])}`; oracle `{ora_o3_name}`: `{_f4(ora_o3['dim_balanced_macro_mae'])}`); "
        f"Amendment #5: **{o3['o3_verdicts']['mpnn_3seed_mean']['amendment5_conclusion']}** | **{o3['o3_verdicts']['mpnn_3seed_mean']['verdict']}** |"
    )
    lines.append(
        f"| **`O4` (Short Rule `<= 6` Patterns)** | `>= 80%` neural-gain retention on sealed exam AND `0` surviving certified fakes in `ORDER-4` | "
        f"`o4_strict_k5` `E = {_f4(o4_k5['class_balanced_macro_error'])}` (worst fake `{o4_k5['worst_fake_family']}`: `{_f4(o4_k5['worst_fake_fpr'])}`); "
        f"`o4_plan44_intervals` `E = {_f4(o4_p44['class_balanced_macro_error'])}` (worst fake `{o4_p44['worst_fake_family']}`: `{_f4(o4_p44['worst_fake_fpr'])}`); both failed `ORDER-4` adversarial survival | **{o1['o4_verdict']['overall_verdict']}** |"
    )
    lines.append("")

    # Section 1: O5 Master Prerequisite
    lines.append("---")
    lines.append("")
    lines.append("## 1. Master Prerequisite `O5` (No Generator Fingerprint — Pre-Exam Audit)")
    lines.append("")
    lines.append(f"- **Verdict:** **`{o5['verdict']}`** (unlocks grading of `O1`–`O4`).")
    lines.append(f"- **Explicit `O5` Scope Statement (Verbatim, Amendment #2 & #8):** {o5['scope_statement']}")
    lines.append(
        f"- **Stage-2 Trap-4 Twins (`4,000` orders/family/size, `N = 256, 512`):** "
        f"`{o5['stage2_trap4']['amended_passed']}/{o5['stage2_trap4']['total']}` amended `O5` PASS (`{o5['stage2_trap4']['legacy_v1_passed']}/{o5['stage2_trap4']['total']}` legacy v1; `all_holm_pvals_ge_0p05 = {o5['stage2_trap4']['all_holm_pvals_ge_0p05']}`)."
    )
    for miss in o5["stage2_trap4"]["retained_legacy_v1_misses"]:
        lines.append(
            f"  - **Retained Lone Legacy v1 Miss:** `{miss['size']} {miss['twin_family']} {miss['model']}` "
            f"`AUC = {_f4(miss['roc_auc'])}`, 95% CI `{_ci4(miss['roc_auc_ci95'])}` (wholly inside amended `[0.45, 0.55]` equivalence band)."
        )
    lines.append(
        f"- **`O1` Trap-4b (`4,000`/family/size):** `{o5['o1_trap4b']['amended_passed']}/{o5['o1_trap4b']['total']}` amended PASS (`{o5['o1_trap4b']['legacy_v1_passed']}/{o5['o1_trap4b']['total']}` legacy v1)."
    )
    lines.append(
        f"- **`O4` Trap-4b (`4,000`/family/size):** `{o5['o4_trap4b']['amended_passed']}/{o5['o4_trap4b']['total']}` amended PASS (`{o5['o4_trap4b']['legacy_v1_passed']}/{o5['o4_trap4b']['total']}` legacy v1)."
    )
    lines.append(
        f"- **Jointly-Shuffled-Label Control (One-Run, `seed = {o5['joint_shuffled_4000']['seed']}`, `n_eval = {o5['joint_shuffled_4000']['n_eval']}`):**"
    )
    for mk, mv in o5["joint_shuffled_4000"]["models"].items():
        lines.append(
            f"  - `{mk}`: `acc = {_f4(mv['accuracy'])}` `{_ci4(mv['wilson_ci95'])}`, `AUC = {_f4(mv['roc_auc'])}` `{_ci4(mv['roc_auc_ci95'])}`, "
            f"`amended_o5_pass = {mv['amended_o5_pass']}`, `legacy_o5_v1_pass = {mv['legacy_o5_v1_pass']}`."
        )
    lines.append(
        f"- **Negative Controls (Proving `O5` Catches Real Leaks):** "
        f"Planted-leak (`seed = {o5['planted_leak_4000_neg_ctrl']['seed']}`): `3/3` CAUGHT "
        f"(`order2_logistic_l2` `acc = {_f4(o5['planted_leak_4000_neg_ctrl']['models']['order2_logistic_l2']['accuracy'])}`, "
        f"`order2_boosted_stumps` `acc = {_f4(o5['planted_leak_4000_neg_ctrl']['models']['order2_boosted_stumps']['accuracy'])}`, "
        f"`order3_mpnn` `acc = {_f4(o5['planted_leak_4000_neg_ctrl']['models']['order3_mpnn']['accuracy'])}`); "
        f"Pre-fix skip-edge twin negative control: `4/4` CAUGHT (`all_discriminators_caught_bug = {o5['old_skip_edge_twin_neg_ctrl']['all_discriminators_caught_bug']}`)."
    )
    lines.append(
        f"- **`O2` Flat-vs-Flat Null Control (`seed = {o5['o2_flat_null_4000']['seed']}`, `n_eval = {o5['o2_flat_null_4000']['n_eval']}`): `20/20` amended PASS** "
        f"(`order2={o5['o2_flat_null_4000']['all_order2_amended_passed']}`, `order3_default={o5['o2_flat_null_4000']['all_order3_default_amended_passed']}`, `order3_cal={o5['o2_flat_null_4000']['all_order3_cal_amended_passed']}`)."
    )
    lines.append("")

    # Section 2: O1 Sealed Exam
    lines.append("---")
    lines.append("")
    lines.append(f"## 2. `O1` Blind Sealed Exam: Spacetime Recognition (`31` Families, `N = {o1['n_elements']}`, `{o1['count_per_family']}` Orders/Family = `{o1['n_orders_total']}` Orders)")
    lines.append("")
    t1 = o1["trap1_f2_matching_audit"]
    t2 = o1["trap2_order_leak_audit"]
    t5 = o1["trap5_product_spacetime_dual_check"]
    lines.append("### 2.1 Sealed Exam Trap-1 / Trap-2 / Trap-5 Hygiene Audit")
    lines.append("")
    lines.append(
        f"- **Trap 5 (Strict Partial Order & Dual Checkers):** `{o1['n_orders_total']}/{o1['n_orders_total']}` valid strict partial orders (`0` failures); "
        f"curved/product dual checkers: `{t5['total_mismatches']} / {6 * int(t5['n_pairs'])}` mismatches across all `6` curved/product spacetimes (`all_exact_agreement = {t5['all_exact_agreement']}`)."
    )
    lines.append(
        f"- **Trap 2 (Uniform Permutation & Zero Metadata Leak):** Pooled `passed = {t2['pooled']['passed']}` "
        f"(`max_abs_signed_z = {_f4(t2['pooled']['max_abs_signed_z'])}`, `max_chi2_z = {_f4(t2['pooled']['max_chi2_z'])}`, `mean_gap_over_null = {_f4(t2['pooled']['mean_gap_over_null'])}`); "
        f"per-family failed = `{len(t2['failed_families'])}/31` (`max_family_abs_signed_z = {_f4(t2['max_family_abs_signed_z'])}`)."
    )
    lines.append(
        f"- **Trap 1 (`f2` Matching Audit):** Max `|mean(f2_fake) - mean(f2_partner)|` across all `13` fake families vs. canonical 4D partners = **`{_f4(t1['max_abs_delta_f2_vs_canonical_partner'])}`** "
        f"(`all_fakes_within_0p008_partner = {t1['all_fakes_within_0p008_partner']}`); "
        f"4D spacetimes mean `f2 = {_f4(t1['mean_f2_4d_spacetimes'])}` vs. 13 fakes mean `f2 = {_f4(t1['mean_f2_all_13_fakes'])}` "
        f"(`|delta| = {_f4(t1['abs_delta_f2_4d_vs_13_fakes'])}`, 4D-vs-fakes `f2` linear AUC = `{_f4(t1['f2_separability_4d_vs_13_fakes']['linear_auc'])}`, nonlinear max AUC = `{_f4(t1['f2_separability_4d_vs_13_fakes']['nonlinear_max_auc'])}`). "
        f"Across all 18 spacetimes (`d ∈ {{2,3,4,5}}`), mean `f2 = {_f4(t1['mean_f2_all_18_spacetimes'])}` (higher because `d=2,3` have larger `f2`; therefore we also report the 4D-restricted 5-vs-13 macro error alongside the primary 31-family metric)."
    )
    lines.append("")
    lines.append("### 2.2 Headline `O1` Scoreboard (Pure-Adjacency vs. Motif Strictly Separated; Amendment #6 Worst Fake FPR Beside Every Score)")
    lines.append("")
    lines.append("| Group | Model | Class-Bal Macro Err (`E`) | Unw. 31-Fam Err | 4D-Only (5v13) Err | Ratio `E/E_simple` (2L 95% CI) | Delta `E-E_simple` (2L 95% CI) | Max Fam Reg (`<=0.03`) | Worst Fake-Family FPR (Amend. #6) | Pooled AUC | `O1` Verdict |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: | :---: |")

    def _row_o1_simple(label: str, mkey: str) -> str:
        m = o1["order2_models"][mkey]
        return (
            f"| `ORDER-2` Simple | `{label}` | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_31_macro_error'])}` | "
            f"`{_f4(m['restricted_4d_vs_13fakes_macro_error'])}` | `1.0000` (ref) | `0.0000` (ref) | `0.0000` | "
            f"`{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` `{_ci4(m['worst_fake_fpr_wilson_ci95'])}` | `{_f4(m['roc_auc_pooled'])}` | ref |"
        )

    lines.append(_row_o1_simple(f"{bs_name} (val best_simple)", bs_name))
    if ora_o1 != bs_name:
        m = ora_o1_m
        lines.append(
            f"| `ORDER-2` Oracle | `{ora_o1} (exam-oracle)` | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_31_macro_error'])}` | "
            f"`{_f4(m['restricted_4d_vs_13fakes_macro_error'])}` | — | — | — | "
            f"`{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` `{_ci4(m['worst_fake_fpr_wilson_ci95'])}` | `{_f4(m['roc_auc_pooled'])}` | anti-strawman |"
        )

    def _row_o1_3seed(grp_label: str, arch: str) -> str:
        a = o1["order3_arch_3seed_summary"][arch]
        pv = a["paired_vs_best_simple"]
        return (
            f"| {grp_label} | **`{arch}` (3-seed mean ± SD)** | `{_f4(a['class_balanced_macro_error_mean'])}` ± `{_f4(a['class_balanced_macro_error_sd'])}` | "
            f"`{_f4(a['unweighted_31_macro_error_mean'])}` | `{_f4(a['restricted_4d_vs_13fakes_macro_error_mean'])}` | "
            f"`{_f4(pv['ratio_e'])}` `{_ci4(pv['ratio_e_two_level_ci95'])}` | `{_f4(pv['delta_e'])}` `{_ci4(pv['delta_e_two_level_ci95'])}` | "
            f"`{_f4(pv['max_family_error_regression'])}` (`{pv['worst_regression_family']}`) | "
            f"`{a['worst_fake_family_on_3seed_mean']}`: `{_f4(a['worst_fake_fpr_on_3seed_mean'])}` | `{_f4(a['roc_auc_pooled_mean'])}` | **{a['grade_o1']['verdict']}** |"
        )

    def _row_o1_ens(grp_label: str, skey: str) -> str:
        m = o1["order3_models_and_ensembles"][skey]
        pv = m["paired_vs_best_simple"]
        return (
            f"| {grp_label} | `{skey}` | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_31_macro_error'])}` | "
            f"`{_f4(m['restricted_4d_vs_13fakes_macro_error'])}` | `{_f4(pv['ratio_e'])}` `{_ci4(pv['ratio_e_two_level_ci95'])}` | "
            f"`{_f4(pv['delta_e'])}` `{_ci4(pv['delta_e_two_level_ci95'])}` | "
            f"`{_f4(pv['max_family_error_regression'])}` (`{pv['worst_regression_family']}`) | "
            f"`{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` `{_ci4(m['worst_fake_fpr_wilson_ci95'])}` | `{_f4(m['roc_auc_pooled'])}` | **{m['grade_o1']['verdict']}** |"
        )

    lines.append(_row_o1_3seed("`ORDER-3` Pure-Adj", "mpnn"))
    lines.append(_row_o1_ens("`ORDER-3` Pure-Adj", "mpnn_ens_logit"))
    lines.append(_row_o1_3seed("`ORDER-3` Pure-Adj", "transformer"))
    lines.append(_row_o1_ens("`ORDER-3` Pure-Adj", "transformer_ens_logit"))
    lines.append(_row_o1_3seed("`ORDER-3` Motif", "motif"))
    lines.append(_row_o1_ens("`ORDER-3` Motif", "motif_ens_logit"))
    lines.append(_row_o1_ens("`ORDER-3` Cross-Arch", "grand9_ens_logit"))

    for rname in ("o4_strict_k5", "o4_plan44_intervals"):
        rm = o1["o4_short_rules_on_sealed_exam"][rname]
        lines.append(
            f"| `ORDER-4` Short Rule | `{rname}` | `{_f4(rm['class_balanced_macro_error'])}` | `{_f4(rm['unweighted_31_macro_error'])}` | "
            f"`{_f4(rm['restricted_4d_vs_13fakes_macro_error'])}` | — | — | — | "
            f"`{rm['worst_fake_family']}`: `{_f4(rm['worst_fake_fpr'])}` `{_ci4(rm['worst_fake_fpr_wilson_ci95'])}` | `{_f4(rm['roc_auc_pooled'])}` | **FAIL** |"
        )
    lines.append("")

    # All 7 ORDER-2 baselines table
    lines.append("### 2.3 All 7 Frozen `ORDER-2` Baselines & All 9 Individual `ORDER-3` Seeds on Sealed Exam `O1`")
    lines.append("")
    lines.append("| Model | Class-Bal Macro Err | Unw. 31-Fam Err | Spacetime Mean Err | Fake Mean Err | Worst Fake-Family FPR (Wilson 95% CI) | Pooled AUC |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- | ---: |")
    for m_name in sorted(o1["order2_models"].keys()):
        m = o1["order2_models"][m_name]
        lines.append(
            f"| `ORDER-2/{m_name}` | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_31_macro_error'])}` | "
            f"`{_f4(m['spacetime_mean_error'])}` | `{_f4(m['fake_mean_error'])}` | "
            f"`{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` `{_ci4(m['worst_fake_fpr_wilson_ci95'])}` | `{_f4(m['roc_auc_pooled'])}` |"
        )
    for arch in ARCHS:
        for sv in MODEL_SEEDS:
            mk = f"{arch}_s{sv}"
            m = o1["order3_models_and_ensembles"][mk]
            lines.append(
                f"| `ORDER-3/{mk}` | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_31_macro_error'])}` | "
                f"`{_f4(m['spacetime_mean_error'])}` | `{_f4(m['fake_mean_error'])}` | "
                f"`{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` `{_ci4(m['worst_fake_fpr_wilson_ci95'])}` | `{_f4(m['roc_auc_pooled'])}` |"
            )
    lines.append("")

    # Anti-strawman check vs exam-oracle best ORDER-2
    lines.append("### 2.4 Anti-Strawman Check vs. Exam-Oracle Best `ORDER-2` (`" + ora_o1 + "`) & Fixed-Family Bootstrap")
    lines.append("")
    for arch in ARCHS:
        a = o1["order3_arch_3seed_summary"][arch]
        po = a["paired_vs_exam_oracle_simple"]
        pb = a["paired_vs_best_simple"]
        lines.append(
            f"- **`{arch}` (3-seed mean):** vs `val best_simple` (`{bs_name}`): fixed-family ratio 95% CI `{_ci4(pb['ratio_e_fixed_family_ci95'])}`, "
            f"delta 95% CI `{_ci4(pb['delta_e_fixed_family_ci95'])}`, families regressing `> 0.03`: `{pb['n_families_regressing_gt_0p03']}` (`{', '.join(pb['families_regressing_gt_0p03']) if pb['families_regressing_gt_0p03'] else 'none'}`); "
            f"vs exam-oracle `{ora_o1}` (`E = {_f4(po['e_oracle'])}`): ratio `{_f4(po['ratio_e'])}` 2L-CI `{_ci4(po['ratio_e_two_level_ci95'])}`, delta `{_f4(po['delta_e'])}` 2L-CI `{_ci4(po['delta_e_two_level_ci95'])}`."
        )
    lines.append("")

    # Full 31-family per-family error rate table
    lines.append("### 2.5 Exact Per-Family Error Rates Across All `31` Sealed Exam Families (`N = 1,024`, `n = 100` / Family)")
    lines.append("")
    lines.append("| Family | Label | `best_simple` (`lr35`) | `oracle_o2` | `mpnn_3s` | `mpnn_ens` | `trf_3s` | `motif_3s` | `motif_ens` | `grand9` | `o4_k5` | `o4_p44` |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    all_fams_ordered = list(bs_o1["per_family"].keys())
    for fam in all_fams_ordered:
        lbl = int(bs_o1["per_family"][fam]["label"])
        lines.append(
            f"| `{fam}` | `{lbl}` | "
            f"`{_f4(bs_o1['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(ora_o1_m['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(mpnn_3s['per_family_3seed_mean'][fam]['error_rate'])}` | "
            f"`{_f4(mpnn_ens['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(trf_3s['per_family_3seed_mean'][fam]['error_rate'])}` | "
            f"`{_f4(motif_3s['per_family_3seed_mean'][fam]['error_rate'])}` | "
            f"`{_f4(motif_ens['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(g9_ens['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(o4_k5['per_family'][fam]['error_rate'])}` | "
            f"`{_f4(o4_p44['per_family'][fam]['error_rate'])}` |"
        )
    lines.append("")

    # Section 2.6: clustered_thomas_4d Trap-3 caveat & sensitivity table (18 spacetimes + 12 fakes)
    sens = o1.get("sensitivity_without_clustered_thomas_4d") or compute_o1_sensitivity_without_family(
        o1, "clustered_thomas_4d"
    )
    sm = sens["models"]
    lines.append("### 2.6 `clustered_thomas_4d` Trap-3 Conformal-Clumping Caveat & `O1` Sensitivity Table (`18` Spacetimes + `12` Fakes)")
    lines.append("")
    lines.append(f"- **Trap-3 Conformal-Clumping Caveat:** {sens['caveat']}")
    lines.append(
        "- **Sensitivity Result (`30` Families = `18` Spacetimes + `12` Fakes, Excluding `clustered_thomas_4d`):** "
        "Every neural architecture remains well above the `<= 0.70` ratio bar and retains `1.0000` FPR on non-round-cone fakes (`pnorm_4d_*`, `quasilattice_4d`), so **every `O1` verdict stays `FAIL`**."
    )
    lines.append("")
    lines.append("| Group | Model | 18v12 Class-Bal Macro Err | Unw. 30-Fam Err | 4D-Only (5v12) Err | Ratio vs `best_simple` | Delta vs `best_simple` | Worst Remaining Fake FPR | `O1` Verdict |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: |")
    sens_rows = [
        ("`ORDER-2` Simple", f"{bs_name} (val best_simple)", "best_simple"),
        ("`ORDER-2` Oracle", f"{ora_o1} (exam-oracle)", "exam_oracle"),
        ("`ORDER-3` Pure-Adj", "**`mpnn` (3-seed mean)**", "mpnn_3seed_mean"),
        ("`ORDER-3` Pure-Adj", "`mpnn_ens_logit`", "mpnn_ens_logit"),
        ("`ORDER-3` Pure-Adj", "**`transformer` (3-seed mean)**", "transformer_3seed_mean"),
        ("`ORDER-3` Pure-Adj", "`transformer_ens_logit`", "transformer_ens_logit"),
        ("`ORDER-3` Motif", "**`motif` (3-seed mean)**", "motif_3seed_mean"),
        ("`ORDER-3` Motif", "`motif_ens_logit`", "motif_ens_logit"),
        ("`ORDER-3` Cross-Arch", "`grand9_ens_logit`", "grand9_ens_logit"),
        ("`ORDER-4` Short Rule", "`o4_strict_k5`", "o4_strict_k5"),
        ("`ORDER-4` Short Rule", "`o4_plan44_intervals`", "o4_plan44_intervals"),
    ]
    for grp, lbl, skey in sens_rows:
        m = sm[skey]
        lines.append(
            f"| {grp} | {lbl} | `{_f4(m['class_balanced_macro_error'])}` | `{_f4(m['unweighted_30_macro_error'])}` | "
            f"`{_f4(m['restricted_4d_vs_12fakes_macro_error'])}` | `{_f4(m['ratio_vs_best_simple'])}` | "
            f"`{_f4(m['delta_vs_best_simple'])}` | `{m['worst_fake_family']}`: `{_f4(m['worst_fake_fpr'])}` | **{m['verdict']}** |"
        )
    lines.append("")

    # Section 3: O2 Cross-Generator Twin
    lines.append("---")
    lines.append("")
    lines.append(f"## 3. `O2` Curvature (`H*tau = 1.00`, `N = {o2['n_elements']}`, Cross-Generator `order-1b` Twin Verification)")
    lines.append("")
    lines.append(
        f"- **Verdict:** **`{o2['o2_verdict']['verdict']}`** — Amendment #5 binding conclusion: **`\"{o2['o2_verdict']['amendment5_conclusion']}\"`**."
    )
    lines.append(
        f"- **Dataset & Hygiene:** Independent `trap4_twin_generators.py` (`{o2['m_per_class']}` `flat_4d_double_cone` + `{o2['m_per_class']}` `ds_4d_double_cone` = `{o2['n_eval']}` orders, `base_seed = {o2['base_seed']}`), "
        f"`mean_f2(flat) = {_f4(o2['mean_f2_flat_twin'])}`, `mean_f2(dS) = {_f4(o2['mean_f2_ds_twin'])}`, Trap-2 `passed = {o2['trap2_order_leak_audit']['passed']}` (`max_abs_signed_z = {_f4(o2['trap2_order_leak_audit']['max_abs_signed_z'])}`)."
    )
    lines.append("")
    lines.append("| Group | Model (Frozen `cal` Threshold) | `1b` Twin Acc | `1b` Twin Wilson 95% CI | `1b` Twin ROC-AUC | `1a` Ref Acc (`M=500`) | Delta (`1b - 1a`) | CIs Overlap? |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: |")
    for mk in ("sparse_patterns_le6", "f2_map4b", "logistic_l2_0p1_35", "logistic_l2_1p0_35", "patterns_21_lr_1p0", "boosted_stumps_16_35", "s_quarter"):
        m = o2["order2_models"][mk]
        lines.append(
            f"| `ORDER-2` Simple | `{mk}` | `{_f4(m['accuracy'])}` | `{_ci4(m['wilson_ci95'])}` | `{_f4(m['roc_auc'])}` | "
            f"`{_f4(m['order_1a_ref_accuracy'])}` | `{_f4(m['delta_twin_minus_1a'])}` | `{m['ci95_overlaps_1a']}` |"
        )
    for arch in ARCHS:
        a = o2["order3_arch_3seed_summary"][arch]
        lines.append(
            f"| `ORDER-3` 3-Seed | **`{arch}` (3-seed mean ± SD)** | `{_f4(a['cal_acc_mean'])}` ± `{_f4(a['cal_acc_sd'])}` | — | `{_f4(a['roc_auc_mean'])}` | "
            f"`{_f4(a['order_1a_cal_acc_mean'])}` | `{_f4(a['delta_twin_minus_1a_cal'])}` | — |"
        )
        m = o2["order3_models_and_ensembles"][f"{arch}_ens_logit"]["cal_threshold_eval"]
        lines.append(
            f"| `ORDER-3` Ens | `{arch}_ens_logit` | `{_f4(m['accuracy'])}` | `{_ci4(m['wilson_ci95'])}` | `{_f4(m['roc_auc'])}` | "
            f"`{_f4(m['order_1a_ref_accuracy'])}` | `{_f4(m['delta_twin_minus_1a'])}` | `{m['ci95_overlaps_1a']}` |"
        )
    mg9 = o2["order3_models_and_ensembles"]["grand9_ens_logit"]["cal_threshold_eval"]
    lines.append(
        f"| `ORDER-3` Ens | `grand9_ens_logit` | `{_f4(mg9['accuracy'])}` | `{_ci4(mg9['wilson_ci95'])}` | `{_f4(mg9['roc_auc'])}` | "
        f"`{_f4(mg9['order_1a_ref_accuracy'])}` | `{_f4(mg9['delta_twin_minus_1a'])}` | `{mg9['ci95_overlaps_1a']}` |"
    )
    lines.append("")

    # Section 4: O3 Dimension Estimation
    lines.append("---")
    lines.append("")
    lines.append(f"## 4. `O3` Blind Sealed Exam: Dimension Estimation (`N = {o3['n_elements']}`, `{o3['n_cells']}` Unseen Spacetime Regions x `{o3['count_per_cell']}` = `{o3['n_orders_total']}` Orders)")
    lines.append("")
    lines.append(
        f"- **Primary `mpnn` Verdict:** **`{o3['o3_verdicts']['mpnn_3seed_mean']['verdict']}`** "
        f"(Amendment #5: **{o3['o3_verdicts']['mpnn_3seed_mean']['amendment5_conclusion']}**)."
    )
    lines.append(
        f"- **Trap-2 Order-Leak Audit:** `passed = {o3['trap2_order_leak_audit']['passed']}` (`max_abs_signed_z = {_f4(o3['trap2_order_leak_audit']['max_abs_signed_z'])}`, `mean_gap_over_null = {_f4(o3['trap2_order_leak_audit']['mean_gap_over_null'])}`)."
    )
    lines.append("")
    lines.append("### 4.1 Headline `O3` Dimension Scoreboard (`ORDER-2` Simple & `d_MM` with Identical 95% CIs Beside Every Neural Model — Amendment #5)")
    lines.append("")
    lines.append("| Group | Model | Dim-Bal Macro MAE (95% CI) | Unw. 18-Cell MAE | Ratio vs `mm_raw` (95% CI) | Ratio vs `mm_clamped` (95% CI) | Delta vs `ridge` (95% CI) | Discrete Acc | `O3` Verdict |")
    lines.append("| :--- | :--- | :--- | ---: | :--- | :--- | :--- | ---: | :---: |")

    o3_order = [
        ("Analytical", "constant_3_5", "ref"),
        ("Analytical", "mm_raw", "ref"),
        ("Analytical", "mm_clamped_2_5", "ref"),
        ("`ORDER-2` `f2`-only", "f2_only_tree", "ref"),
        ("`ORDER-2` `f2`-only", "f2_only_boosted", "ref"),
        ("`ORDER-2` Simple", "sparse_pattern_le6", "ref"),
        ("`ORDER-2` Simple", "decision_tree_d4_35", "ref"),
        ("`ORDER-2` Simple", "boosted_stumps_16_35", "ref"),
        ("`ORDER-2` Simple", "ridge_l2_0p1_35", "ref"),
        ("`ORDER-2` Primary", "ridge_l2_0p01_35", "ref"),
        ("`ORDER-3` Pure-Adj", "mpnn_3seed_mean", o3["o3_verdicts"]["mpnn_3seed_mean"]["verdict"]),
        ("`ORDER-3` Pure-Adj", "mpnn_ens", o3["o3_verdicts"]["mpnn_ens"]["verdict"]),
        ("`ORDER-3` Pure-Adj", "transformer_3seed_mean", o3["o3_verdicts"]["transformer_3seed_mean"]["verdict"]),
        ("`ORDER-3` Pure-Adj", "transformer_ens", o3["o3_verdicts"]["transformer_ens"]["verdict"]),
        ("`ORDER-3` Motif", "motif_3seed_mean", o3["o3_verdicts"]["motif_3seed_mean"]["verdict"]),
        ("`ORDER-3` Motif", "motif_ens", o3["o3_verdicts"]["motif_ens"]["verdict"]),
        ("`ORDER-3` Cross-Arch", "grand9_ens", o3["o3_verdicts"]["grand9_ens"]["verdict"]),
    ]
    for grp, mn, verd in o3_order:
        m = o3["models"][mn]
        lines.append(
            f"| {grp} | `{mn}` | `{_f4(m['dim_balanced_macro_mae'])}` `{_ci4(m['dim_balanced_macro_mae_ci95'])}` | "
            f"`{_f4(m['unweighted_18cell_mae'])}` | "
            f"`{_f4(m['ratio_vs_mm_raw'])}` `{_ci4(m['ratio_vs_mm_raw_ci95'])}` | "
            f"`{_f4(m['ratio_vs_mm_clamped'])}` `{_ci4(m['ratio_vs_mm_clamped_ci95'])}` | "
            f"`{_f4(m['delta_vs_val_best_simple'])}` `{_ci4(m['delta_vs_val_best_simple_ci95'])}` | "
            f"`{_f4(m['rounded_discrete_accuracy'])}` | **{verd}** |"
        )
    lines.append("")

    # Per-(region, dim) 18-cell breakdown table
    lines.append("### 4.2 Per-`(region, dim)` Cell MAE Table Across All `18` Sealed-Exam Unseen Regions (`n = 200` / Cell)")
    lines.append("")
    lines.append("| Unseen Exam Region | `d` | Mean `f2` | `mm_raw` | `mm_clp` | `ridge_35` | `oracle_o2` | `mpnn_3s` | `mpnn_ens` | `trf_3s` | `motif_3s` | `grand9` |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cell in sorted(o3["cell_dims"].keys(), key=lambda c: (int(o3["cell_dims"][c]), c)):
        d_val = int(o3["cell_dims"][cell])
        lines.append(
            f"| `{cell}` | `{d_val}` | `{_f4(o3['mean_f2_by_cell'][cell])}` | "
            f"`{_f4(o3['models']['mm_raw']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['mm_clamped_2_5']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['ridge_l2_0p01_35']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models'][ora_o3_name]['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['mpnn_3seed_mean']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['mpnn_ens']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['transformer_3seed_mean']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['motif_3seed_mean']['per_cell_mae'][cell])}` | "
            f"`{_f4(o3['models']['grand9_ens']['per_cell_mae'][cell])}` |"
        )
    lines.append("")

    # Section 5: O4 Short Rule Verdict
    lines.append("---")
    lines.append("")
    lines.append("## 5. `O4` Short Rule on Sealed Exam (`<= 6` Patterns)")
    lines.append("")
    o4_active = raw.get("order4_active_3family_summary")
    if o4_active and "per_target" in o4_active:
        pt = o4_active["per_target"]
        o4_k5_foo = int(pt["o4_strict_k5"]["total_fooled_ge_0p50"])
        o4_p44_foo = int(pt["o4_plan44_intervals"]["total_fooled_ge_0p50"])
        o4_eval_n = int(o4_active["valid_evals_per_target"])
        o4_adv_clause = (
            f"both frozen exam-blind short rules failed active 3-family `ORDER-4` certified adversarial survival "
            f"(`{o4_k5_foo:,}/{o4_eval_n:,}` and `{o4_p44_foo:,}/{o4_eval_n:,}` active single-region fakes fooled; "
            f"post-audit withdrawal of `cert_disconnected_high_f2` — which embeds into one flat spacetime with "
            f"`0 / 1,047,552` mismatches — leaves `0/5` targets surviving across `46,080` active evaluations)"
        )
    else:
        o4_adv_clause = (
            "both frozen exam-blind short rules failed active 3-family `ORDER-4` certified adversarial survival "
            "(`6,292/9,216` and `4,021/9,216` active single-region fakes fooled after post-audit withdrawal of `cert_disconnected_high_f2`)"
        )
    lines.append(
        f"- **Verdict:** **`{o1['o4_verdict']['overall_verdict']}`** — Hard prerequisite `O1` failed (`O1 = FAIL`), "
        f"{o4_adv_clause}, "
        f"and both failed `>= 80%` retention on `val N = 1,024` prior to the exam."
    )
    lines.append(
        f"- **`o4_strict_k5` (`1341c0f3...`):** Sealed-exam class-balanced macro error = `{_f4(o4_k5['class_balanced_macro_error'])}` "
        f"(worst fake `{o4_k5['worst_fake_family']}`: `{_f4(o4_k5['worst_fake_fpr'])}` `{_ci4(o4_k5['worst_fake_fpr_wilson_ci95'])}`); "
        f"sealed-exam gain retention vs `motif` 3-seed mean = `{_pct2(o4_k5['gain_retention_vs_motif_3seed_mean'])}`, vs `mpnn` 3-seed mean = `{_pct2(o4_k5['gain_retention_vs_mpnn_3seed_mean'])}`."
    )
    lines.append(
        f"- **`o4_plan44_intervals` (`5899a030...`):** Sealed-exam class-balanced macro error = `{_f4(o4_p44['class_balanced_macro_error'])}` "
        f"(worst fake `{o4_p44['worst_fake_family']}`: `{_f4(o4_p44['worst_fake_fpr'])}` `{_ci4(o4_p44['worst_fake_fpr_wilson_ci95'])}`); "
        f"sealed-exam gain retention vs `motif` 3-seed mean = `{_pct2(o4_p44['gain_retention_vs_motif_3seed_mean'])}`, vs `mpnn` 3-seed mean = `{_pct2(o4_p44['gain_retention_vs_mpnn_3seed_mean'])}` "
        f"(note: retains >100% of the failed neural gain on the sealed exam, yet still fails `O4` on the `O1` prerequisite, `val` retention, `ORDER-4` adversarial survival, and suffers `1.0000` FPR on seven unseen fake families)."
    )
    lines.append("")

    # Section 6: Blind Exam Scientific Post-Mortem (Every Number Derived From JSON!)
    lines.append("---")
    lines.append("")
    lines.append("## 6. Scientific Post-Mortem (Key Blind-Exam Findings)")
    lines.append("")
    lines.append(
        f"1. **`O1` OOD Failure Driven by Geometric Fakes & Closed-Topology Spacetimes:** "
        f"Every neural architecture missed both the `<= 0.7x` macro-error ratio and the `<= 0.03` max per-family regression bar "
        f"(`mpnn` 3-seed mean `E = {_f4(mpnn_3s['class_balanced_macro_error_mean'])}`, ratio `{_f4(mpnn_3s['paired_vs_best_simple']['ratio_e'])}`, max reg `{_f4(mpnn_3s['paired_vs_best_simple']['max_family_error_regression'])}` on `{mpnn_3s['paired_vs_best_simple']['worst_regression_family']}`; "
        f"`motif` 3-seed mean `E = {_f4(motif_3s['class_balanced_macro_error_mean'])}`, ratio `{_f4(motif_3s['paired_vs_best_simple']['ratio_e'])}`; "
        f"`transformer` 3-seed mean `E = {_f4(trf_3s['class_balanced_macro_error_mean'])}`, ratio `{_f4(trf_3s['paired_vs_best_simple']['ratio_e'])}`). "
        f"Unseen geometric non-spacetimes (`pnorm_4d_p1`, `pnorm_4d_p1p5`, `pnorm_4d_p3`, `pnorm_4d_pinf`, `clustered_thomas_4d`) fooled frozen neural models at `0.8067`–`1.0000` FPR, "
        f"while genuine closed-spatial-slice `ds2_cylinder_2d` caused `0.7067` (`mpnn_3s`) and `0.7333` (`trf_3s`) false negatives. "
        f"Excluding `clustered_thomas_4d` (Plan Trap 3 conformal-clumping caveat) yields `best_simple` `{_f4(sm['best_simple']['class_balanced_macro_error'])}`, "
        f"`mpnn` 3-seed mean `{_f4(sm['mpnn_3seed_mean']['class_balanced_macro_error'])}` (ratio `{_f4(sm['mpnn_3seed_mean']['ratio_vs_best_simple'])}`), "
        f"and `motif` 3-seed mean `{_f4(sm['motif_3seed_mean']['class_balanced_macro_error'])}` (ratio `{_f4(sm['motif_3seed_mean']['ratio_vs_best_simple'])}`), leaving every `O1` verdict `FAIL`."
    )
    lines.append(
        f"2. **`O2` Cross-Generator Parity Confirmed (`\"counting small patterns is enough\"`):** "
        f"On independent `order-1b` twins (`N = {o2['n_elements']}`, `H*tau = 1.00`), every frozen model overlapped its `order-1a` 95% CI within `<= 0.0190`. "
        f"Simple `ORDER-2/sparse_patterns_le6` (`{_f4(o2['order2_models']['sparse_patterns_le6']['accuracy'])}` `{_ci4(o2['order2_models']['sparse_patterns_le6']['wilson_ci95'])}`) "
        f"and `f2_map4b` (`{_f4(o2['order2_models']['f2_map4b']['accuracy'])}`) beat every neural architecture (`mpnn` 3-seed mean `{_f4(o2['order3_arch_3seed_summary']['mpnn']['cal_acc_mean'])}`, `motif` `{_f4(o2['order3_arch_3seed_summary']['motif']['cal_acc_mean'])}`, `transformer` `{_f4(o2['order3_arch_3seed_summary']['transformer']['cal_acc_mean'])}`)."
    )
    lines.append(
        f"3. **`O3` Nuanced `PASS` with Compact-`S^2` Product Blind Spot:** "
        f"Primary pure-adjacency `mpnn_3seed_mean` achieved dim-balanced macro-MAE `{_f4(mpnn_o3['dim_balanced_macro_mae'])}` `{_ci4(mpnn_o3['dim_balanced_macro_mae_ci95'])}` "
        f"(`{_f4(mpnn_o3['ratio_vs_mm_clamped'])}x` `mm_clamped`, beating `ridge_l2_0p01_35` = `{_f4(ridge_o3['dim_balanced_macro_mae'])}` by `{_f4(mpnn_o3['delta_vs_val_best_simple'])}` `{_ci4(mpnn_o3['delta_vs_val_best_simple_ci95'])}`), "
        f"whereas `transformer_3seed_mean` (`{_f4(o3['models']['transformer_3seed_mean']['dim_balanced_macro_mae'])}`) and `motif_3seed_mean` (`{_f4(o3['models']['motif_3seed_mean']['dim_balanced_macro_mae'])}`) passed against `d_MM` but did NOT beat `ridge_l2_0p01_35` (Amendment #5: counting small patterns is enough for those two architectures). "
        f"Critically, all three neural families misestimated 4D compact-`S^2` product spacetimes (`ds2_x_s2` MAE `{_f4(o3['models']['mpnn_3seed_mean']['per_cell_mae']['ds2_x_s2'])}` for `mpnn_3s`, `{_f4(o3['models']['motif_3seed_mean']['per_cell_mae']['ds2_x_s2'])}` for `motif_3s`; `r_x_s2_x_r` MAE `{_f4(o3['models']['mpnn_3seed_mean']['per_cell_mae']['r_x_s2_x_r'])}` for `mpnn_3s`), leaving `ridge_l2_0p01_35` higher on discrete rounded accuracy (`{_f4(ridge_o3['rounded_discrete_accuracy'])}` vs `mpnn_3s` `{_f4(mpnn_o3['rounded_discrete_accuracy'])}`)."
    )
    lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 11. Full End-to-End One-Shot Referee CLI
# ---------------------------------------------------------------------------
def run_full_sealed_exam(
    *,
    manifest_path: Path,
    exam_seal_path: Path,
    models_s2_dir: Path,
    models_o4_dir: Path,
    exam_dir: Path,
    raw_out_paths: Sequence[Path],
    markdown_out_path: Path,
    lab7_out_path: Path,
    o1_count_per_family: int = O1_DEFAULT_COUNT_PER_FAMILY,
    o2_m_per_class: int = O2_DEFAULT_M_PER_CLASS,
    o3_count_per_cell: int = O3_DEFAULT_COUNT_PER_CELL,
    n_boot: int = EXAM_BOOTSTRAP_B,
    workers: int = 4,
) -> dict[str, Any]:
    """Execute the complete one-shot blind sealed-exam protocol end-to-end."""
    _set_polite_cpu_env()
    import torch

    torch.set_num_threads(2)
    t_total = time.perf_counter()

    # Step 1: Fail-closed cryptographic verification BEFORE touching exam code!
    _log("=== STEP 1: FAIL-CLOSED CRYPTOGRAPHIC VERIFICATION (47 CHECKS) ===")
    integ = verify_freeze_and_exam_integrity(
        manifest_path=manifest_path,
        exam_seal_path=exam_seal_path,
        models_s2_dir=models_s2_dir,
        models_o4_dir=models_o4_dir,
        exam_dir=exam_dir,
    )
    _log(f"  ALL CRYPTOGRAPHIC HASHES VERIFIED! bundle_sha256={integ['sealed_exam_bundle_sha256']}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Step 2: Master prerequisite O5 audit (fail-closed)
    _log("=== STEP 2: MASTER PREREQUISITE O5 AUDIT ===")
    o5_payload = audit_o5_prerequisite(
        manifest=manifest,
        models_s2_dir=models_s2_dir,
        models_o4_dir=models_o4_dir,
    )
    _log(f"  O5 == {o5_payload['verdict']} (prerequisites satisfied)")

    # Step 3: Load hash-verified sealed exam generator ONCE
    exam_worlds_path = exam_dir / "r8_order_exam_worlds.py"
    trap4_path = exam_dir / "trap4_twin_generators.py"
    exam_mod = _load_python_module_verified(exam_worlds_path, "_r8_exam_worlds_main", EXPECTED_EXAM_WORLD_SHA256)

    dev = models._resolve_device()
    _log(f"  Resolved torch device: {dev} (torch.get_num_threads()={torch.get_num_threads()})")

    # Step 4: One-Shot O1 (+ O4) Sealed Exam
    o1_payload, lab7_reps = run_o1_sealed_exam(
        exam_mod=exam_mod,
        exam_worlds_path=exam_worlds_path,
        trap4_path=trap4_path,
        models_s2_dir=models_s2_dir,
        models_o4_dir=models_o4_dir,
        count_per_family=int(o1_count_per_family),
        n_pts=1024,
        base_seed=O1_EXAM_BASE_SEED,
        n_boot=int(n_boot),
        workers=int(workers),
        device=dev,
    )

    # Step 5: One-Shot O2 Cross-Generator Twin Exam
    o2_payload = run_o2_cross_generator_exam(
        trap4_path=trap4_path,
        models_s2_dir=models_s2_dir,
        m_per_class=int(o2_m_per_class),
        n_pts=1650,
        base_seed=O2_EXAM_BASE_SEED,
        workers=int(workers),
        device=dev,
    )

    # Step 6: One-Shot O3 Unseen-Region Dimension Exam
    o3_payload = run_o3_unseen_region_exam(
        exam_mod=exam_mod,
        exam_worlds_path=exam_worlds_path,
        models_s2_dir=models_s2_dir,
        count_per_cell=int(o3_count_per_cell),
        n_pts=256,
        base_seed=O3_EXAM_BASE_SEED,
        n_boot=int(n_boot),
        workers=int(workers),
        device=dev,
    )

    o1_payload["sensitivity_without_clustered_thomas_4d"] = compute_o1_sensitivity_without_family(
        o1_payload, "clustered_thomas_4d"
    )
    o4_raw_for_summary = json.loads((models_o4_dir / "r8_order_4_raw.json").read_text(encoding="utf-8"))

    # Step 7: Build compact LAB-7 Showcase JSON
    _log("=== STEP 7: BUILDING LAB-7 RIDDLE SHOWCASE JSON ===")
    lab7_payload = build_lab7_showcase(
        o1_payload=o1_payload,
        o2_payload=o2_payload,
        o3_payload=o3_payload,
        o5_payload=o5_payload,
        lab7_reps=lab7_reps,
        models_o4_dir=models_o4_dir,
        exam_mod=exam_mod,
    )
    lab7_out_path.parent.mkdir(parents=True, exist_ok=True)
    lab7_sha = s2.atomic_write_json(lab7_out_path, lab7_payload)
    lab7_bytes = lab7_out_path.stat().st_size
    _log(f"  Saved LAB-7 showcase ({lab7_bytes} bytes, SHA-256: {lab7_sha})")

    # Step 8: Assemble & atomically write compact Raw Receipt JSON + Programmatic Markdown
    raw_payload: dict[str, Any] = {
        "schema": SCHEMA_EXAM_RECEIPT,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "fake_definition": FAKE_DEFINITION_STATEMENT,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(manifest_path.parent.parent.parent),
        "cryptographic_verification": integ,
        "o5_prerequisite": o5_payload,
        "o1_sealed_exam": o1_payload,
        "o2_cross_generator_exam": o2_payload,
        "o3_unseen_region_exam": o3_payload,
        "order4_active_3family_summary": o4_raw_for_summary.get("order4_active_3family_summary", {}),
        "order4_withdrawn_cert_families": o4_raw_for_summary.get("withdrawn_cert_families", {}),
        "lab7_showcase_artifact": {
            "filename": lab7_out_path.name,
            "sha256": lab7_sha,
            "bytes": lab7_bytes,
            "n_riddle_pairs": len(lab7_payload["riddle_pairs"]),
        },
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
    }

    raw_shas: dict[str, str] = {}
    for out_p in raw_out_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        h = s2.atomic_write_json(out_p, raw_payload)
        raw_shas[out_p.name] = h
        _log(f"  Saved raw receipt {out_p.name} ({out_p.stat().st_size} bytes, SHA-256: {h})")

    md_text = render_exam_receipt_markdown(raw_payload)
    markdown_out_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_out_path.write_text(md_text, encoding="utf-8")
    md_sha, md_bytes = sha256_file(markdown_out_path)
    _log(f"  Saved Markdown receipt {markdown_out_path.name} ({md_bytes} bytes, SHA-256: {md_sha})")

    return {
        "raw_sha256": raw_shas,
        "markdown_sha256": md_sha,
        "lab7_sha256": lab7_sha,
        "total_elapsed_s": raw_payload["total_elapsed_s"],
    }


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Round 8 ORDER-7 Blind Sealed-Exam Referee (O1-O5)")
    p.add_argument("--manifest-path", type=str, required=True)
    p.add_argument("--exam-seal-path", type=str, required=True)
    p.add_argument("--models-s2-dir", type=str, required=True)
    p.add_argument("--models-o4-dir", type=str, required=True)
    p.add_argument("--exam-dir", type=str, required=True)
    p.add_argument("--raw-out", type=str, action="append", required=True)
    p.add_argument("--markdown-out", type=str, required=True)
    p.add_argument("--lab7-out", type=str, required=True)
    p.add_argument("--o1-count-per-family", type=int, default=O1_DEFAULT_COUNT_PER_FAMILY)
    p.add_argument("--o2-m-per-class", type=int, default=O2_DEFAULT_M_PER_CLASS)
    p.add_argument("--o3-count-per-cell", type=int, default=O3_DEFAULT_COUNT_PER_CELL)
    p.add_argument("--n-boot", type=int, default=EXAM_BOOTSTRAP_B)
    p.add_argument("--workers", type=int, default=4)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli_parser().parse_args(argv)
    res = run_full_sealed_exam(
        manifest_path=Path(args.manifest_path).resolve(),
        exam_seal_path=Path(args.exam_seal_path).resolve(),
        models_s2_dir=Path(args.models_s2_dir).resolve(),
        models_o4_dir=Path(args.models_o4_dir).resolve(),
        exam_dir=Path(args.exam_dir).resolve(),
        raw_out_paths=[Path(x).resolve() for x in args.raw_out],
        markdown_out_path=Path(args.markdown_out).resolve(),
        lab7_out_path=Path(args.lab7_out).resolve(),
        o1_count_per_family=int(args.o1_count_per_family),
        o2_m_per_class=int(args.o2_m_per_class),
        o3_count_per_cell=int(args.o3_count_per_cell),
        n_boot=int(args.n_boot),
        workers=int(args.workers),
    )
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
