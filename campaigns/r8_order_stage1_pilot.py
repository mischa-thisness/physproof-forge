#!/usr/bin/env python3
"""Round 8 Job ORDER — Stage 1 End-to-End Pilot (1/10th Scale).

Executes the complete Round 8 ORDER pipeline end-to-end at 1/10th scale strictly on
``train`` / ``val`` splits (plus the explicitly permitted independent Trap-4 twin
generators for O5; NEVER accesses the sealed exam worlds):

  - **Part 1 (Trap 1-5 Verification, N in {128, 256, 512, 1024}):**
      * Generates Stage-1 ``train`` (1,000 balanced matched orders across N = 128, 256, 512)
        and ``val`` (400 at N = 256, 400 at N = 512, 200 at N = 1,024).
      * Audits ``assert_valid_strict_poset`` (Trap 5), ``assert_model_input_stripped`` and
        ``validate_no_order_leak`` (Trap 2: pooled + per-family, linear + folded + edge-gap),
        ``assert_valid_family_label`` (Trap 3), and ``assert_trap1_matched_comparison`` +
        ``audit_f2_distribution_separability`` (Trap 1: pooled + per-fake-family).
  - **Part 2 (ORDER-2 Simple Baselines & Controls):**
      * Extracts the full 35-feature suite on Stage-1 ``train`` and ``val`` (plus permutation
        invariance and train-only scaler guards).
      * Fits and evaluates ``LogisticRegressionL2``, ``SmallDecisionTree``,
        ``BoostedStumpsEnsemble``, ``SparsePatternRuleSelector`` (<= 6 patterns),
        Trivial feature control ``(N, f_2, links_per_event)``, and from-scratch
        Shuffled-label control.
      * Runs Stage-1 O3 dimension estimation (N = 256, held-out unseen regions
        ``ball`` & ``slab`` vs training regions ``double_cone`` & ``box``) comparing
        ``RidgeRegressionL2``, tree/boosted/sparse models, trained ``f2``-only regressor,
        and constant ``3.5`` against raw and ``[2, 5]``-clamped Myrheim-Meyer ``d_MM(f_2)``.
      * Runs Stage-1 O2 curvature discrimination (4D, ``H*tau = 1.00`` equal-volume flat
        vs de Sitter) across ``N in {256, 512, 1024, 1280, 1650}`` (``M_cal = 100``,
        ``M_test = 200`` per class) comparing ``f_2`` (MAP-4b baseline), ``s_{1/4}``,
        and full 35-feature ``LogisticRegressionL2`` & ``BoostedStumpsEnsemble``.
  - **Part 3 (ORDER-3 Neural Architectures):**
      * Trains all three architectures (``mpnn``, ``transformer``, ``motif``) at Stage-1
        scale on ``spacetime``, ``dim``, and ``curvature_o2``, saving checkpoints and
        exact SHA-256 digests in ``--models-dir``.
      * Enforces ``assert_no_batchnorm``, ``assert_param_budget <= 10M``, and
        ``assert_permutation_and_batch_invariance <= 1e-5`` on every trained checkpoint.
      * Evaluates O2 on the exact same Stage-1 ``cal``/``test`` orders across
        ``N in {256, 512, 1024, 1280, 1650}`` plus flat-vs-flat null control at N = 1,650.
  - **Part 4 (Mandatory O5 Trap-4 Fingerprint Audit & Shuffled-Label Control):**
      * Runs Trap 4a (dedicated ``ORDER-2`` + ``mpnn`` discriminator trained directly on
        ``order-1a`` vs ``order-1b`` Trap-4 twins across all 3 twin families:
        ``flat_4d_double_cone``, ``ds_4d_double_cone``, ``layered_3`` at N = 256 and N = 512,
        300 twin pairs/family = 600 balanced orders/family).
      * Runs Trap 4b (threshold-free ROC-AUC and two-sample KS shift of frozen Stage-1
        ``ORDER-3`` and ``ORDER-2`` models separating ``1a`` vs ``1b`` twins).
      * Runs from-scratch Shuffled-label control on ``ORDER-2`` and ``mpnn``.

Pure Python >= 3.10 standard library at module top level (``pyproject.toml`` root
``dependencies = []``, zero PII / zero hardcoded local paths). Every numerical result
is strictly ``computed, not proved`` (``KERNEL_AUTHORITY == 0``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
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

from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_models as models
from campaigns import r8_order_worlds_train as worlds


# ---------------------------------------------------------------------------
# Constants & Epistemic Metadata
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
EPISTEMIC_BANNER: str = "computed, not proved"
EPISTEMIC_CODE: str = "computed_not_proved"
SCHEMA_R8_ORDER_STAGE1: str = "physproof-r8-order-stage1-pilot/v1"

STAGE1_TRAIN_COUNTS: dict[int, int] = {128: 334, 256: 334, 512: 332}  # sum = 1,000
STAGE1_VAL_COUNTS: dict[int, int] = {256: 400, 512: 400, 1024: 200}   # sum = 1,000
STAGE1_O2_SIZES: tuple[int, ...] = (256, 512, 1024, 1280, 1650)
STAGE1_O3_TRAIN_REGIONS: tuple[str, ...] = ("double_cone", "box")
STAGE1_O3_UNSEEN_REGIONS: tuple[str, ...] = ("ball", "slab")
STAGE1_TWIN_FAMILIES: tuple[str, ...] = (
    "flat_4d_double_cone",
    "ds_4d_double_cone",
    "layered_3",
)
STAGE1_TWIN_SIZES: tuple[int, ...] = (256, 512)
STAGE1_SEED: int = 20270101
STAGE1_BOOTSTRAP_SEED: int = 20270199

# Strict safety allowlist: NEVER permit importing the sealed exam worlds module
FORBIDDEN_EXAM_FILENAMES: frozenset[str] = frozenset(
    {
        "r8_order_exam_worlds.py",
        "test_r8_order_exam_worlds.py",
    }
)


class Stage1PilotError(ValueError):
    """Fail-closed validation error for the Round 8 ORDER Stage-1 pilot."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Utilities (Stats, Hashing, Holm-Bonferroni, Safe JSON)
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_git_commit() -> str:
    try:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def compute_file_sha256(path: str | Path) -> str:
    """Compute exact lowercase SHA-256 hex digest of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise Stage1PilotError(f"File not found for SHA-256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Atomically write canonical JSON and return its exact SHA-256 digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return compute_file_sha256(p)


def roc_auc_tie_aware(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC in pure stdlib."""
    return worlds._roc_auc_tie_aware(neg_scores, pos_scores)


def ks_two_sample(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic in pure stdlib."""
    return worlds._ks_two_sample(xs, ys)


def bootstrap_roc_auc_ci(
    neg_scores: Sequence[float],
    pos_scores: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = STAGE1_BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Stratified bootstrap 95% CI for tie-aware ROC-AUC in pure stdlib."""
    neg = [float(v) for v in neg_scores]
    pos = [float(v) for v in pos_scores]
    n0, n1 = len(neg), len(pos)
    pt = roc_auc_tie_aware(neg, pos)
    if n0 == 0 or n1 == 0:
        return {"auc": pt, "ci95_lo": 0.0, "ci95_hi": 1.0}
    rng = random.Random(int(seed))
    vals: list[float] = []
    for _ in range(max(100, int(n_boot))):
        b0 = [neg[rng.randrange(n0)] for _ in range(n0)]
        b1 = [pos[rng.randrange(n1)] for _ in range(n1)]
        vals.append(roc_auc_tie_aware(b0, b1))
    vals.sort()
    lo = vals[max(0, int(math.floor(0.025 * (len(vals) - 1))))]
    hi = vals[min(len(vals) - 1, int(math.ceil(0.975 * (len(vals) - 1))))]
    return {"auc": float(pt), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down family-wise error adjustment."""
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    if m == 0:
        return {}
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, pval) in enumerate(items):
        adj = min(1.0, max(running_max, pval * float(m - rank)))
        running_max = adj
        adjusted[key] = float(adj)
    return adjusted


def evaluate_o5_dual_equivalence(
    *,
    accuracy: float,
    acc_ci95: Sequence[float],
    roc_auc: float,
    auc_ci95: Sequence[float],
    band_lo: float = 0.45,
    band_hi: float = 0.55,
) -> dict[str, Any]:
    """Check pre-registered O5 dual equivalence: 95% CI covers 0.50 AND lies in [0.45, 0.55]."""
    a_lo, a_hi = float(acc_ci95[0]), float(acc_ci95[1])
    u_lo, u_hi = float(auc_ci95[0]), float(auc_ci95[1])
    acc_covers = a_lo <= 0.50 <= a_hi
    acc_in_band = (band_lo <= a_lo) and (a_hi <= band_hi)
    auc_covers = u_lo <= 0.50 <= u_hi
    auc_in_band = (band_lo <= u_lo) and (u_hi <= band_hi)
    strict_pass = bool(acc_covers and acc_in_band and auc_covers and auc_in_band)
    # Note: at Stage-1 n=300, Wilson 95% half-width around 0.50 is ~0.056 (> 0.050),
    # so we also report covers_050_and_point_in_band alongside the strict Stage-3 CI band!
    point_in_band = bool(
        acc_covers
        and auc_covers
        and (band_lo <= float(accuracy) <= band_hi)
        and (band_lo <= float(roc_auc) <= band_hi)
    )
    return {
        "strict_o5_band_pass": strict_pass,
        "covers_050_and_point_in_band": point_in_band,
        "acc_covers_050": acc_covers,
        "acc_ci_within_band": acc_in_band,
        "auc_covers_050": auc_covers,
        "auc_ci_within_band": auc_in_band,
        "band": [float(band_lo), float(band_hi)],
    }


def evaluate_binary_predictions(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.0,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute binary accuracy, error, Wilson 95% CI, ROC-AUC, and per-family / class-balanced macro error."""
    yt = [int(y) for y in y_true]
    sc = [float(s) for s in scores]
    n = len(yt)
    if n == 0 or len(sc) != n:
        raise Stage1PilotError("y_true and scores must be non-empty equal-length sequences")
    preds = [1 if s > float(threshold) else 0 for s in sc]
    correct = sum(1 for p, y in zip(preds, yt) if p == y)
    acc = float(correct) / float(n)
    w_lo, w_hi = baselines.wilson_ci95(correct, n)
    neg_s = [s for s, y in zip(sc, yt) if y == 0]
    pos_s = [s for s, y in zip(sc, yt) if y == 1]
    auc = roc_auc_tie_aware(neg_s, pos_s)

    out: dict[str, Any] = {
        "n_total": n,
        "n_correct": correct,
        "accuracy": acc,
        "error_rate": 1.0 - acc,
        "wilson_ci95": [float(w_lo), float(w_hi)],
        "roc_auc": float(auc),
        "threshold": float(threshold),
    }
    if families is not None:
        if len(families) != n:
            raise Stage1PilotError("families length mismatch")
        per_fam: dict[str, dict[str, Any]] = {}
        space_errs: list[float] = []
        fake_errs: list[float] = []
        by_fam: dict[str, list[tuple[int, int]]] = {}
        for fam, y, p in zip(families, yt, preds):
            by_fam.setdefault(str(fam), []).append((y, p))
        for fam, pairs in sorted(by_fam.items()):
            nf = len(pairs)
            kf = sum(1 for y, p in pairs if y == p)
            ef = 1.0 - (float(kf) / float(nf))
            flo, fhi = baselines.wilson_ci95(kf, nf)
            lbl = pairs[0][0]
            per_fam[fam] = {
                "label": lbl,
                "n": nf,
                "n_correct": kf,
                "accuracy": float(kf) / float(nf),
                "error_rate": ef,
                "wilson_ci95": [float(flo), float(fhi)],
            }
            if lbl == 1:
                space_errs.append(ef)
            else:
                fake_errs.append(ef)
        out["per_family"] = per_fam
        if space_errs and fake_errs:
            sp_m = sum(space_errs) / float(len(space_errs))
            fk_m = sum(fake_errs) / float(len(fake_errs))
            out["spacetime_family_macro_error"] = sp_m
            out["fake_family_macro_error"] = fk_m
            out["class_balanced_macro_error"] = 0.5 * (sp_m + fk_m)
    return out


def calibrate_scalar_threshold(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """Calibrate scalar decision threshold strictly on calibration split."""
    return models._calibrate_binary_threshold(scores, labels)


def load_trap4_twin_module(module_path: str | Path) -> Any:
    """Safely load ONLY ``trap4_twin_generators.py`` (refuses sealed exam filenames)."""
    p = Path(module_path).resolve()
    if p.name in FORBIDDEN_EXAM_FILENAMES or "exam_worlds" in p.name:
        raise Stage1PilotError(f"Forbidden sealed-exam import blocked: {p.name}")
    if p.name != "trap4_twin_generators.py":
        raise Stage1PilotError(
            f"Only trap4_twin_generators.py is permitted for Trap-4 O5 audit, got {p.name!r}"
        )
    if not p.is_file():
        raise Stage1PilotError(f"Trap-4 twin module not found: {p}")
    spec = importlib.util.spec_from_file_location("r8_trap4_twin_generators", str(p))
    if spec is None or spec.loader is None:
        raise Stage1PilotError(f"Unable to build module spec for {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _log(msg: str) -> None:
    print(f"[r8-order-s1] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Multiprocessing Worker Helpers (Top-Level Picklable for 'spawn' Context)
# ---------------------------------------------------------------------------
def _worker_extract_one(adj: Any, include_spectra: bool = True) -> dict[str, Any]:
    return baselines.extract_poset_features(
        adj, validate=True, include_spectra=include_spectra, backend="numpy"
    )


def _worker_gen_o2_item(args: tuple[int, int, str, int, float, bool]) -> tuple[int, dict[str, Any], Any]:
    """Generate one equal-volume 4D flat/dS O2 order, permute, validate, and extract 35 features."""
    n_pts, cls_y, split_name, idx, h_tau, include_spectra = args
    if cls_y == 0 or h_tau == 0.0:
        s_seed = worlds.derive_world_seed(
            f"s1_o2_c{cls_y}", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{h_tau}"
        )
        sample = worlds.generate_spacetime_order(
            "flat",
            n_pts,
            4,
            "double_cone",
            s_seed,
            curvature=0.0,
            matched_flat_to_ds_h_tau=(h_tau if h_tau > 0.0 else None),
            backend="numpy",
            verify_poset=True,
        )
    else:
        s_seed = worlds.derive_world_seed(
            "s1_o2_ds", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{h_tau}"
        )
        sample = worlds.generate_spacetime_order(
            "ds",
            n_pts,
            4,
            "double_cone",
            s_seed,
            curvature=h_tau,
            backend="numpy",
            verify_poset=True,
        )
    p_seed = worlds.derive_world_seed(
        f"s1_perm_o2_c{cls_y}", n_pts, split_name, idx, extra=f"h{h_tau}"
    )
    inp = worlds.to_model_input(sample, p_seed, output_backend="numpy", verify_poset=False)
    rec = baselines.extract_poset_features(
        inp.adj, validate=True, include_spectra=include_spectra, backend="numpy"
    )
    return cls_y, rec, inp.adj


def _worker_gen_dim_item(args: tuple[int, str, int, str, str, int]) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Generate one O3 dimension spacetime order, permute, validate, and extract 35 features."""
    n_pts, fam, dim, region, split_name, idx = args
    rng = random.Random(
        worlds.derive_world_seed("s1_dim_cfg", n_pts, split_name, idx, dim=dim, region=region, extra=fam)
    )
    aspect = (
        worlds.SLAB_ASPECT_CHOICES[rng.randrange(len(worlds.SLAB_ASPECT_CHOICES))]
        if region == "slab"
        else worlds.DEFAULT_SLAB_ASPECT
    )
    curv = 0.0
    if fam == "ds":
        curv = worlds.DS_H_TAU_GRID[rng.randrange(len(worlds.DS_H_TAU_GRID))]
    elif fam == "ads":
        curv = worlds.ADS_CHI_GRID[rng.randrange(len(worlds.ADS_CHI_GRID))]
    s_seed = worlds.derive_world_seed(
        fam, n_pts, split_name, idx, dim=dim, region=region, extra=f"s1dim_c{curv}_a{aspect}"
    )
    sample = worlds.generate_spacetime_order(
        fam, n_pts, dim, region, s_seed, curvature=curv, aspect=aspect, backend="numpy", verify_poset=True
    )
    p_seed = worlds.derive_world_seed("s1_perm_dim", n_pts, split_name, idx, dim=dim, region=region, extra=fam)
    inp = worlds.to_model_input(sample, p_seed, output_backend="numpy", verify_poset=False)
    rec = baselines.extract_poset_features(inp.adj, validate=True, include_spectra=True, backend="numpy")
    meta = {
        "family": fam,
        "dim": int(dim),
        "region": region,
        "curvature": float(curv),
        "aspect": float(aspect),
        "f2": float(sample.f2),
        "seed": int(s_seed),
    }
    return meta, rec, inp.adj


def _worker_gen_trap4_pair(args: tuple[str, int, int, str]) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Generate one matched Trap-4 pair: (order-1a, order-1b twin) + 35-feature records."""
    fam_name, n_pts, idx, trap4_path = args
    t4 = load_trap4_twin_module(trap4_path)
    seed_1a = worlds.derive_world_seed(f"trap4_1a_{fam_name}", n_pts, "trap4", idx)
    perm_1a = worlds.derive_world_seed(f"trap4_1a_perm_{fam_name}", n_pts, "trap4", idx)
    seed_1b = worlds.derive_world_seed(f"trap4_1b_{fam_name}", n_pts, "trap4", idx)

    if fam_name == "flat_4d_double_cone":
        s_a = worlds.generate_spacetime_order(
            "flat",
            n_pts,
            4,
            "double_cone",
            seed_1a,
            curvature=0.0,
            matched_flat_to_ds_h_tau=1.0,
            backend="numpy",
            verify_poset=True,
        )
        t_b = t4.generate_trap4_twin("flat_4d_double_cone", n_pts, seed_1b, backend="numpy")
    elif fam_name == "ds_4d_double_cone":
        s_a = worlds.generate_spacetime_order(
            "ds", n_pts, 4, "double_cone", seed_1a, curvature=1.0, backend="numpy", verify_poset=True
        )
        t_b = t4.generate_trap4_twin("ds_4d_double_cone", n_pts, seed_1b, h_tau=1.0, backend="numpy")
    elif fam_name == "layered_3":
        s_a = worlds.generate_layered_order(
            n_pts, 3, seed_1a, matched=True, target_f2=0.10, backend="numpy", verify_poset=True
        )
        t_b = t4.generate_trap4_twin("layered_3", n_pts, seed_1b, target_f2=0.10, backend="numpy")
    else:
        raise Stage1PilotError(f"Unknown Trap-4 family: {fam_name!r}")

    inp_a = worlds.to_model_input(s_a, perm_1a, output_backend="numpy", verify_poset=False)
    adj_b = t_b.to_numpy().astype("uint8", copy=False)
    worlds.assert_valid_strict_poset(adj_b)
    rec_a = baselines.extract_poset_features(inp_a.adj, validate=True, include_spectra=True, backend="numpy")
    rec_b = baselines.extract_poset_features(adj_b, validate=True, include_spectra=True, backend="numpy")
    return rec_a, rec_b, inp_a.adj, adj_b


# ---------------------------------------------------------------------------
# Dataset Builders & Part 1 Trap 1-5 Verification
# ---------------------------------------------------------------------------
def _make_causal_sample_proxy(inp: worlds.ModelInputOrder, info: Mapping[str, Any]) -> worlds.CausalOrderSample:
    """Wrap a stripped stream item into a CausalOrderSample solely for Trap-1 statistical auditing."""
    return worlds.CausalOrderSample(
        n_elements=inp.n_elements,
        future_masks=None,
        adj=None,
        backend="numpy",
        label=int(info["label"]),
        family=str(info["family"]),
        dim=info.get("dim"),
        curvature=info.get("curvature"),
        region=info.get("region"),
        params={},
        seed=0,
        f2=float(info["f2"]),
        f3=0.0,
        is_shuffled=True,
    )


def audit_stream_traps(
    inputs: Sequence[worlds.ModelInputOrder],
    infos: Sequence[Mapping[str, Any]],
    *,
    split: str,
    n_pts: int,
) -> dict[str, Any]:
    """Run full Trap 1, 2, 3, and 5 verification on a balanced matched stream without swallowing leaks."""
    n_total = len(inputs)
    if n_total == 0 or len(infos) != n_total:
        raise Stage1PilotError("Empty or mismatched inputs/infos in audit_stream_traps")

    # Trap 5 (strict poset) + Trap 2 (metadata stripping) + Trap 3 (valid family/label)
    trap5_valid = 0
    trap5_failures: list[str] = []
    trap2_stripped_valid = 0
    trap3_valid = 0
    for idx, (inp, info) in enumerate(zip(inputs, infos)):
        try:
            worlds.assert_valid_strict_poset(inp.adj)
            trap5_valid += 1
        except Exception as exc:
            trap5_failures.append(f"idx={idx}:{exc}")
        worlds.assert_model_input_stripped(inp)
        trap2_stripped_valid += 1
        worlds.assert_valid_family_label(str(info["family"]), int(info["label"]))
        trap3_valid += 1

    # Trap 2 ordering leak (pooled + per-family, linear + folded + edge-gap bandwidth)
    families = [str(info["family"]) for info in infos]
    order_leak_rep = worlds.validate_no_order_leak(
        inputs, families=families, max_z_score=4.0, max_chi2_z=5.0, fail_closed=False
    )

    # Trap 1 matched f2 comparison (pooled + per-family) + nonlinear f2 separability audit
    sp_proxies = [_make_causal_sample_proxy(inp, info) for inp, info in zip(inputs, infos) if int(info["label"]) == 1]
    fk_proxies = [_make_causal_sample_proxy(inp, info) for inp, info in zip(inputs, infos) if int(info["label"]) == 0]
    sp_f2s = [s.f2 for s in sp_proxies]
    fk_f2s = [f.f2 for f in fk_proxies]
    tol = worlds.MAX_MATCHED_F2_TOL_LARGE_N if n_pts >= 1024 else worlds.MAX_MATCHED_F2_TOL_SMALL_N

    trap1_strict_passed = True
    trap1_error: str | None = None
    try:
        t1_rep = worlds.assert_trap1_matched_comparison(
            sp_proxies, fk_proxies, max_mean_f2_diff=tol, check_per_family=True
        )
    except worlds.OrderValidationError as exc:
        trap1_strict_passed = False
        trap1_error = str(exc)
        t1_rep = {}

    mean_sp = math.fsum(sp_f2s) / float(len(sp_f2s))
    mean_fk = math.fsum(fk_f2s) / float(len(fk_f2s))
    pooled_delta = abs(mean_sp - mean_fk)
    pooled_sep = worlds.audit_f2_distribution_separability(sp_f2s, fk_f2s, seed=STAGE1_SEED + n_pts)

    per_fake_family: dict[str, dict[str, Any]] = {}
    by_fk_fam: dict[str, list[float]] = {}
    for f in fk_proxies:
        by_fk_fam.setdefault(f.family, []).append(f.f2)
    for fam, vals in sorted(by_fk_fam.items()):
        mf = math.fsum(vals) / float(len(vals))
        df = abs(mean_sp - mf)
        sep_f = worlds.audit_f2_distribution_separability(sp_f2s, vals, seed=STAGE1_SEED + n_pts)
        per_fake_family[fam] = {
            "count": len(vals),
            "mean_f2": mf,
            "abs_delta_f2": df,
            "within_tol": bool(df <= tol),
            "linear_auc": sep_f["linear_auc"],
            "linear_auc_sym": sep_f["linear_auc_sym"],
            "hist_cv_auc": sep_f["hist_cv_auc"],
            "stump_cv_auc": sep_f["stump_cv_auc"],
            "nonlinear_max_auc": sep_f["nonlinear_max_auc"],
            "ks_stat": sep_f["ks_stat"],
        }

    per_space_family: dict[str, dict[str, Any]] = {}
    by_sp_fam: dict[str, list[float]] = {}
    for s in sp_proxies:
        by_sp_fam.setdefault(s.family, []).append(s.f2)
    for fam, vals in sorted(by_sp_fam.items()):
        per_space_family[fam] = {
            "count": len(vals),
            "mean_f2": math.fsum(vals) / float(len(vals)),
        }

    return {
        "split": split,
        "n_elements": int(n_pts),
        "n_total": n_total,
        "n_spacetime": len(sp_proxies),
        "n_fake": len(fk_proxies),
        "trap5_strict_poset": {
            "passed": len(trap5_failures) == 0,
            "n_valid": trap5_valid,
            "n_total": n_total,
            "failures": trap5_failures[:10],
        },
        "trap2_metadata_stripped": {
            "passed": trap2_stripped_valid == n_total,
            "n_valid": trap2_stripped_valid,
        },
        "trap2_order_leak": order_leak_rep,
        "trap3_valid_labels": {
            "passed": trap3_valid == n_total,
            "n_valid": trap3_valid,
        },
        "trap1_matched_f2": {
            "strict_passed": trap1_strict_passed,
            "error": trap1_error,
            "tolerance": tol,
            "mean_f2_spacetime": mean_sp,
            "mean_f2_fake": mean_fk,
            "abs_delta_f2_pooled": pooled_delta,
            "pooled_within_tol": bool(pooled_delta <= tol),
            "pooled_f2_separability": pooled_sep,
            "per_fake_family": per_fake_family,
            "per_spacetime_family": per_space_family,
            "guard_return_passed": bool(t1_rep.get("passed", False)),
        },
    }


def generate_stage1_spacetime_splits(
    *,
    train_counts: Mapping[int, int] = STAGE1_TRAIN_COUNTS,
    val_counts: Mapping[int, int] = STAGE1_VAL_COUNTS,
    workers: int = 8,
) -> dict[str, Any]:
    """Generate Stage-1 train & val matched causal-order pools, audit Traps 1-5, and extract 35 features."""
    t0 = time.perf_counter()
    data: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "val": {}}
    trap_audits: dict[str, Any] = {}
    all_ids: dict[str, list[str]] = {"train": [], "val": []}

    # Negative Trap-3 control (smooth-density flat must fail closed as label=0)
    trap3_neg_blocked = False
    try:
        worlds.assert_valid_family_label("uneven_flat", 0)
    except worlds.OrderValidationError:
        trap3_neg_blocked = True

    # Check ORDER-2 torch-backend bug non-destructively so Stage 1 logs it cleanly
    torch_backend_bug: dict[str, Any] = {"tested": False, "passed": True, "error": None}
    try:
        import torch as _t  # noqa: F401
        tiny = worlds.generate_spacetime_order("flat", 16, 4, "double_cone", 99, backend="numpy")
        torch_backend_bug["tested"] = True
        baselines.extract_poset_features(tiny.adj, validate=True, include_spectra=False, backend="torch")
    except ImportError:
        torch_backend_bug["tested"] = False
    except Exception as exc:
        torch_backend_bug["passed"] = False
        torch_backend_bug["error"] = f"{type(exc).__name__}: {exc}"

    spec_list = [
        ("train", int(n_pts), int(cnt), 101000 + int(n_pts))
        for n_pts, cnt in sorted(train_counts.items())
    ] + [
        ("val", int(n_pts), int(cnt), 201000 + int(n_pts))
        for n_pts, cnt in sorted(val_counts.items())
    ]

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for split, n_pts, total_cnt, batch_seed in spec_list:
            if total_cnt % 2 != 0:
                raise Stage1PilotError(f"Count must be even for 50/50 balance, got {total_cnt}")
            half = total_cnt // 2
            ts = time.perf_counter()
            _log(f"Part 1/2: generating {split} N={n_pts} ({total_cnt} balanced matched orders)...")
            items = list(
                worlds.iter_balanced_training_batch(
                    n_pts, half, split, batch_seed, matched=True, backend="numpy", verify_poset=True
                )
            )
            inputs = [inp for inp, _ in items]
            infos = [info for _, info in items]
            tg = time.perf_counter() - ts

            audit = audit_stream_traps(inputs, infos, split=split, n_pts=n_pts)
            trap_audits[f"{split}_N{n_pts}"] = audit
            t1_ok = audit["trap1_matched_f2"]["strict_passed"]
            t2_ok = audit["trap2_order_leak"]["passed"]
            _log(
                f"  -> {split} N={n_pts} gen={tg:.1f}s | Trap1_strict={t1_ok} "
                f"(pooled_df2={audit['trap1_matched_f2']['abs_delta_f2_pooled']:.5f}, "
                f"f2_nonlin_auc={audit['trap1_matched_f2']['pooled_f2_separability']['nonlinear_max_auc']:.4f}) | "
                f"Trap2_leak_pass={t2_ok} | Trap5={audit['trap5_strict_poset']['passed']}"
            )
            if not t1_ok:
                _log(f"  !! TRAP-1 FLAG ({split} N={n_pts}): {audit['trap1_matched_f2']['error']}")
            if not t2_ok:
                _log(
                    f"  !! TRAP-2 FLAG ({split} N={n_pts}): "
                    f"failed_families={audit['trap2_order_leak']['failed_families']}"
                )

            tf0 = time.perf_counter()
            adjs = [inp.adj for inp in inputs]
            recs = list(ex.map(_worker_extract_one, adjs, [True] * len(adjs), chunksize=max(1, len(adjs) // (workers * 2))))
            tf = time.perf_counter() - tf0
            _log(f"  -> {split} N={n_pts} extracted 35 features for {len(recs)} orders in {tf:.1f}s")

            # Permutation-invariance spot check on first order of each cell
            perm_check = baselines.assert_permutation_invariant(
                lambda a: baselines.extract_poset_features(a, validate=True, include_spectra=True, backend="numpy"),
                adjs[0],
                rng=STAGE1_SEED + n_pts,
                n_trials=3,
            )
            audit["order2_feature_perm_invariance"] = perm_check

            ids = [f"{split}|N{n_pts}|b{batch_seed}|i{i}" for i in range(len(adjs))]
            all_ids[split].extend(ids)
            data[split][n_pts] = {
                "adjs": adjs,
                "infos": infos,
                "records": recs,
                "labels": [int(info["label"]) for info in infos],
                "families": [str(info["family"]) for info in infos],
                "ids": ids,
                "gen_s": round(tg, 2),
                "feat_s": round(tf, 2),
            }

    disjoint_rep = baselines.assert_disjoint_splits(all_ids["train"], all_ids["val"], context="stage1_train_vs_val")
    return {
        "data": data,
        "trap_audits": trap_audits,
        "trap3_negative_control_blocked": trap3_neg_blocked,
        "disjoint_splits": disjoint_rep,
        "order2_torch_backend_probe": torch_backend_bug,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 2: ORDER-2 Simple Baselines & Controls (Spacetime, O3 Dim, O2 Curvature)
# ---------------------------------------------------------------------------
def run_part2_spacetime_baselines(split_bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fit & evaluate all ORDER-2 simple models + Trivial + Shuffled-label controls on Stage-1 train/val."""
    t0 = time.perf_counter()
    data = split_bundle["data"]

    train_recs: list[dict[str, Any]] = []
    train_y: list[int] = []
    train_fams: list[str] = []
    for n_pts in sorted(data["train"].keys()):
        cell = data["train"][n_pts]
        train_recs.extend(cell["records"])
        train_y.extend(cell["labels"])
        train_fams.extend(cell["families"])

    x_tr_full = baselines.select_feature_matrix(train_recs, baselines.FULL_FEATURE_NAMES)
    x_tr_pat = baselines.select_feature_matrix(train_recs, baselines.PATTERN_FEATURE_NAMES)

    # Fit all 4 simple models strictly on Stage-1 train
    _log(f"Part 2 (spacetime): fitting ORDER-2 models on {len(train_y)} train orders (35 features)...")
    logreg = baselines.LogisticRegressionL2(l2=1e-2, max_iter=100).fit(x_tr_full, train_y)
    assert logreg.scaler_ is not None
    scaler_guard = baselines.assert_scaler_fit_on_train_only(logreg.scaler_, x_tr_full)

    tree = baselines.SmallDecisionTree(task="classification", max_depth=4).fit(x_tr_full, train_y)
    boosted = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr_full, train_y)
    sparse = baselines.SparsePatternRuleSelector(
        task="binary", max_patterns=6, l2=1e-2, cv_folds=5, seed=STAGE1_SEED
    ).fit(x_tr_pat, train_y, pattern_names=baselines.PATTERN_FEATURE_NAMES)

    # Trivial feature models fit strictly on train (N, f_2, links_per_event)
    x_tr_triv = baselines.select_feature_matrix(train_recs, baselines.TRIVIAL_FEATURE_NAMES)
    triv_logreg = baselines.LogisticRegressionL2(l2=1e-2).fit(x_tr_triv, train_y)
    triv_boosted = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr_triv, train_y)

    def _eval_on_subset(recs: Sequence[Mapping[str, Any]], ys: Sequence[int], fams: Sequence[str]) -> dict[str, Any]:
        xf = baselines.select_feature_matrix(recs, baselines.FULL_FEATURE_NAMES)
        xp = baselines.select_feature_matrix(recs, baselines.PATTERN_FEATURE_NAMES)
        xt = baselines.select_feature_matrix(recs, baselines.TRIVIAL_FEATURE_NAMES)

        def _p1(proba: Sequence[Sequence[float]]) -> list[float]:
            return [float(pr[1]) - 0.5 for pr in proba]

        return {
            "logistic_l2_35": evaluate_binary_predictions(ys, _p1(logreg.predict_proba(xf)), threshold=0.0, families=fams),
            "decision_tree_d4": evaluate_binary_predictions(ys, _p1(tree.predict_proba(xf)), threshold=0.0, families=fams),
            "boosted_stumps_16": evaluate_binary_predictions(ys, _p1(boosted.predict_proba(xf)), threshold=0.0, families=fams),
            "sparse_pattern_le6": evaluate_binary_predictions(ys, _p1(sparse.predict_proba(xp)), threshold=0.0, families=fams),
            "trivial_logistic_3": evaluate_binary_predictions(ys, _p1(triv_logreg.predict_proba(xt)), threshold=0.0, families=fams),
            "trivial_boosted_3": evaluate_binary_predictions(ys, _p1(triv_boosted.predict_proba(xt)), threshold=0.0, families=fams),
        }

    val_per_size: dict[str, Any] = {}
    val_all_recs: list[dict[str, Any]] = []
    val_all_y: list[int] = []
    val_all_fams: list[str] = []
    for n_pts in sorted(data["val"].keys()):
        cell = data["val"][n_pts]
        val_per_size[f"N{n_pts}"] = _eval_on_subset(cell["records"], cell["labels"], cell["families"])
        val_all_recs.extend(cell["records"])
        val_all_y.extend(cell["labels"])
        val_all_fams.extend(cell["families"])

    val_pooled = _eval_on_subset(val_all_recs, val_all_y, val_all_fams)

    # Also run official run_trivial_feature_control wrapper on pooled val (and N=1024)
    trivial_ctrl_pooled = baselines.run_trivial_feature_control(
        train_recs, train_y, val_all_recs, val_all_y, task="binary", model_kind="boosted"
    )
    trivial_ctrl_pooled.pop("predictions", None)

    # From-scratch shuffled-label control (ORDER-2 LogisticRegressionL2 + BoostedStumpsEnsemble)
    x_va_full = baselines.select_feature_matrix(val_all_recs, baselines.FULL_FEATURE_NAMES)
    shuf_logreg = baselines.run_shuffled_label_control(
        x_tr_full,
        train_y,
        x_va_full,
        val_all_y,
        lambda: baselines.LogisticRegressionL2(l2=1e-2, max_iter=80),
        seed=STAGE1_SEED + 7,
        n_shuffles=5,
        chance_level=0.5,
        n_boot=1000,
        strict=False,
    )
    shuf_boosted = baselines.run_shuffled_label_control(
        x_tr_full,
        train_y,
        x_va_full,
        val_all_y,
        lambda: baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2),
        seed=STAGE1_SEED + 19,
        n_shuffles=5,
        chance_level=0.5,
        n_boot=1000,
        strict=False,
    )

    _log(
        f"  -> ORDER-2 spacetime val(N=1024): logreg={val_per_size['N1024']['logistic_l2_35']['accuracy']:.4f}, "
        f"tree={val_per_size['N1024']['decision_tree_d4']['accuracy']:.4f}, "
        f"boosted={val_per_size['N1024']['boosted_stumps_16']['accuracy']:.4f}, "
        f"sparse={val_per_size['N1024']['sparse_pattern_le6']['accuracy']:.4f} "
        f"(patterns={sparse.selected_names_}), triv_boost={val_per_size['N1024']['trivial_boosted_3']['accuracy']:.4f}"
    )

    return {
        "scaler_train_only_guard": scaler_guard,
        "sparse_selected_patterns": list(sparse.selected_names_),
        "sparse_rule": sparse.export_sparse_rule(),
        "val_per_size": val_per_size,
        "val_pooled": val_pooled,
        "trivial_control_wrapper": trivial_ctrl_pooled,
        "shuffled_label_controls": {
            "logistic_l2_35": shuf_logreg,
            "boosted_stumps_16": shuf_boosted,
        },
        "fitted_models": {
            "logistic_l2_35": logreg,
            "boosted_stumps_16": boosted,
            "sparse_pattern_le6": sparse,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_part2_o3_dimension(
    *,
    n_pts: int = 256,
    train_per_cell: int = 25,
    unseen_per_cell: int = 20,
    in_region_per_cell: int = 10,
    workers: int = 8,
) -> dict[str, Any]:
    """Generate O3 N=256 dimension datasets (held-out unseen regions) and run ORDER-2 baselines."""
    t0 = time.perf_counter()
    fams = ("flat", "ds", "ads")
    dims = worlds.TRAIN_DIMS

    def _build_tasks(regions: Sequence[str], split_name: str, per_cell: int) -> list[tuple[int, str, int, str, str, int]]:
        tasks = []
        for fam in fams:
            for reg in regions:
                for dim in dims:
                    for i in range(per_cell):
                        tasks.append((int(n_pts), fam, int(dim), reg, split_name, i))
        return tasks

    tr_tasks = _build_tasks(STAGE1_O3_TRAIN_REGIONS, "train", train_per_cell)
    un_tasks = _build_tasks(STAGE1_O3_UNSEEN_REGIONS, "val", unseen_per_cell)
    ir_tasks = _build_tasks(STAGE1_O3_TRAIN_REGIONS, "val", in_region_per_cell)
    _log(
        f"Part 2 (O3 dim N={n_pts}): generating train={len(tr_tasks)} {STAGE1_O3_TRAIN_REGIONS}, "
        f"val_unseen={len(un_tasks)} {STAGE1_O3_UNSEEN_REGIONS}, val_in_region={len(ir_tasks)}..."
    )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        tr_out = list(ex.map(_worker_gen_dim_item, tr_tasks, chunksize=8))
        un_out = list(ex.map(_worker_gen_dim_item, un_tasks, chunksize=8))
        ir_out = list(ex.map(_worker_gen_dim_item, ir_tasks, chunksize=8))

    def _unpack(items: Sequence[tuple[dict[str, Any], dict[str, Any], Any]]) -> dict[str, Any]:
        metas = [x[0] for x in items]
        recs = [x[1] for x in items]
        adjs = [x[2] for x in items]
        ys = [float(m["dim"]) for m in metas]
        return {"metas": metas, "records": recs, "adjs": adjs, "dims": ys}

    ds_tr = _unpack(tr_out)
    ds_un = _unpack(un_out)
    ds_ir = _unpack(ir_out)

    x_tr = baselines.select_feature_matrix(ds_tr["records"], baselines.FULL_FEATURE_NAMES)
    x_un = baselines.select_feature_matrix(ds_un["records"], baselines.FULL_FEATURE_NAMES)
    x_ir = baselines.select_feature_matrix(ds_ir["records"], baselines.FULL_FEATURE_NAMES)
    x_tr_f2 = baselines.select_feature_matrix(ds_tr["records"], ("pair_fraction",))
    x_un_f2 = baselines.select_feature_matrix(ds_un["records"], ("pair_fraction",))
    x_tr_pat = baselines.select_feature_matrix(ds_tr["records"], baselines.PATTERN_FEATURE_NAMES)
    x_un_pat = baselines.select_feature_matrix(ds_un["records"], baselines.PATTERN_FEATURE_NAMES)

    ridge = baselines.RidgeRegressionL2(l2=1e-2).fit(x_tr, ds_tr["dims"])
    tree_r = baselines.SmallDecisionTree(task="regression", max_depth=4).fit(x_tr, ds_tr["dims"])
    boost_r = baselines.BoostedStumpsEnsemble(task="regression", n_estimators=16, max_depth=2).fit(x_tr, ds_tr["dims"])
    sparse_r = baselines.SparsePatternRuleSelector(
        task="regression", max_patterns=6, l2=1e-2, cv_folds=5, seed=STAGE1_SEED
    ).fit(x_tr_pat, ds_tr["dims"], pattern_names=baselines.PATTERN_FEATURE_NAMES)
    f2_tree = baselines.SmallDecisionTree(task="regression", max_depth=4).fit(x_tr_f2, ds_tr["dims"])
    f2_boost = baselines.BoostedStumpsEnsemble(task="regression", n_estimators=16, max_depth=2).fit(x_tr_f2, ds_tr["dims"])

    def _summarize_o3(preds: Sequence[float], ds_eval: Mapping[str, Any]) -> dict[str, Any]:
        true_d = ds_eval["dims"]
        mm_raw = [float(r["myrheim_meyer_dim"]) for r in ds_eval["records"]]
        mm_clamp = [max(2.0, min(5.0, v)) for v in mm_raw]
        vs_raw = baselines.evaluate_o3_dimension_mae(true_d, preds, mm_raw, n_boot=2000, seed=STAGE1_BOOTSTRAP_SEED)
        vs_clamp = baselines.evaluate_o3_dimension_mae(true_d, preds, mm_clamp, n_boot=2000, seed=STAGE1_BOOTSTRAP_SEED)
        per_region: dict[str, float] = {}
        by_reg: dict[str, list[float]] = {}
        by_dim: dict[str, list[float]] = {}
        for m, p, y in zip(ds_eval["metas"], preds, true_d):
            err = abs(float(p) - float(y))
            by_reg.setdefault(str(m["region"]), []).append(err)
            by_dim.setdefault(f"d{int(y)}", []).append(err)
        for k, errs in sorted(by_reg.items()):
            per_region[k] = sum(errs) / float(len(errs))
        per_dim = {k: sum(errs) / float(len(errs)) for k, errs in sorted(by_dim.items())}
        return {
            "mae": vs_raw["model_mae"],
            "mae_ci95": vs_raw["model_mae_ci95"],
            "mm_raw_mae": vs_raw["myrheim_meyer_mae"],
            "ratio_vs_mm_raw": vs_raw["mae_ratio"],
            "ratio_vs_mm_raw_ci95": vs_raw["mae_ratio_ci95"],
            "mm_clamped_mae": vs_clamp["myrheim_meyer_mae"],
            "ratio_vs_mm_clamped": vs_clamp["mae_ratio"],
            "ratio_vs_mm_clamped_ci95": vs_clamp["mae_ratio_ci95"],
            "passes_o3_raw_and_clamped_point": bool(vs_raw["passes_o3_point"] and vs_clamp["passes_o3_point"]),
            "per_region_mae": per_region,
            "per_dim_mae": per_dim,
        }

    mm_raw_un = [float(r["myrheim_meyer_dim"]) for r in ds_un["records"]]
    mm_clamp_un = [max(2.0, min(5.0, v)) for v in mm_raw_un]
    const_un = [3.5] * len(ds_un["dims"])

    unseen_metrics = {
        "mm_raw": _summarize_o3(mm_raw_un, ds_un),
        "mm_clamped_2_5": _summarize_o3(mm_clamp_un, ds_un),
        "constant_3_5": _summarize_o3(const_un, ds_un),
        "f2_only_tree": _summarize_o3(f2_tree.predict(x_un_f2), ds_un),
        "f2_only_boosted": _summarize_o3(f2_boost.predict(x_un_f2), ds_un),
        "ridge_l2_35": _summarize_o3(ridge.predict(x_un), ds_un),
        "decision_tree_d4_35": _summarize_o3(tree_r.predict(x_un), ds_un),
        "boosted_stumps_16_35": _summarize_o3(boost_r.predict(x_un), ds_un),
        "sparse_pattern_le6": _summarize_o3(sparse_r.predict(x_un_pat), ds_un),
    }
    in_region_metrics = {
        "mm_raw": _summarize_o3([float(r["myrheim_meyer_dim"]) for r in ds_ir["records"]], ds_ir),
        "mm_clamped_2_5": _summarize_o3([max(2.0, min(5.0, float(r["myrheim_meyer_dim"]))) for r in ds_ir["records"]], ds_ir),
        "ridge_l2_35": _summarize_o3(ridge.predict(x_ir), ds_ir),
        "boosted_stumps_16_35": _summarize_o3(boost_r.predict(x_ir), ds_ir),
    }

    _log(
        f"  -> O3 unseen ({STAGE1_O3_UNSEEN_REGIONS}): mm_raw={unseen_metrics['mm_raw']['mae']:.4f}, "
        f"mm_clamped={unseen_metrics['mm_clamped_2_5']['mae']:.4f}, "
        f"f2_boost={unseen_metrics['f2_only_boosted']['mae']:.4f}, "
        f"ridge35={unseen_metrics['ridge_l2_35']['mae']:.4f}, "
        f"boost35={unseen_metrics['boosted_stumps_16_35']['mae']:.4f}"
    )

    return {
        "n_elements": int(n_pts),
        "train_regions": list(STAGE1_O3_TRAIN_REGIONS),
        "unseen_regions": list(STAGE1_O3_UNSEEN_REGIONS),
        "n_train": len(ds_tr["dims"]),
        "n_val_unseen": len(ds_un["dims"]),
        "n_val_in_region": len(ds_ir["dims"]),
        "sparse_selected_patterns": list(sparse_r.selected_names_),
        "unseen_region_metrics": unseen_metrics,
        "in_region_metrics": in_region_metrics,
        "datasets": {"train": ds_tr, "val_unseen": ds_un, "val_in_region": ds_ir},
        "fitted_models": {"ridge_l2_35": ridge, "boosted_stumps_16_35": boost_r},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def generate_o2_eval_split_for_size(
    n_pts: int,
    *,
    m_cal: int = 100,
    m_test: int = 200,
    h_tau: float = 1.0,
    include_spectra: bool = True,
    workers: int = 8,
    split_prefix: str = "",
) -> dict[str, Any]:
    """Generate strictly disjoint O2 cal & test orders + 35-feature records for one size N."""
    cal_split = f"{split_prefix}cal"
    test_split = f"{split_prefix}test"
    cal_tasks = [(int(n_pts), c, cal_split, i, float(h_tau), bool(include_spectra)) for c in (0, 1) for i in range(int(m_cal))]
    test_tasks = [(int(n_pts), c, test_split, i, float(h_tau), bool(include_spectra)) for c in (0, 1) for i in range(int(m_test))]

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        cal_res = list(ex.map(_worker_gen_o2_item, cal_tasks, chunksize=max(1, len(cal_tasks) // (workers * 2))))
        test_res = list(ex.map(_worker_gen_o2_item, test_tasks, chunksize=max(1, len(test_tasks) // (workers * 2))))

    return {
        "n_elements": int(n_pts),
        "h_tau": float(h_tau),
        "cal_y": [x[0] for x in cal_res],
        "cal_recs": [x[1] for x in cal_res],
        "cal_adjs": [x[2] for x in cal_res],
        "test_y": [x[0] for x in test_res],
        "test_recs": [x[1] for x in test_res],
        "test_adjs": [x[2] for x in test_res],
    }


def evaluate_o2_baselines_for_size(o2_split: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate f_2 (MAP-4b), s_{1/4}, ORDER-2 LogisticRegressionL2 (35), BoostedStumpsEnsemble (35), and Sparse <=6 on one O2 size."""
    cal_y = o2_split["cal_y"]
    test_y = o2_split["test_y"]
    cal_recs = o2_split["cal_recs"]
    test_recs = o2_split["test_recs"]

    # 1. f_2 alone (exact MAP-4b baseline)
    cal_f2 = [float(r["pair_fraction"]) for r in cal_recs]
    test_f2 = [float(r["pair_fraction"]) for r in test_recs]
    tau_f2, cal_bacc_f2 = calibrate_scalar_threshold(cal_f2, cal_y)
    pred_f2 = [1 if v > tau_f2 else 0 for v in test_f2]
    rep_f2 = baselines.evaluate_o2_map4b_accuracy(test_y, pred_f2)
    rep_f2["cal_threshold"] = tau_f2
    rep_f2["cal_balanced_acc"] = cal_bacc_f2
    rep_f2["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(test_f2, test_y) if y == 0],
        [s for s, y in zip(test_f2, test_y) if y == 1],
    )

    # 2. s_{1/4} alone (determine orientation strictly on cal!)
    cal_s14 = [float(r["s_quarter"]) for r in cal_recs]
    test_s14 = [float(r["s_quarter"]) for r in test_recs]
    mu0_s = sum(v for v, y in zip(cal_s14, cal_y) if y == 0) / float(max(1, cal_y.count(0)))
    mu1_s = sum(v for v, y in zip(cal_s14, cal_y) if y == 1) / float(max(1, cal_y.count(1)))
    sgn_s = 1.0 if mu1_s >= mu0_s else -1.0
    cal_s14_o = [sgn_s * v for v in cal_s14]
    test_s14_o = [sgn_s * v for v in test_s14]
    tau_s14, cal_bacc_s14 = calibrate_scalar_threshold(cal_s14_o, cal_y)
    pred_s14 = [1 if v > tau_s14 else 0 for v in test_s14_o]
    rep_s14 = baselines.evaluate_o2_map4b_accuracy(test_y, pred_s14)
    rep_s14["cal_threshold"] = tau_s14
    rep_s14["cal_sign"] = sgn_s
    rep_s14["cal_balanced_acc"] = cal_bacc_s14
    rep_s14["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(test_s14_o, test_y) if y == 0],
        [s for s, y in zip(test_s14_o, test_y) if y == 1],
    )

    # 3. Full 35-feature LogisticRegressionL2 (l2=0.1 and l2=1.0 fit strictly on cal)
    x_cal = baselines.select_feature_matrix(cal_recs, baselines.FULL_FEATURE_NAMES)
    x_test = baselines.select_feature_matrix(test_recs, baselines.FULL_FEATURE_NAMES)
    lr_01 = baselines.LogisticRegressionL2(l2=0.1, max_iter=100).fit(x_cal, cal_y)
    p_lr01 = [pr[1] for pr in lr_01.predict_proba(x_test)]
    rep_lr01 = baselines.evaluate_o2_map4b_accuracy(test_y, [1 if p > 0.5 else 0 for p in p_lr01])
    rep_lr01["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(p_lr01, test_y) if y == 0],
        [s for s, y in zip(p_lr01, test_y) if y == 1],
    )

    lr_10 = baselines.LogisticRegressionL2(l2=1.0, max_iter=100).fit(x_cal, cal_y)
    p_lr10 = [pr[1] for pr in lr_10.predict_proba(x_test)]
    rep_lr10 = baselines.evaluate_o2_map4b_accuracy(test_y, [1 if p > 0.5 else 0 for p in p_lr10])
    rep_lr10["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(p_lr10, test_y) if y == 0],
        [s for s, y in zip(p_lr10, test_y) if y == 1],
    )

    # 4. Full 35-feature BoostedStumpsEnsemble (fit strictly on cal)
    bst = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_cal, cal_y)
    p_bst = [pr[1] for pr in bst.predict_proba(x_test)]
    rep_bst = baselines.evaluate_o2_map4b_accuracy(test_y, [1 if p > 0.5 else 0 for p in p_bst])
    rep_bst["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(p_bst, test_y) if y == 0],
        [s for s, y in zip(p_bst, test_y) if y == 1],
    )

    # 5. Sparse <=6-pattern rule selector on 3/4-poset motifs alone (fit strictly on cal)
    x_cal_pat = baselines.select_feature_matrix(cal_recs, baselines.PATTERN_FEATURE_NAMES)
    x_test_pat = baselines.select_feature_matrix(test_recs, baselines.PATTERN_FEATURE_NAMES)
    sp_o2 = baselines.SparsePatternRuleSelector(
        task="binary", max_patterns=6, l2=0.1, cv_folds=5, seed=STAGE1_SEED + int(o2_split["n_elements"])
    ).fit(x_cal_pat, cal_y, pattern_names=baselines.PATTERN_FEATURE_NAMES)
    p_sp = [pr[1] for pr in sp_o2.predict_proba(x_test_pat)]
    rep_sp = baselines.evaluate_o2_map4b_accuracy(test_y, [1 if p > 0.5 else 0 for p in p_sp])
    rep_sp["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(p_sp, test_y) if y == 0],
        [s for s, y in zip(p_sp, test_y) if y == 1],
    )
    rep_sp["selected_patterns"] = list(sp_o2.selected_names_)

    # 6. Full 21 3-/4-poset motif bank LogisticRegressionL2 (l2=1.0, fit strictly on cal)
    lr_pat = baselines.LogisticRegressionL2(l2=1.0, max_iter=100).fit(x_cal_pat, cal_y)
    p_lr_pat = [pr[1] for pr in lr_pat.predict_proba(x_test_pat)]
    rep_lr_pat = baselines.evaluate_o2_map4b_accuracy(test_y, [1 if p > 0.5 else 0 for p in p_lr_pat])
    rep_lr_pat["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(p_lr_pat, test_y) if y == 0],
        [s for s, y in zip(p_lr_pat, test_y) if y == 1],
    )

    return {
        "n_elements": int(o2_split["n_elements"]),
        "m_cal_per_class": len(cal_y) // 2,
        "m_test_per_class": len(test_y) // 2,
        "f2_map4b": rep_f2,
        "s_quarter": rep_s14,
        "logistic_l2_0p1_35": rep_lr01,
        "logistic_l2_1p0_35": rep_lr10,
        "boosted_stumps_16_35": rep_bst,
        "sparse_patterns_le6": rep_sp,
        "logistic_l2_1p0_patterns21": rep_lr_pat,
        "correct_flags": {
            "f2_map4b": [1 if p == y else 0 for p, y in zip(pred_f2, test_y)],
            "s_quarter": [1 if p == y else 0 for p, y in zip(pred_s14, test_y)],
            "logistic_l2_0p1_35": [1 if (1 if p > 0.5 else 0) == y else 0 for p, y in zip(p_lr01, test_y)],
            "logistic_l2_1p0_35": [1 if (1 if p > 0.5 else 0) == y else 0 for p, y in zip(p_lr10, test_y)],
            "boosted_stumps_16_35": [1 if (1 if p > 0.5 else 0) == y else 0 for p, y in zip(p_bst, test_y)],
            "sparse_patterns_le6": [1 if (1 if p > 0.5 else 0) == y else 0 for p, y in zip(p_sp, test_y)],
            "logistic_l2_1p0_patterns21": [1 if (1 if p > 0.5 else 0) == y else 0 for p, y in zip(p_lr_pat, test_y)],
        },
    }


# ---------------------------------------------------------------------------
# Part 3: ORDER-3 Neural Training & Evaluation (GPU RTX 5090)
# ---------------------------------------------------------------------------
def _permute_tensor_batch(adj_t: Any, rng: random.Random) -> Any:
    """Apply an independent uniform vertex permutation to each order in a [B, N, N] tensor."""
    import torch

    bsz, n_pts, _ = adj_t.shape
    dev = adj_t.device
    out = torch.empty_like(adj_t)
    for i in range(bsz):
        perm = list(range(n_pts))
        rng.shuffle(perm)
        idx = torch.tensor(perm, dtype=torch.long, device=dev)
        out[i] = adj_t[i].index_select(0, idx).index_select(1, idx)
    return out


def _score_adj_list_with_model(
    model: Any,
    adjs: Sequence[Any],
    *,
    output_key: str,
    batch_size: int = 8,
    device: Any = None,
) -> list[float]:
    """Run eval-mode inference on a list of same-N adjacency arrays (zero batch leakage)."""
    import torch

    dev = device if device is not None else models._resolve_device()
    was_training = bool(model.training)
    model.eval()
    scores: list[float] = []
    try:
        with torch.no_grad():
            n_items = len(adjs)
            for start in range(0, n_items, max(1, int(batch_size))):
                chunk = adjs[start : start + int(batch_size)]
                tensors = [
                    (a.to(device=dev, dtype=torch.uint8) if models._is_torch_tensor(a) else torch.as_tensor(a, dtype=torch.uint8, device=dev))
                    for a in chunk
                ]
                batch_t = torch.stack(tensors, dim=0)
                out = model(batch_t)[output_key].detach().cpu().tolist()
                scores.extend(float(v) for v in out)
    finally:
        if was_training:
            model.train(True)
    return scores


def train_model_on_pool(
    *,
    arch: str,
    task: str,
    train_pools_by_n: Mapping[int, tuple[Sequence[Any], Sequence[float]]],
    val_adjs: Sequence[Any],
    val_targets: Sequence[float],
    steps: int,
    batch_size_by_n: Mapping[int, int],
    seed: int,
    lr: float,
    ckpt_path: Path,
    device: Any,
    eval_every: int = 50,
    shuffle_train_labels: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Train an ORDER-3 model on an in-memory multi-size pool with pre/post guards and checkpointing."""
    import torch

    t0 = time.perf_counter()
    models._set_all_seeds(seed)
    model = models.build_order_model(arch).to(device=device)
    out_key = models._task_output_key(task)
    higher_is_better = task != "dim"

    # Prepare pools (optional from-scratch shuffled labels for O5 control!)
    rng = random.Random(int(seed))
    sizes = sorted(train_pools_by_n.keys())
    pools: dict[int, tuple[list[Any], list[float], list[int], list[int]]] = {}
    for n_pts in sizes:
        adjs_n = list(train_pools_by_n[n_pts][0])
        ys_n = [float(v) for v in train_pools_by_n[n_pts][1]]
        if shuffle_train_labels:
            rng.shuffle(ys_n)
        idx0 = [i for i, y in enumerate(ys_n) if y < 0.5]
        idx1 = [i for i, y in enumerate(ys_n) if y >= 0.5]
        pools[n_pts] = (adjs_n, ys_n, idx0, idx1)

    # Pre-training fail-closed guards (BatchNorm, param budget, perm & C10 batch invariance)
    probe_n = max(n for n in sizes if n <= 512) if any(n <= 512 for n in sizes) else sizes[0]
    probe_adjs = [torch.as_tensor(a, dtype=torch.uint8, device=device) for a in pools[probe_n][0][:4]]
    probe_batch = torch.stack(probe_adjs, dim=0)
    pre_guards = models.run_all_model_guards(model, probe_batch, max_params=models.MAX_PARAM_BUDGET, seed=seed, n_perms=10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    warmup = min(max(5, steps // 15), max(1, steps // 4))

    def _lr_fn(cur_s: int) -> float:
        if cur_s < warmup:
            return float(cur_s + 1) / float(max(1, warmup))
        prog = max(0.0, min(1.0, float(cur_s - warmup) / float(max(1, steps - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    best_metric: float | None = None
    best_step = 0
    best_sha = ""
    train_losses: list[float] = []
    val_hist: list[dict[str, Any]] = []

    val_bsz = 8 if len(val_adjs) > 0 and len(val_adjs[0]) <= 512 else 4

    for step in range(1, int(steps) + 1):
        n_pts = sizes[(step - 1) % len(sizes)]
        adjs_n, ys_n, idx0, idx1 = pools[n_pts]
        bsz = int(batch_size_by_n.get(n_pts, 8))
        if task != "dim" and idx0 and idx1:
            half = max(1, bsz // 2)
            chosen = [idx0[rng.randrange(len(idx0))] for _ in range(half)] + [
                idx1[rng.randrange(len(idx1))] for _ in range(half)
            ]
            rng.shuffle(chosen)
        else:
            chosen = [rng.randrange(len(adjs_n)) for _ in range(bsz)]

        batch_t = torch.stack([torch.as_tensor(adjs_n[i], dtype=torch.uint8, device=device) for i in chosen], dim=0)
        batch_t = _permute_tensor_batch(batch_t, rng)
        y_t = torch.tensor([ys_n[i] for i in chosen], dtype=torch.float32, device=device)

        model.train(True)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch_t)
        loss = models._compute_task_loss(task, out, y_t)
        if not bool(torch.isfinite(loss).item()):
            raise Stage1PilotError(f"Non-finite loss for arch={arch} task={task} at step={step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_losses.append(float(loss.item()))

        if (step % int(eval_every) == 0) or (step == int(steps)):
            preds = _score_adj_list_with_model(model, val_adjs, output_key=out_key, batch_size=val_bsz, device=device)
            if task == "dim":
                metric = sum(abs(p - float(y)) for p, y in zip(preds, val_targets)) / float(len(val_targets))
            else:
                metric = sum(
                    1 for p, y in zip(preds, val_targets) if (1 if p > 0.0 else 0) == (1 if float(y) >= 0.5 else 0)
                ) / float(len(val_targets))
            val_hist.append({"step": step, "metric": float(metric), "train_loss": float(loss.item())})
            improved = (
                best_metric is None
                or (higher_is_better and metric > best_metric)
                or ((not higher_is_better) and metric < best_metric)
            )
            if improved:
                best_metric = float(metric)
                best_step = step
                best_sha = models.save_order_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    total_steps=int(steps),
                    arch=arch,
                    task=task,
                    sizes=sizes,
                    batch_size=max(batch_size_by_n.values()),
                    seed=int(seed),
                    model_kwargs={},
                    train_loss_hist=[],
                    val_metrics=val_hist,
                    best_val_metric=best_metric,
                )
            _log(
                f"  [train] arch={arch} task={task} shuf={shuffle_train_labels} step={step}/{steps} "
                f"loss={loss.item():.4f} val={'mae' if task == 'dim' else 'acc'}={metric:.4f} best={best_metric:.4f}"
            )

    # Reload best checkpoint and run mandatory POST-training guards
    best_model, _ = models.load_order_checkpoint(ckpt_path, device=str(device))
    best_model.eval()
    post_guards = models.run_all_model_guards(
        best_model, probe_batch, max_params=models.MAX_PARAM_BUDGET, seed=seed + 1, n_perms=10
    )
    total_params, trainable_params = models.count_model_parameters(best_model)

    rep = {
        "arch": arch,
        "arch_class": models.ARCH_CLASS_NAMES[arch],
        "arch_group": models.ARCH_GROUPS[arch],
        "task": task,
        "shuffled_labels": bool(shuffle_train_labels),
        "sizes": list(sizes),
        "steps": int(steps),
        "best_step": int(best_step),
        "best_val_selection_metric": best_metric,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "param_count": total_params,
        "trainable_param_count": trainable_params,
        "ckpt_filename": ckpt_path.name,
        "ckpt_sha256": best_sha or compute_file_sha256(ckpt_path),
        "pre_guards": pre_guards,
        "post_guards": post_guards,
        "val_history": val_hist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return best_model, rep


def train_o2_model_streaming(
    *,
    arch: str,
    sizes: Sequence[int] = (512, 1024, 1650),
    steps: int = 360,
    batch_size_by_n: Mapping[int, int] | None = None,
    seed: int = STAGE1_SEED,
    lr: float = 3e-4,
    ckpt_path: Path,
    device: Any,
    eval_every: int = 60,
) -> tuple[Any, dict[str, Any]]:
    """Train an ORDER-3 curvature_o2 model on fresh on-the-fly 4D equal-volume flat vs dS batches."""
    import torch

    t0 = time.perf_counter()
    models._set_all_seeds(seed)
    model = models.build_order_model(arch).to(device=device)
    sizes_t = tuple(int(s) for s in sizes)
    bsz_map = dict(batch_size_by_n or {512: 8, 1024: 4, 1650: 2})

    # Fixed strictly disjoint val-selection batch at N=1024 (64 orders) so cal & test stay 100% untouched
    val_adjs_list: list[Any] = []
    val_ys_list: list[float] = []
    for b_idx in range(16):
        adj_v, y_v, _ = models._generate_task_batch(
            "curvature_o2", 1024, 4, "val", 209001 + b_idx, torch.device("cpu"), verify_poset=(b_idx == 0)
        )
        for i in range(int(adj_v.shape[0])):
            val_adjs_list.append(adj_v[i].numpy())
            val_ys_list.append(float(y_v[i].item()))

    probe_adj, _, _ = models._generate_task_batch("curvature_o2", 512, 4, "val", 209991, device, verify_poset=True)
    pre_guards = models.run_all_model_guards(model, probe_adj, max_params=models.MAX_PARAM_BUDGET, seed=seed, n_perms=10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    warmup = min(max(5, steps // 15), max(1, steps // 4))

    def _lr_fn(cur_s: int) -> float:
        if cur_s < warmup:
            return float(cur_s + 1) / float(max(1, warmup))
        prog = max(0.0, min(1.0, float(cur_s - warmup) / float(max(1, steps - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    best_auc: float | None = None
    best_step = 0
    best_sha = ""
    val_hist: list[dict[str, Any]] = []
    train_losses: list[float] = []
    val_bsz = 2 if arch == "transformer" else 4

    for step in range(1, int(steps) + 1):
        n_pts = sizes_t[(step - 1) % len(sizes_t)]
        bsz = int(bsz_map.get(n_pts, 2))
        step_seed = 105001 + (int(seed) % 1000) * 1000 + step
        adj_b, y_b, _ = models._generate_task_batch(
            "curvature_o2", n_pts, bsz, "train", step_seed, device, verify_poset=(step == 1)
        )
        model.train(True)
        optimizer.zero_grad(set_to_none=True)
        out = model(adj_b)
        loss = models._compute_task_loss("curvature_o2", out, y_b)
        if not bool(torch.isfinite(loss).item()):
            raise Stage1PilotError(f"Non-finite O2 loss for arch={arch} at step={step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_losses.append(float(loss.item()))

        if (step % int(eval_every) == 0) or (step == int(steps)):
            scores = _score_adj_list_with_model(
                model, val_adjs_list, output_key="curv_logit", batch_size=val_bsz, device=device
            )
            neg_s = [s for s, y in zip(scores, val_ys_list) if y < 0.5]
            pos_s = [s for s, y in zip(scores, val_ys_list) if y >= 0.5]
            auc = roc_auc_tie_aware(neg_s, pos_s)
            acc = sum(1 for s, y in zip(scores, val_ys_list) if (1 if s > 0.0 else 0) == int(round(y))) / float(len(val_ys_list))
            val_hist.append({"step": step, "val_n1024_auc": auc, "val_n1024_acc": acc, "train_loss": float(loss.item())})
            if best_auc is None or auc > best_auc:
                best_auc = float(auc)
                best_step = step
                best_sha = models.save_order_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    total_steps=int(steps),
                    arch=arch,
                    task="curvature_o2",
                    sizes=sizes_t,
                    batch_size=max(bsz_map.values()),
                    seed=int(seed),
                    model_kwargs={},
                    train_loss_hist=[],
                    val_metrics=val_hist,
                    best_val_metric=best_auc,
                )
            _log(
                f"  [O2 train] arch={arch} step={step}/{steps} N={n_pts} loss={loss.item():.4f} "
                f"val1024_auc={auc:.4f} val1024_acc={acc:.4f} best_auc={best_auc:.4f}"
            )

    best_model, _ = models.load_order_checkpoint(ckpt_path, device=str(device))
    best_model.eval()
    post_guards = models.run_all_model_guards(
        best_model, probe_adj, max_params=models.MAX_PARAM_BUDGET, seed=seed + 1, n_perms=10
    )
    total_params, trainable_params = models.count_model_parameters(best_model)

    rep = {
        "arch": arch,
        "arch_class": models.ARCH_CLASS_NAMES[arch],
        "arch_group": models.ARCH_GROUPS[arch],
        "task": "curvature_o2",
        "sizes": list(sizes_t),
        "steps": int(steps),
        "best_step": int(best_step),
        "best_val_n1024_auc": best_auc,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "param_count": total_params,
        "trainable_param_count": trainable_params,
        "ckpt_filename": ckpt_path.name,
        "ckpt_sha256": best_sha or compute_file_sha256(ckpt_path),
        "pre_guards": pre_guards,
        "post_guards": post_guards,
        "val_history": val_hist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return best_model, rep


# ---------------------------------------------------------------------------
# Part 4: Mandatory O5 Trap-4 Fingerprint Audit & Shuffled-Label Control
# ---------------------------------------------------------------------------
def run_part4_o5_trap4_audit(
    *,
    trap4_path: str | Path,
    frozen_order3_models: Mapping[str, Mapping[str, Any]],
    frozen_order2_models: Mapping[str, Any],
    models_dir: Path,
    n_pairs_per_family: int = 300,
    sizes: Sequence[int] = STAGE1_TWIN_SIZES,
    mpnn_steps: int = 240,
    workers: int = 8,
    device: Any = None,
) -> dict[str, Any]:
    """Run Trap 4a (dedicated ORDER-2 & mpnn 1a-vs-1b discriminators) and Trap 4b (frozen main-model twin ROC-AUC/KS)."""
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    trap4_sha = compute_file_sha256(trap4_path)
    # Verify module loads cleanly & passes allowlist guard
    load_trap4_twin_module(trap4_path)

    per_size: dict[str, Any] = {}
    any_leak_flags: list[str] = []

    for n_pts in [int(s) for s in sizes]:
        size_key = f"N{n_pts}"
        per_family_rep: dict[str, Any] = {}
        pvals_lr: dict[str, float] = {}
        pvals_bst: dict[str, float] = {}
        pvals_mpnn: dict[str, float] = {}

        for fam_idx, fam_name in enumerate(STAGE1_TWIN_FAMILIES):
            tf0 = time.perf_counter()
            _log(f"Part 4 (O5 Trap-4): generating {n_pairs_per_family} twin pairs for {fam_name} at N={n_pts}...")
            tasks = [(fam_name, n_pts, i, str(trap4_path)) for i in range(int(n_pairs_per_family))]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=max(1, min(6, int(workers))), mp_context=ctx) as ex:
                pairs = list(ex.map(_worker_gen_trap4_pair, tasks, chunksize=max(1, len(tasks) // (max(1, min(6, int(workers))) * 2))))

            recs_1a = [p[0] for p in pairs]
            recs_1b = [p[1] for p in pairs]
            adjs_1a = [p[2] for p in pairs]
            adjs_1b = [p[3] for p in pairs]

            # Feature-level distribution diagnostics (spots exact feature shifts like links_per_event!)
            feat_diag: dict[str, Any] = {}
            for fn in ("pair_fraction", "links_per_event", "n0_ratio", "n1_ratio", "p3_4_frac", "s_quarter"):
                va = [float(r[fn]) for r in recs_1a]
                vb = [float(r[fn]) for r in recs_1b]
                ma = sum(va) / float(len(va))
                mb = sum(vb) / float(len(vb))
                sa = math.sqrt(sum((v - ma) ** 2 for v in va) / float(len(va)))
                sb = math.sqrt(sum((v - mb) ** 2 for v in vb) / float(len(vb)))
                pooled_sd = math.sqrt(0.5 * (sa * sa + sb * sb))
                d_cohen = (mb - ma) / pooled_sd if pooled_sd > 1e-12 else 0.0
                feat_diag[fn] = {
                    "mean_1a": ma,
                    "std_1a": sa,
                    "mean_1b": mb,
                    "std_1b": sb,
                    "cohen_d": d_cohen,
                    "roc_auc": roc_auc_tie_aware(va, vb),
                    "ks_stat": ks_two_sample(va, vb),
                }

            # Strictly disjoint 50/50 split: first half train (150+150=300), second half test (150+150=300)
            n_tr = int(n_pairs_per_family) // 2
            tr_recs = recs_1a[:n_tr] + recs_1b[:n_tr]
            tr_y = [0] * n_tr + [1] * n_tr
            te_recs = recs_1a[n_tr:] + recs_1b[n_tr:]
            te_y = [0] * (int(n_pairs_per_family) - n_tr) + [1] * (int(n_pairs_per_family) - n_tr)
            tr_adjs = adjs_1a[:n_tr] + adjs_1b[:n_tr]
            te_adjs = adjs_1a[n_tr:] + adjs_1b[n_tr:]

            x_tr = baselines.select_feature_matrix(tr_recs, baselines.FULL_FEATURE_NAMES)
            x_te = baselines.select_feature_matrix(te_recs, baselines.FULL_FEATURE_NAMES)

            # Trap 4a-1: ORDER-2 LogisticRegressionL2 discriminator
            lr_disc = baselines.LogisticRegressionL2(l2=1e-2, max_iter=100).fit(x_tr, tr_y)
            lr_p1 = [pr[1] for pr in lr_disc.predict_proba(x_te)]
            lr_pred = [1 if p > 0.5 else 0 for p in lr_p1]
            lr_o5 = baselines.evaluate_o5_chance_check(te_y, lr_pred, chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED)
            lr_auc = bootstrap_roc_auc_ci(
                [s for s, y in zip(lr_p1, te_y) if y == 0],
                [s for s, y in zip(lr_p1, te_y) if y == 1],
                n_boot=1000,
                seed=STAGE1_BOOTSTRAP_SEED,
            )
            lr_eq = evaluate_o5_dual_equivalence(
                accuracy=lr_o5["accuracy"], acc_ci95=lr_o5["wilson_ci95"], roc_auc=lr_auc["auc"], auc_ci95=[lr_auc["ci95_lo"], lr_auc["ci95_hi"]]
            )
            pvals_lr[fam_name] = lr_o5["exact_binomial_p"]

            # Trap 4a-2: ORDER-2 BoostedStumpsEnsemble discriminator
            bst_disc = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr, tr_y)
            bst_p1 = [pr[1] for pr in bst_disc.predict_proba(x_te)]
            bst_pred = [1 if p > 0.5 else 0 for p in bst_p1]
            bst_o5 = baselines.evaluate_o5_chance_check(te_y, bst_pred, chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED + 1)
            bst_auc = bootstrap_roc_auc_ci(
                [s for s, y in zip(bst_p1, te_y) if y == 0],
                [s for s, y in zip(bst_p1, te_y) if y == 1],
                n_boot=1000,
                seed=STAGE1_BOOTSTRAP_SEED + 1,
            )
            bst_eq = evaluate_o5_dual_equivalence(
                accuracy=bst_o5["accuracy"], acc_ci95=bst_o5["wilson_ci95"], roc_auc=bst_auc["auc"], auc_ci95=[bst_auc["ci95_lo"], bst_auc["ci95_hi"]]
            )
            pvals_bst[fam_name] = bst_o5["exact_binomial_p"]

            # Trap 4a-3: Dedicated ORDER-3 mpnn discriminator (trained directly on 1a vs 1b!)
            # Split train into inner_train (80%) + inner_val (20%) so test stays 100% blind to checkpointing
            n_in_tr = int(0.8 * n_tr)
            mpnn_tr_adjs = adjs_1a[:n_in_tr] + adjs_1b[:n_in_tr]
            mpnn_tr_y = [0.0] * n_in_tr + [1.0] * n_in_tr
            mpnn_va_adjs = adjs_1a[n_in_tr:n_tr] + adjs_1b[n_in_tr:n_tr]
            mpnn_va_y = [0.0] * (n_tr - n_in_tr) + [1.0] * (n_tr - n_in_tr)

            disc_ckpt = models_dir / f"trap4a_mpnn_{fam_name}_N{n_pts}.pt"
            mpnn_disc, mpnn_train_rep = train_model_on_pool(
                arch="mpnn",
                task="spacetime",
                train_pools_by_n={n_pts: (mpnn_tr_adjs, mpnn_tr_y)},
                val_adjs=mpnn_va_adjs,
                val_targets=mpnn_va_y,
                steps=int(mpnn_steps),
                batch_size_by_n={n_pts: 16 if n_pts <= 256 else 8},
                seed=STAGE1_SEED + 400 + n_pts + 17 * fam_idx,
                lr=3e-4,
                ckpt_path=disc_ckpt,
                device=dev,
                eval_every=max(40, int(mpnn_steps) // 4),
            )
            mpnn_scores = _score_adj_list_with_model(
                mpnn_disc, te_adjs, output_key="spacetime_logit", batch_size=8, device=dev
            )
            mpnn_pred = [1 if s > 0.0 else 0 for s in mpnn_scores]
            mpnn_o5 = baselines.evaluate_o5_chance_check(te_y, mpnn_pred, chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED + 2)
            mpnn_auc = bootstrap_roc_auc_ci(
                [s for s, y in zip(mpnn_scores, te_y) if y == 0],
                [s for s, y in zip(mpnn_scores, te_y) if y == 1],
                n_boot=1000,
                seed=STAGE1_BOOTSTRAP_SEED + 2,
            )
            mpnn_eq = evaluate_o5_dual_equivalence(
                accuracy=mpnn_o5["accuracy"], acc_ci95=mpnn_o5["wilson_ci95"], roc_auc=mpnn_auc["auc"], auc_ci95=[mpnn_auc["ci95_lo"], mpnn_auc["ci95_hi"]]
            )
            pvals_mpnn[fam_name] = mpnn_o5["exact_binomial_p"]
            del mpnn_disc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Trap 4b: Frozen main ORDER-3 and ORDER-2 models evaluated on ALL 600 twin orders (300 1a vs 300 1b)
            all_adjs = adjs_1a + adjs_1b
            all_recs = recs_1a + recs_1b
            n_half_all = len(adjs_1a)

            trap4b_rep: dict[str, Any] = {}
            # Frozen ORDER-2 models
            x_all_full = baselines.select_feature_matrix(all_recs, baselines.FULL_FEATURE_NAMES)
            for m_name, mdl in frozen_order2_models.items():
                if hasattr(mdl, "predict_proba"):
                    sc_all = [pr[1] for pr in mdl.predict_proba(x_all_full)]
                else:
                    sc_all = [float(v) for v in mdl.predict(x_all_full)]
                s_a, s_b = sc_all[:n_half_all], sc_all[n_half_all:]
                auc_ci = bootstrap_roc_auc_ci(s_a, s_b, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED + 10)
                ks = ks_two_sample(s_a, s_b)
                trap4b_rep[f"order2_{m_name}"] = {
                    "roc_auc": auc_ci["auc"],
                    "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
                    "ks_stat": ks,
                    "covers_050": bool(auc_ci["ci95_lo"] <= 0.50 <= auc_ci["ci95_hi"]),
                    "ci_within_045_055": bool(0.45 <= auc_ci["ci95_lo"] and auc_ci["ci95_hi"] <= 0.55),
                }

            # Frozen ORDER-3 models (all tasks & architectures)
            for task_name, arch_map in frozen_order3_models.items():
                out_key = models._task_output_key(task_name)
                for arch_name, mdl in arch_map.items():
                    bsz_inf = 4 if (arch_name == "transformer" and n_pts >= 512) else 8
                    sc_all = _score_adj_list_with_model(
                        mdl, all_adjs, output_key=out_key, batch_size=bsz_inf, device=dev
                    )
                    s_a, s_b = sc_all[:n_half_all], sc_all[n_half_all:]
                    auc_ci = bootstrap_roc_auc_ci(s_a, s_b, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED + 20)
                    ks = ks_two_sample(s_a, s_b)
                    trap4b_rep[f"order3_{task_name}_{arch_name}"] = {
                        "roc_auc": auc_ci["auc"],
                        "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
                        "ks_stat": ks,
                        "covers_050": bool(auc_ci["ci95_lo"] <= 0.50 <= auc_ci["ci95_hi"]),
                        "ci_within_045_055": bool(0.45 <= auc_ci["ci95_lo"] and auc_ci["ci95_hi"] <= 0.55),
                    }

            # Detect any Trap-4a or Trap-4b failure loudly!
            fam_leak = (
                (not lr_eq["covers_050_and_point_in_band"])
                or (not bst_eq["covers_050_and_point_in_band"])
                or (not mpnn_eq["covers_050_and_point_in_band"])
                or any(not v["covers_050"] for v in trap4b_rep.values())
            )
            if fam_leak:
                flag_msg = (
                    f"TRAP-4 LEAK DETECTED at N={n_pts} family={fam_name}: "
                    f"4a_lr_acc={lr_o5['accuracy']:.4f} (auc={lr_auc['auc']:.4f}), "
                    f"4a_bst_acc={bst_o5['accuracy']:.4f} (auc={bst_auc['auc']:.4f}), "
                    f"4a_mpnn_acc={mpnn_o5['accuracy']:.4f} (auc={mpnn_auc['auc']:.4f}), "
                    f"links/ev_cohen_d={feat_diag['links_per_event']['cohen_d']:.3f}"
                )
                any_leak_flags.append(flag_msg)
                _log(f"  !! {flag_msg}")
            else:
                _log(
                    f"  -> O5 Trap-4 PASS-at-chance N={n_pts} {fam_name}: "
                    f"4a_lr={lr_o5['accuracy']:.4f} (auc={lr_auc['auc']:.4f}), "
                    f"4a_bst={bst_o5['accuracy']:.4f} (auc={bst_auc['auc']:.4f}), "
                    f"4a_mpnn={mpnn_o5['accuracy']:.4f} (auc={mpnn_auc['auc']:.4f})"
                )

            per_family_rep[fam_name] = {
                "n_pairs_total": int(n_pairs_per_family),
                "n_train_total": len(tr_y),
                "n_test_total": len(te_y),
                "feature_shift_diagnostics": feat_diag,
                "trap4a_discriminators": {
                    "order2_logistic_l2": {**lr_o5, "roc_auc": lr_auc["auc"], "roc_auc_ci95": [lr_auc["ci95_lo"], lr_auc["ci95_hi"]], "equivalence": lr_eq},
                    "order2_boosted_stumps": {**bst_o5, "roc_auc": bst_auc["auc"], "roc_auc_ci95": [bst_auc["ci95_lo"], bst_auc["ci95_hi"]], "equivalence": bst_eq},
                    "order3_mpnn": {
                        **mpnn_o5,
                        "roc_auc": mpnn_auc["auc"],
                        "roc_auc_ci95": [mpnn_auc["ci95_lo"], mpnn_auc["ci95_hi"]],
                        "equivalence": mpnn_eq,
                        "ckpt_filename": mpnn_train_rep["ckpt_filename"],
                        "ckpt_sha256": mpnn_train_rep["ckpt_sha256"],
                        "post_guards_passed": mpnn_train_rep["post_guards"]["passed"],
                    },
                },
                "trap4b_frozen_main_models": trap4b_rep,
                "leak_detected": fam_leak,
                "elapsed_s": round(time.perf_counter() - tf0, 2),
            }

        per_size[size_key] = {
            "n_elements": n_pts,
            "per_family": per_family_rep,
            "holm_bonferroni_pvals": {
                "order2_logistic_l2": holm_bonferroni_adjust(pvals_lr),
                "order2_boosted_stumps": holm_bonferroni_adjust(pvals_bst),
                "order3_mpnn": holm_bonferroni_adjust(pvals_mpnn),
            },
        }

    return {
        "trap4_twin_generator_sha256": trap4_sha,
        "n_pairs_per_family": int(n_pairs_per_family),
        "sizes": [int(s) for s in sizes],
        "per_size": per_size,
        "leak_flags": any_leak_flags,
        "o5_trap4_clean": len(any_leak_flags) == 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Full Stage-1 End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_stage1_pilot(
    *,
    models_dir: str | Path,
    out_json: str | Path,
    trap4_module_path: str | Path,
    workers: int = 8,
    o2_m_cal: int = 100,
    o2_m_test: int = 200,
    twin_pairs_per_family: int = 300,
    steps_mpnn: int = 400,
    steps_motif: int = 400,
    steps_transformer: int = 300,
    o2_steps_mpnn: int = 360,
    o2_steps_motif: int = 360,
    o2_steps_transformer: int = 300,
    trap4_mpnn_steps: int = 240,
    shuffled_mpnn_steps: int = 300,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute the full Round 8 ORDER Stage-1 end-to-end pilot and write raw JSON output."""
    t_all = time.perf_counter()
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- PART 1 & PART 2A: Train/Val Matched Streams, Trap 1-5 Audits, ORDER-2 Spacetime ----
    _log("=== STAGE 1 PART 1 & 2A: Trap 1-5 Audits + ORDER-2 Spacetime Baselines ===")
    sp_bundle = generate_stage1_spacetime_splits(workers=workers)
    part2_sp = run_part2_spacetime_baselines(sp_bundle)

    # ---- PART 2B: Stage-1 O3 Dimension Estimation (N=256, held-out unseen regions) ----
    _log("=== STAGE 1 PART 2B: O3 Dimension Estimation (N=256, Held-Out Regions) ===")
    part2_o3 = run_part2_o3_dimension(n_pts=256, workers=workers)

    # ---- PART 3A & 3B: ORDER-3 Neural Training on Spacetime & O3 Dim (GPU RTX 5090) ----
    import torch

    dev = models._resolve_device(device)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    _log(f"=== STAGE 1 PART 3: ORDER-3 Neural Training on {dev} ({gpu_name}) ===")

    # Build shared in-memory train/val pools for spacetime (100% identical to ORDER-2!)
    sp_train_pools = {
        n_pts: (sp_bundle["data"]["train"][n_pts]["adjs"], [float(y) for y in sp_bundle["data"]["train"][n_pts]["labels"]])
        for n_pts in sorted(sp_bundle["data"]["train"].keys())
    }
    val512 = sp_bundle["data"]["val"][512]
    val256 = sp_bundle["data"]["val"][256]
    val1024 = sp_bundle["data"]["val"][1024]

    step_cfg = {"mpnn": int(steps_mpnn), "motif": int(steps_motif), "transformer": int(steps_transformer)}
    sp_bsz_cfg = {
        "mpnn": {128: 16, 256: 16, 512: 16},
        "motif": {128: 16, 256: 16, 512: 16},
        "transformer": {128: 8, 256: 8, 512: 4},
    }
    dim_bsz_cfg = {
        "mpnn": {256: 16},
        "motif": {256: 16},
        "transformer": {256: 8},
    }
    o2_step_cfg = {"mpnn": int(o2_steps_mpnn), "motif": int(o2_steps_motif), "transformer": int(o2_steps_transformer)}
    o2_bsz_cfg = {
        "mpnn": {512: 8, 1024: 4, 1650: 2},
        "motif": {512: 8, 1024: 4, 1650: 2},
        "transformer": {512: 4, 1024: 2, 1650: 2},
    }

    frozen_o3_models: dict[str, dict[str, Any]] = {"spacetime": {}, "dim": {}, "curvature_o2": {}}
    part3_spacetime: dict[str, Any] = {}
    part3_dim: dict[str, Any] = {}
    part3_o2_train: dict[str, Any] = {}

    # 3A. Spacetime binary recognition (all 3 architectures)
    for arch in ("mpnn", "motif", "transformer"):
        ckpt = m_dir / f"s1_{arch}_spacetime_best.pt"
        mdl, tr_rep = train_model_on_pool(
            arch=arch,
            task="spacetime",
            train_pools_by_n=sp_train_pools,
            val_adjs=val512["adjs"],
            val_targets=[float(y) for y in val512["labels"]],
            steps=step_cfg[arch],
            batch_size_by_n=sp_bsz_cfg[arch],
            seed=STAGE1_SEED,
            lr=3e-4,
            ckpt_path=ckpt,
            device=dev,
            eval_every=max(50, step_cfg[arch] // 6),
        )
        frozen_o3_models["spacetime"][arch] = mdl
        # Evaluate on ALL val sizes (N=256, N=512, N=1024) + pooled!
        val_eval_per_size: dict[str, Any] = {}
        pooled_y: list[int] = []
        pooled_s: list[float] = []
        pooled_f: list[str] = []
        for n_pts, cell in ((256, val256), (512, val512), (1024, val1024)):
            bsz_inf = 2 if (arch == "transformer" and n_pts >= 1024) else (4 if arch == "transformer" else 8)
            sc = _score_adj_list_with_model(mdl, cell["adjs"], output_key="spacetime_logit", batch_size=bsz_inf, device=dev)
            val_eval_per_size[f"N{n_pts}"] = evaluate_binary_predictions(
                cell["labels"], sc, threshold=0.0, families=cell["families"]
            )
            pooled_y.extend(cell["labels"])
            pooled_s.extend(sc)
            pooled_f.extend(cell["families"])
        part3_spacetime[arch] = {
            "train": tr_rep,
            "val_per_size": val_eval_per_size,
            "val_pooled": evaluate_binary_predictions(pooled_y, pooled_s, threshold=0.0, families=pooled_f),
        }
        _log(
            f"  -> ORDER-3 spacetime {arch}: val256={val_eval_per_size['N256']['accuracy']:.4f}, "
            f"val512={val_eval_per_size['N512']['accuracy']:.4f}, "
            f"val1024={val_eval_per_size['N1024']['accuracy']:.4f} "
            f"(macro_err={val_eval_per_size['N1024'].get('class_balanced_macro_error', 0.0):.4f})"
        )

    # 3A-ctrl. From-scratch Shuffled-label control on ORDER-3 mpnn
    _log("=== STAGE 1 SHUFFLED-LABEL CONTROL (ORDER-3 mpnn from scratch) ===")
    shuf_ckpt = m_dir / "s1_mpnn_spacetime_shuffled_ctrl.pt"
    shuf_mdl, shuf_tr_rep = train_model_on_pool(
        arch="mpnn",
        task="spacetime",
        train_pools_by_n=sp_train_pools,
        val_adjs=val512["adjs"],
        val_targets=[float(y) for y in val512["labels"]],
        steps=int(shuffled_mpnn_steps),
        batch_size_by_n=sp_bsz_cfg["mpnn"],
        seed=STAGE1_SEED + 99,
        lr=3e-4,
        ckpt_path=shuf_ckpt,
        device=dev,
        eval_every=max(50, int(shuffled_mpnn_steps) // 4),
        shuffle_train_labels=True,
    )
    shuf_scores_all: list[float] = []
    shuf_y_all: list[int] = []
    shuf_per_size: dict[str, Any] = {}
    for n_pts, cell in ((256, val256), (512, val512), (1024, val1024)):
        sc = _score_adj_list_with_model(shuf_mdl, cell["adjs"], output_key="spacetime_logit", batch_size=8, device=dev)
        preds = [1 if s > 0.0 else 0 for s in sc]
        o5_c = baselines.evaluate_o5_chance_check(cell["labels"], preds, chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED)
        auc_c = bootstrap_roc_auc_ci(
            [s for s, y in zip(sc, cell["labels"]) if y == 0],
            [s for s, y in zip(sc, cell["labels"]) if y == 1],
            n_boot=1000,
            seed=STAGE1_BOOTSTRAP_SEED,
        )
        shuf_per_size[f"N{n_pts}"] = {
            **o5_c,
            "roc_auc": auc_c["auc"],
            "roc_auc_ci95": [auc_c["ci95_lo"], auc_c["ci95_hi"]],
        }
        shuf_scores_all.extend(sc)
        shuf_y_all.extend(cell["labels"])
    shuf_preds_all = [1 if s > 0.0 else 0 for s in shuf_scores_all]
    shuf_o5_all = baselines.evaluate_o5_chance_check(
        shuf_y_all, shuf_preds_all, chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED
    )
    shuf_auc_all = bootstrap_roc_auc_ci(
        [s for s, y in zip(shuf_scores_all, shuf_y_all) if y == 0],
        [s for s, y in zip(shuf_scores_all, shuf_y_all) if y == 1],
        n_boot=1000,
        seed=STAGE1_BOOTSTRAP_SEED,
    )
    shuf_mpnn_report = {
        "train": shuf_tr_rep,
        "val_pooled": {
            **shuf_o5_all,
            "roc_auc": shuf_auc_all["auc"],
            "roc_auc_ci95": [shuf_auc_all["ci95_lo"], shuf_auc_all["ci95_hi"]],
            "equivalence": evaluate_o5_dual_equivalence(
                accuracy=shuf_o5_all["accuracy"],
                acc_ci95=shuf_o5_all["wilson_ci95"],
                roc_auc=shuf_auc_all["auc"],
                auc_ci95=[shuf_auc_all["ci95_lo"], shuf_auc_all["ci95_hi"]],
            ),
        },
        "val_per_size": shuf_per_size,
    }
    del shuf_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3B. Continuous dimension regression (O3, N=256, select strictly on in-region val, evaluate on unseen regions!)
    ds_dim_tr = part2_o3["datasets"]["train"]
    ds_dim_ir = part2_o3["datasets"]["val_in_region"]
    ds_dim_un = part2_o3["datasets"]["val_unseen"]
    mm_raw_un = [float(r["myrheim_meyer_dim"]) for r in ds_dim_un["records"]]
    mm_clamp_un = [max(2.0, min(5.0, v)) for v in mm_raw_un]

    for arch in ("mpnn", "motif", "transformer"):
        ckpt = m_dir / f"s1_{arch}_dim_best.pt"
        mdl, tr_rep = train_model_on_pool(
            arch=arch,
            task="dim",
            train_pools_by_n={256: (ds_dim_tr["adjs"], ds_dim_tr["dims"])},
            val_adjs=ds_dim_ir["adjs"],
            val_targets=ds_dim_ir["dims"],
            steps=step_cfg[arch],
            batch_size_by_n=dim_bsz_cfg[arch],
            seed=STAGE1_SEED,
            lr=3e-4,
            ckpt_path=ckpt,
            device=dev,
            eval_every=max(50, step_cfg[arch] // 6),
        )
        frozen_o3_models["dim"][arch] = mdl
        preds_un = _score_adj_list_with_model(mdl, ds_dim_un["adjs"], output_key="dim_pred", batch_size=8, device=dev)
        preds_ir = _score_adj_list_with_model(mdl, ds_dim_ir["adjs"], output_key="dim_pred", batch_size=8, device=dev)
        vs_raw = baselines.evaluate_o3_dimension_mae(ds_dim_un["dims"], preds_un, mm_raw_un, n_boot=2000, seed=STAGE1_BOOTSTRAP_SEED)
        vs_clamp = baselines.evaluate_o3_dimension_mae(ds_dim_un["dims"], preds_un, mm_clamp_un, n_boot=2000, seed=STAGE1_BOOTSTRAP_SEED)
        by_reg: dict[str, list[float]] = {}
        by_dim: dict[str, list[float]] = {}
        for m, p, y in zip(ds_dim_un["metas"], preds_un, ds_dim_un["dims"]):
            err = abs(float(p) - float(y))
            by_reg.setdefault(str(m["region"]), []).append(err)
            by_dim.setdefault(f"d{int(y)}", []).append(err)
        mae_ir = sum(abs(p - y) for p, y in zip(preds_ir, ds_dim_ir["dims"])) / float(len(ds_dim_ir["dims"]))
        part3_dim[arch] = {
            "train": tr_rep,
            "val_in_region_mae": mae_ir,
            "val_unseen_regions": {
                "mae": vs_raw["model_mae"],
                "mae_ci95": vs_raw["model_mae_ci95"],
                "mm_raw_mae": vs_raw["myrheim_meyer_mae"],
                "ratio_vs_mm_raw": vs_raw["mae_ratio"],
                "ratio_vs_mm_raw_ci95": vs_raw["mae_ratio_ci95"],
                "mm_clamped_mae": vs_clamp["myrheim_meyer_mae"],
                "ratio_vs_mm_clamped": vs_clamp["mae_ratio"],
                "ratio_vs_mm_clamped_ci95": vs_clamp["mae_ratio_ci95"],
                "passes_o3_raw_and_clamped_point": bool(vs_raw["passes_o3_point"] and vs_clamp["passes_o3_point"]),
                "per_region_mae": {k: sum(v) / float(len(v)) for k, v in sorted(by_reg.items())},
                "per_dim_mae": {k: sum(v) / float(len(v)) for k, v in sorted(by_dim.items())},
            },
        }
        _log(
            f"  -> ORDER-3 dim {arch}: unseen_mae={vs_raw['model_mae']:.4f} "
            f"(ratio_raw={vs_raw['mae_ratio']:.3f}, ratio_clamp={vs_clamp['mae_ratio']:.3f}), in_reg_mae={mae_ir:.4f}"
        )

    # Free spacetime & dim train arrays before O2 to keep RAM super low
    del sp_train_pools, ds_dim_tr, ds_dim_ir, ds_dim_un

    # 3C. Curvature O2 (4D, H*tau=1.00, N=512, 1024, 1650) — Train all 3 architectures!
    _log("=== STAGE 1 PART 3C: ORDER-3 Curvature O2 Training (N=512, 1024, 1650) ===")
    for arch in ("mpnn", "motif", "transformer"):
        ckpt = m_dir / f"s1_{arch}_curvature_o2_best.pt"
        mdl, tr_rep = train_o2_model_streaming(
            arch=arch,
            sizes=(512, 1024, 1650),
            steps=o2_step_cfg[arch],
            batch_size_by_n=o2_bsz_cfg[arch],
            seed=STAGE1_SEED,
            lr=3e-4,
            ckpt_path=ckpt,
            device=dev,
            eval_every=max(60, o2_step_cfg[arch] // 5),
        )
        frozen_o3_models["curvature_o2"][arch] = mdl
        part3_o2_train[arch] = tr_rep

    # ---- PART 2C & 3D: Joint Exact-Paired Stage-1 O2 Evaluation across N in {256, 512, 1024, 1280, 1650} ----
    _log(f"=== STAGE 1 O2 PAIRED EVAL (ORDER-2 + ORDER-3 across {STAGE1_O2_SIZES}, M_cal={o2_m_cal}, M_test={o2_m_test}) ===")
    o2_per_size: dict[str, Any] = {}
    o2_flags_by_model: dict[str, dict[int, list[int]]] = {}
    o2_tau_1650_by_arch: dict[str, float] = {}

    for n_pts in STAGE1_O2_SIZES:
        ts_o2 = time.perf_counter()
        _log(f"  O2 generating & extracting 35 features for N={n_pts} (cal={2*o2_m_cal}, test={2*o2_m_test})...")
        o2_split = generate_o2_eval_split_for_size(
            n_pts, m_cal=o2_m_cal, m_test=o2_m_test, h_tau=1.0, include_spectra=True, workers=workers
        )
        base_rep = evaluate_o2_baselines_for_size(o2_split)
        flags_map = base_rep.pop("correct_flags")
        for m_key, fl in flags_map.items():
            o2_flags_by_model.setdefault(m_key, {})[n_pts] = fl

        neural_rep: dict[str, Any] = {}
        for arch in ("mpnn", "motif", "transformer"):
            mdl = frozen_o3_models["curvature_o2"][arch]
            bsz_inf = 1 if (arch == "transformer" and n_pts >= 1280) else (2 if n_pts >= 1024 else 8)
            cal_sc = _score_adj_list_with_model(
                mdl, o2_split["cal_adjs"], output_key="curv_logit", batch_size=bsz_inf, device=dev
            )
            tau, cal_bacc = calibrate_scalar_threshold(cal_sc, o2_split["cal_y"])
            if n_pts == 1650:
                o2_tau_1650_by_arch[arch] = tau
            test_sc = _score_adj_list_with_model(
                mdl, o2_split["test_adjs"], output_key="curv_logit", batch_size=bsz_inf, device=dev
            )
            test_pred = [1 if s > tau else 0 for s in test_sc]
            rep_n = baselines.evaluate_o2_map4b_accuracy(o2_split["test_y"], test_pred)
            rep_n["cal_threshold"] = tau
            rep_n["cal_balanced_acc"] = cal_bacc
            rep_n["roc_auc"] = roc_auc_tie_aware(
                [s for s, y in zip(test_sc, o2_split["test_y"]) if y == 0],
                [s for s, y in zip(test_sc, o2_split["test_y"]) if y == 1],
            )
            neural_rep[arch] = rep_n
            o2_flags_by_model.setdefault(f"order3_{arch}", {})[n_pts] = [
                1 if p == y else 0 for p, y in zip(test_pred, o2_split["test_y"])
            ]

        o2_per_size[f"N{n_pts}"] = {
            "n_elements": n_pts,
            "order2_baselines": base_rep,
            "order3_neural": neural_rep,
            "elapsed_s": round(time.perf_counter() - ts_o2, 2),
        }
        _log(
            f"  -> O2 N={n_pts}: f2={base_rep['f2_map4b']['accuracy']:.4f}, "
            f"s14={base_rep['s_quarter']['accuracy']:.4f}, "
            f"lr35={base_rep['logistic_l2_0p1_35']['accuracy']:.4f}, "
            f"bst35={base_rep['boosted_stumps_16_35']['accuracy']:.4f} | "
            f"mpnn={neural_rep['mpnn']['accuracy']:.4f}, "
            f"motif={neural_rep['motif']['accuracy']:.4f}, "
            f"trans={neural_rep['transformer']['accuracy']:.4f}"
        )
        del o2_split
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Probit-interpolated N_95 bootstrap across STAGE1_O2_SIZES for every O2 model
    o2_n95_summary: dict[str, Any] = {}
    for m_key, fl_by_n in sorted(o2_flags_by_model.items()):
        o2_n95_summary[m_key] = models._bootstrap_n95_ci(
            STAGE1_O2_SIZES, fl_by_n, target_acc=0.95, n_boot=2000, seed=STAGE1_BOOTSTRAP_SEED
        )

    # Mandatory O2 Flat-vs-Flat Null Control (H*tau = 0.00) at N = 1,650
    _log("  O2 running flat-vs-flat null control (H*tau=0.00) at N=1650...")
    null_split = generate_o2_eval_split_for_size(
        1650, m_cal=20, m_test=o2_m_test, h_tau=0.0, include_spectra=False, workers=workers, split_prefix="null_"
    )
    o2_null_ctrl: dict[str, Any] = {}
    null_f2 = [float(r["pair_fraction"]) for r in null_split["test_recs"]]
    tau_f2_1650 = o2_per_size["N1650"]["order2_baselines"]["f2_map4b"]["cal_threshold"]
    o2_null_ctrl["f2_map4b"] = {
        **baselines.evaluate_o5_chance_check(
            null_split["test_y"], [1 if v > tau_f2_1650 else 0 for v in null_f2], chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED
        ),
        "roc_auc": roc_auc_tie_aware(
            [s for s, y in zip(null_f2, null_split["test_y"]) if y == 0],
            [s for s, y in zip(null_f2, null_split["test_y"]) if y == 1],
        ),
    }
    for arch in ("mpnn", "motif", "transformer"):
        mdl = frozen_o3_models["curvature_o2"][arch]
        bsz_inf = 1 if arch == "transformer" else 2
        sc = _score_adj_list_with_model(mdl, null_split["test_adjs"], output_key="curv_logit", batch_size=bsz_inf, device=dev)
        tau_a = o2_tau_1650_by_arch[arch]
        auc_ci = bootstrap_roc_auc_ci(
            [s for s, y in zip(sc, null_split["test_y"]) if y == 0],
            [s for s, y in zip(sc, null_split["test_y"]) if y == 1],
            n_boot=1000,
            seed=STAGE1_BOOTSTRAP_SEED,
        )
        o2_null_ctrl[f"order3_{arch}"] = {
            **baselines.evaluate_o5_chance_check(
                null_split["test_y"], [1 if s > tau_a else 0 for s in sc], chance_level=0.5, n_boot=1000, seed=STAGE1_BOOTSTRAP_SEED
            ),
            "threshold_used": tau_a,
            "roc_auc": auc_ci["auc"],
            "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
        }
    del null_split
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- PART 4: Mandatory O5 Trap-4 Fingerprint Audit ----
    _log(f"=== STAGE 1 PART 4: O5 Trap-4 Fingerprint Audit (N={STAGE1_TWIN_SIZES}, {twin_pairs_per_family} pairs/fam) ===")
    part4_trap4 = run_part4_o5_trap4_audit(
        trap4_path=trap4_module_path,
        frozen_order3_models=frozen_o3_models,
        frozen_order2_models={
            "spacetime_logreg": part2_sp["fitted_models"]["logistic_l2_35"],
            "spacetime_boosted": part2_sp["fitted_models"]["boosted_stumps_16"],
            "dim_ridge": part2_o3["fitted_models"]["ridge_l2_35"],
        },
        models_dir=m_dir,
        n_pairs_per_family=twin_pairs_per_family,
        sizes=STAGE1_TWIN_SIZES,
        mpnn_steps=trap4_mpnn_steps,
        workers=workers,
        device=dev,
    )

    # Assemble clean JSON-serializable final payload (strip live model objects & local paths!)
    part2_sp_clean = {k: v for k, v in part2_sp.items() if k != "fitted_models"}
    part2_o3_clean = {k: v for k, v in part2_o3.items() if k not in ("datasets", "fitted_models")}

    # Collect consolidated leak / bug / anomaly alert summary
    alerts: list[dict[str, Any]] = []
    if not sp_bundle["order2_torch_backend_probe"]["passed"]:
        alerts.append(
            {
                "severity": "BUG",
                "component": "campaigns/r8_order_baselines.py",
                "summary": f"ORDER-2 extract_poset_features(backend='torch') crashes: {sp_bundle['order2_torch_backend_probe']['error']}",
            }
        )
    for cell_key, aud in sorted(sp_bundle["trap_audits"].items()):
        if not aud["trap1_matched_f2"]["strict_passed"]:
            alerts.append(
                {
                    "severity": "TRAP1_LEAK",
                    "component": cell_key,
                    "summary": aud["trap1_matched_f2"]["error"],
                }
            )
        if not aud["trap2_order_leak"]["passed"]:
            alerts.append(
                {
                    "severity": "TRAP2_LEAK",
                    "component": cell_key,
                    "summary": f"failed_families={aud['trap2_order_leak']['failed_families']}",
                }
            )
        if not aud["trap5_strict_poset"]["passed"]:
            alerts.append(
                {
                    "severity": "TRAP5_FAIL",
                    "component": cell_key,
                    "summary": f"failures={aud['trap5_strict_poset']['failures']}",
                }
            )
    for msg in part4_trap4["leak_flags"]:
        alerts.append({"severity": "TRAP4_O5_LEAK", "component": "O5_Trap4", "summary": msg})

    payload: dict[str, Any] = {
        "schema": SCHEMA_R8_ORDER_STAGE1,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "hardware": {
            "device": str(dev),
            "gpu_name": gpu_name,
            "workers": int(workers),
            "cloud_cu_spent": 0.0,
        },
        "config": {
            "train_counts": {str(k): v for k, v in STAGE1_TRAIN_COUNTS.items()},
            "val_counts": {str(k): v for k, v in STAGE1_VAL_COUNTS.items()},
            "o2_sizes": list(STAGE1_O2_SIZES),
            "o2_m_cal_per_class": int(o2_m_cal),
            "o2_m_test_per_class": int(o2_m_test),
            "o3_train_regions": list(STAGE1_O3_TRAIN_REGIONS),
            "o3_unseen_regions": list(STAGE1_O3_UNSEEN_REGIONS),
            "twin_pairs_per_family": int(twin_pairs_per_family),
            "twin_sizes": list(STAGE1_TWIN_SIZES),
            "step_cfg": step_cfg,
            "o2_step_cfg": o2_step_cfg,
            "trap4_mpnn_steps": int(trap4_mpnn_steps),
            "shuffled_mpnn_steps": int(shuffled_mpnn_steps),
        },
        "alerts": alerts,
        "part1_traps": {
            "trap_audits": sp_bundle["trap_audits"],
            "trap3_negative_control_blocked": sp_bundle["trap3_negative_control_blocked"],
            "disjoint_splits": sp_bundle["disjoint_splits"],
            "order2_torch_backend_probe": sp_bundle["order2_torch_backend_probe"],
            "elapsed_s": sp_bundle["elapsed_s"],
        },
        "part2_order2_baselines": {
            "spacetime": part2_sp_clean,
            "o3_dimension": part2_o3_clean,
        },
        "part3_order3_neural": {
            "spacetime": part3_spacetime,
            "dim_o3": part3_dim,
            "curvature_o2_training": part3_o2_train,
        },
        "o2_curvature_comparison": {
            "per_size": o2_per_size,
            "n95_probit_bootstrap": o2_n95_summary,
            "flat_vs_flat_null_n1650": o2_null_ctrl,
        },
        "part4_o5_controls": {
            "trap4_twin_audit": part4_trap4,
            "shuffled_label_order2": part2_sp_clean["shuffled_label_controls"],
            "shuffled_label_order3_mpnn": shuf_mpnn_report,
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    raw_sha = atomic_write_json(out_path, payload)
    _log(f"=== STAGE 1 COMPLETE in {payload['total_elapsed_s']:.1f}s | alerts={len(alerts)} | raw_sha256={raw_sha} ===")
    return {"raw_json_sha256": raw_sha, "raw_json_bytes": out_path.stat().st_size, "payload": payload}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 8 Job ORDER — Stage 1 End-to-End Pilot (1/10th Scale, Local RTX 5090)"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="out/r8_order_stage1/models",
        help="Directory to save Stage-1 pilot checkpoints (never commit .pt files to git)",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="out/r8_order_stage1/r8_order_stage1_pilot_raw.json",
        help="Path to write full raw JSON output receipt",
    )
    parser.add_argument(
        "--trap4-module-path",
        type=str,
        default=os.environ.get(
            "PHYSPROOF_R8_TRAP4_PATH",
            str(Path("..") / "physproof-coordination" / "round8" / "exam" / "trap4_twin_generators.py"),
        ),
        help="Path strictly to trap4_twin_generators.py for mandatory O5 Trap-4 audit",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--o2-m-cal", type=int, default=100)
    parser.add_argument("--o2-m-test", type=int, default=200)
    parser.add_argument("--twin-pairs", type=int, default=300)
    parser.add_argument("--steps-mpnn", type=int, default=400)
    parser.add_argument("--steps-motif", type=int, default=400)
    parser.add_argument("--steps-transformer", type=int, default=300)
    parser.add_argument("--o2-steps-mpnn", type=int, default=360)
    parser.add_argument("--o2-steps-motif", type=int, default=360)
    parser.add_argument("--o2-steps-transformer", type=int, default=300)
    parser.add_argument("--trap4-mpnn-steps", type=int, default=240)
    parser.add_argument("--shuffled-mpnn-steps", type=int, default=300)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    res = run_stage1_pilot(
        models_dir=args.models_dir,
        out_json=args.out_json,
        trap4_module_path=args.trap4_module_path,
        workers=args.workers,
        o2_m_cal=args.o2_m_cal,
        o2_m_test=args.o2_m_test,
        twin_pairs_per_family=args.twin_pairs,
        steps_mpnn=args.steps_mpnn,
        steps_motif=args.steps_motif,
        steps_transformer=args.steps_transformer,
        o2_steps_mpnn=args.o2_steps_mpnn,
        o2_steps_motif=args.o2_steps_motif,
        o2_steps_transformer=args.o2_steps_transformer,
        trap4_mpnn_steps=args.trap4_mpnn_steps,
        shuffled_mpnn_steps=args.shuffled_mpnn_steps,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "schema": SCHEMA_R8_ORDER_STAGE1,
                "epistemic_banner": EPISTEMIC_BANNER,
                "kernel_authority": KERNEL_AUTHORITY,
                "raw_json_sha256": res["raw_json_sha256"],
                "raw_json_bytes": res["raw_json_bytes"],
                "alerts_count": len(res["payload"]["alerts"]),
                "total_elapsed_s": res["payload"]["total_elapsed_s"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
