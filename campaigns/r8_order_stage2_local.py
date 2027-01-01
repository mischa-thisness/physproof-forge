#!/usr/bin/env python3
"""Round 8 Job ORDER — Stage 2 Local O5 Verification, Full ORDER-2 Baselines & ORDER-3 O3 Training.

Runs all local Stage-2 deliverables cleanly on the fixed Round 8 ORDER stack (strictly blind
to the sealed exam — NEVER opens or imports ``r8_order_exam_worlds.py``):

  1. **Full Stage-2 ORDER-2 Spacetime Models (``O1``):**
     - Generates 4,000 stratified paired training orders across ``N in {128, 256, 512, 1024}``
       plus 1,000 ``val`` orders (``N in {256, 512, 1024}``) and 200 ``N = 2048`` preview orders
       via ``generate_stratified_matched_batch(..., enforce_trap1=True)`` (paired Trap-1 PASS).
     - Trains and freezes ``LogisticRegressionL2``, ``SmallDecisionTree``, ``BoostedStumpsEnsemble``,
       ``SparsePatternRuleSelector (<= 6)``, and Trivial 3-feature controls, saving full
       reconstructable weights/trees to ``<models_dir>/order2_spacetime.json``.
     - Runs from-scratch Shuffled-label controls on ``ORDER-2`` (``n_shuffles = 5``, honest
       between-shuffle Student-t 95% CI, ``strict=True``) and ``ORDER-3`` ``mpnn`` (400 steps).
  2. **Full Stage-2 O3 Dimension Estimation (``N = 256``, ``double_cone + box`` -> blind ``ball + slab``, ``n = 800``):**
     - Trains and freezes all ``ORDER-2`` estimators (``RidgeRegressionL2``, ``SmallDecisionTree``,
       ``BoostedStumpsEnsemble``, ``Sparse <= 6``, ``f2``-only controls, raw & ``[2, 5]``-clamped
       Myrheim-Meyer ``d_MM(f_2)``) in ``<models_dir>/dim/order2_o3_dim.json``.
     - Trains all 9 ``ORDER-3`` ``dim`` models (``mpnn``, ``motif``, ``transformer`` x 3 seeds
       ``20270101..20270103``, 800 steps each at ``N = 256``), enforcing BatchNorm=0,
       ``params <= 10M``, and permutation/batch invariance ``<= 1e-5``, saving checkpoints to
       ``<models_dir>/dim/`` and reporting individual seeds, 3-seed mean MAE, and 3-seed ensemble MAE.
  3. **Full Stage-2 O2 Curvature Ladder (``4D, H*tau = 1.00``, ``M_cal = 500``, ``M_test = 500``/class):**
     - Evaluates ``f_2`` (MAP-4b), ``s_{1/4}``, ``LR-35`` (``l2 = 0.1, 1.0``), ``Patterns-21``,
       ``Boosted-35``, and ``Sparse <= 6`` across ``N in {256, 512, 1024, 1280, 1650, 2048}``
       plus flat-vs-flat null control at ``N = 1,650`` (500+500), computing probit ``N_95``
       with bootstrap 95% CIs and saving to ``<models_dir>/order2_o2.json``.
  4. **Mandatory O5 Re-Verification (Fixed Trap-4 Twins + Amended O5 Equivalence + Shuffled Controls):**
     - Loads ONLY ``trap4_twin_generators.py`` (verified against expected SHA-256).
     - Enforces the 2027-01-01 pre-Stage-2 amended O5 rule: entire 95% CIs of accuracy and
       ROC-AUC lie inside ``[0.45, 0.55]`` (no ``covers 0.50`` requirement; original v1 rule
       recorded as informational ``legacy_o5_v1_pass``), evaluated on ``4,000`` held-out twin
       orders (``2,000 + 2,000``) per twin family and size (``N = 256, 512``) across the 3
       twin-implemented families (``flat_4d_double_cone``, ``ds_4d_double_cone``, ``layered_3``).
     - Runs Trap-4a discriminators trained on ``500 + 500`` strictly disjoint twin pairs
       (``ORDER-2`` ``LogisticRegressionL2``, ``BoostedStumpsEnsemble``, ``ORDER-3`` ``mpnn``)
       and evaluated on the ``2,000 + 2,000 = 4,000`` held-out twin orders.
     - Runs Trap-4b (threshold-free ROC-AUC + KS) on frozen Stage-2 ``ORDER-2`` and
       ``ORDER-3`` ``dim`` models across all ``4,000`` held-out twin orders per family.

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
SCHEMA_R8_ORDER_STAGE2_LOCAL: str = "physproof-r8-order-stage2-local/v1"
SCHEMA_FROZEN_ORDER2: str = "physproof-r8-order2-frozen/v1"

EXPECTED_TRAP4_SHA256: str = "2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386"
STAGE2_O1_TRAIN_COUNTS: dict[int, int] = {128: 1000, 256: 1000, 512: 1000, 1024: 1000}  # sum = 4,000
STAGE2_O1_VAL_COUNTS: dict[int, int] = {256: 300, 512: 300, 1024: 400}                  # sum = 1,000
STAGE2_O1_PREVIEW_N2048_COUNT: int = 200
STAGE2_O2_SIZES: tuple[int, ...] = (256, 512, 1024, 1280, 1650, 2048)
STAGE2_O3_TRAIN_REGIONS: tuple[str, ...] = ("double_cone", "box")
STAGE2_O3_UNSEEN_REGIONS: tuple[str, ...] = ("ball", "slab")
STAGE2_SEEDS: tuple[int, ...] = models.MODEL_SEEDS  # (20270101, 20270102, 20270103)
STAGE2_BOOTSTRAP_SEED: int = models.BOOTSTRAP_SEED  # 20270199
STAGE2_TWIN_FAMILIES: tuple[str, ...] = (
    "flat_4d_double_cone",
    "ds_4d_double_cone",
    "layered_3",
)
STAGE2_TWIN_SIZES: tuple[int, ...] = (256, 512)
O5_TWIN_MIN_EVAL_ORDERS: int = 4000
O5_TWIN_DEFAULT_EVAL_PAIRS: int = 2000
O5_TWIN_DEFAULT_TRAIN_PAIRS: int = 500

FORBIDDEN_EXAM_FILENAMES: frozenset[str] = frozenset(
    {
        "r8_order_exam_worlds.py",
        "test_r8_order_exam_worlds.py",
    }
)


class Stage2LocalError(ValueError):
    """Fail-closed validation error for Round 8 ORDER Stage-2 local execution."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Helpers (Hashing, Stats, Holm-Bonferroni, Safe Loader)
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


def _log(msg: str) -> None:
    print(f"[r8-order-s2] {msg}", file=sys.stderr, flush=True)


def compute_file_sha256(path: str | Path) -> str:
    """Compute exact lowercase SHA-256 hex digest of a file."""
    p = Path(path)
    if not p.is_file():
        raise Stage2LocalError(f"File not found for SHA-256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Atomically write canonical JSON with fsync and return its SHA-256 hex digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return compute_file_sha256(p)


def roc_auc_tie_aware(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    return worlds._roc_auc_tie_aware(neg_scores, pos_scores)


def ks_two_sample(xs: Sequence[float], ys: Sequence[float]) -> float:
    return worlds._ks_two_sample(xs, ys)


def bootstrap_roc_auc_ci(
    neg_scores: Sequence[float],
    pos_scores: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = STAGE2_BOOTSTRAP_SEED,
) -> dict[str, float]:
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
    n_eval: int | None = None,
    min_n_eval: int = O5_TWIN_MIN_EVAL_ORDERS,
) -> dict[str, Any]:
    """Check amended O5 equivalence: entire 95% CIs lie inside [0.45, 0.55] (no covers-0.50 requirement).

    Under the 2027-01-01 pre-Stage-2 plan amendment, O5 drops the ``covers 0.50`` requirement and
    raises twin evaluation sample size to ``4,000`` orders (``2,000 + 2,000``) per twin family and
    size. When ``n_eval`` is provided, ``n_eval >= min_n_eval`` is enforced for
    ``strict_o5_band_pass``. The original v1 rule (requiring both ``covers 0.50`` AND
    ``ci_within_band``) is preserved as the informational field ``legacy_o5_v1_pass``.
    """
    a_lo, a_hi = float(acc_ci95[0]), float(acc_ci95[1])
    u_lo, u_hi = float(auc_ci95[0]), float(auc_ci95[1])
    acc_covers = a_lo <= 0.50 <= a_hi
    acc_in_band = (band_lo <= a_lo) and (a_hi <= band_hi)
    auc_covers = u_lo <= 0.50 <= u_hi
    auc_in_band = (band_lo <= u_lo) and (u_hi <= band_hi)
    sample_ok = True if n_eval is None else (int(n_eval) >= int(min_n_eval))
    amended_pass = bool(acc_in_band and auc_in_band and sample_ok)
    legacy_v1_pass = bool(acc_covers and acc_in_band and auc_covers and auc_in_band)
    return {
        "o5_rule_version": "amended_2027-01-01_equivalence_band_only",
        "strict_o5_band_pass": amended_pass,
        "amended_o5_pass": amended_pass,
        "legacy_o5_v1_pass": legacy_v1_pass,
        "covers_050_and_point_in_band": bool(
            acc_covers and auc_covers and (band_lo <= accuracy <= band_hi) and (band_lo <= roc_auc <= band_hi)
        ),
        "acc_covers_050": acc_covers,
        "acc_ci_within_band": acc_in_band,
        "auc_covers_050": auc_covers,
        "auc_ci_within_band": auc_in_band,
        "n_eval": int(n_eval) if n_eval is not None else None,
        "min_n_eval": int(min_n_eval),
        "sample_size_sufficient": sample_ok,
        "band": [float(band_lo), float(band_hi)],
    }


def evaluate_binary_predictions(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.0,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    yt = [int(y) for y in y_true]
    sc = [float(s) for s in scores]
    n = len(yt)
    if n == 0 or len(sc) != n:
        raise Stage2LocalError("y_true and scores must be non-empty equal-length sequences")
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
            raise Stage2LocalError("families length mismatch")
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


def load_trap4_twin_module(module_path: str | Path, *, expected_sha256: str | None = EXPECTED_TRAP4_SHA256) -> Any:
    """Safely load ONLY ``trap4_twin_generators.py`` and verify its exact SHA-256."""
    p = Path(module_path).resolve()
    if p.name in FORBIDDEN_EXAM_FILENAMES or "exam_worlds" in p.name:
        raise Stage2LocalError(f"Forbidden sealed-exam import blocked: {p.name}")
    if p.name != "trap4_twin_generators.py":
        raise Stage2LocalError(f"Only trap4_twin_generators.py is allowed, got {p.name!r}")
    if not p.is_file():
        raise Stage2LocalError(f"Trap-4 twin module not found: {p}")
    actual_sha = compute_file_sha256(p)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise Stage2LocalError(
            f"Trap-4 twin SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    spec = importlib.util.spec_from_file_location("r8_trap4_twin_generators_v2", str(p))
    if spec is None or spec.loader is None:
        raise Stage2LocalError(f"Unable to build module spec for {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Exact Frozen Serialization & Pure-Stdlib Scoring for ORDER-2 Models (Stage 3 Ready!)
# ---------------------------------------------------------------------------
def serialize_order2_model(model: Any, feature_names: Sequence[str]) -> dict[str, Any]:
    """Serialize any fitted ORDER-2 model to self-contained JSON with bit-exact scoring parity."""
    names = [str(f) for f in feature_names]
    if isinstance(model, baselines.LogisticRegressionL2):
        return {
            "kind": "logistic_l2",
            "feature_names": names,
            "classes": list(model.classes_),
            "l2": float(model.l2),
            "standardize": bool(model.standardize),
            "scaler_mean": list(model.scaler_.mean_) if model.scaler_ is not None else None,
            "scaler_std": list(model.scaler_.std_) if model.scaler_ is not None else None,
            "weights_std_scale": [list(w) for w in model.weights_],
            "bias_std_scale": list(model.bias_),
            "raw_linear_rule": model.export_linear_rule(names),
        }
    if isinstance(model, baselines.RidgeRegressionL2):
        return {
            "kind": "ridge_l2",
            "feature_names": names,
            "l2": float(model.l2),
            "standardize": bool(model.standardize),
            "scaler_mean": list(model.scaler_.mean_) if model.scaler_ is not None else None,
            "scaler_std": list(model.scaler_.std_) if model.scaler_ is not None else None,
            "weights_std_scale": list(model.weights_),
            "bias_std_scale": float(model.bias_),
            "raw_linear_rule": model.export_linear_rule(names),
        }
    if isinstance(model, baselines.SmallDecisionTree):
        exported = model.export_rule_tree(names)
        return {
            "kind": "decision_tree",
            "task": str(model.task),
            "max_depth": int(model.max_depth),
            "feature_names": names,
            "classes": list(model.classes_),
            "tree": exported["tree"],
        }
    if isinstance(model, baselines.BoostedStumpsEnsemble):
        return {
            "kind": "boosted_stumps",
            "task": str(model.task),
            "feature_names": names,
            "classes": list(model.classes_),
            "n_estimators": int(model.n_estimators),
            "max_depth": int(model.max_depth),
            "learning_rate": float(model.learning_rate),
            "base_score": float(model.base_score_),
            "trees": [t.export_rule_tree(names)["tree"] for t in model.trees_],
        }
    if isinstance(model, baselines.SparsePatternRuleSelector):
        assert model.model_ is not None
        return {
            "kind": "sparse_pattern_rule",
            "task": str(model.task),
            "max_patterns": int(model.max_patterns),
            "selected_patterns": list(model.selected_names_),
            "selection_path": list(model.selection_path_),
            "inner_model": serialize_order2_model(model.model_, model.selected_names_),
        }
    raise Stage2LocalError(f"Unsupported ORDER-2 model for serialization: {type(model).__name__}")


def _traverse_serialized_tree(node: Mapping[str, Any], feat_map: Mapping[str, float]) -> Mapping[str, Any]:
    cur = node
    while not cur["leaf"]:
        val = float(feat_map[str(cur["feature"])])
        cur = cur["le"] if val <= float(cur["threshold"]) else cur["gt"]
    return cur


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def score_frozen_order2_model(
    model_spec: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> list[float]:
    """Score feature records using a serialized frozen ORDER-2 model.

    Returns positive-class probability ``P(y = 1)`` for binary classification models and
    continuous scalar predictions for regression models.
    """
    kind = str(model_spec["kind"])
    if kind == "sparse_pattern_rule":
        return score_frozen_order2_model(model_spec["inner_model"], records)
    if kind == "scalar_threshold":
        fname = str(model_spec["feature_name"])
        sgn = float(model_spec.get("sign", 1.0))
        return [sgn * float((r["scalars"] if "scalars" in r else r)[fname]) for r in records]

    fnames = [str(f) for f in model_spec["feature_names"]]
    x_mat = baselines.select_feature_matrix(records, fnames)

    if kind == "logistic_l2":
        means = model_spec["scaler_mean"]
        stds = model_spec["scaler_std"]
        w = [float(v) for v in model_spec["weights_std_scale"][0]]
        b = float(model_spec["bias_std_scale"][0])
        out: list[float] = []
        for row in x_mat:
            if means is not None and stds is not None:
                xr = [(row[j] - float(means[j])) / float(stds[j]) for j in range(len(w))]
            else:
                xr = row
            z = b + math.fsum(w[j] * xr[j] for j in range(len(w)))
            out.append(_sigmoid(z))
        return out

    if kind == "ridge_l2":
        means = model_spec["scaler_mean"]
        stds = model_spec["scaler_std"]
        w = [float(v) for v in model_spec["weights_std_scale"]]
        b = float(model_spec["bias_std_scale"])
        out = []
        for row in x_mat:
            if means is not None and stds is not None:
                xr = [(row[j] - float(means[j])) / float(stds[j]) for j in range(len(w))]
            else:
                xr = row
            out.append(b + math.fsum(w[j] * xr[j] for j in range(len(w))))
        return out

    if kind == "decision_tree":
        tree = model_spec["tree"]
        task = str(model_spec["task"])
        out = []
        for row in x_mat:
            fmap = {nm: val for nm, val in zip(fnames, row)}
            leaf = _traverse_serialized_tree(tree, fmap)
            if task == "classification":
                out.append(float(leaf["class_probs"][1]))
            else:
                out.append(float(leaf["value"]))
        return out

    if kind == "boosted_stumps":
        base = float(model_spec["base_score"])
        lr = float(model_spec["learning_rate"])
        trees = model_spec["trees"]
        task = str(model_spec["task"])
        out = []
        for row in x_mat:
            fmap = {nm: val for nm, val in zip(fnames, row)}
            sc = base
            for tr in trees:
                sc += lr * float(_traverse_serialized_tree(tr, fmap)["value"])
            out.append(_sigmoid(sc) if task == "binary" else sc)
        return out

    raise Stage2LocalError(f"Unknown frozen ORDER-2 model kind: {kind!r}")


# ---------------------------------------------------------------------------
# Multiprocessing Workers (Top-Level Picklable for 'spawn' Context)
# ---------------------------------------------------------------------------
def _worker_extract_one(adj: Any, include_spectra: bool = True) -> dict[str, Any]:
    return baselines.extract_poset_features(
        adj, validate=True, include_spectra=include_spectra, backend="numpy"
    )


def _worker_gen_o2_record_only(args: tuple[int, int, str, int, float, bool]) -> tuple[int, dict[str, Any]]:
    """Generate one O2 equal-volume 4D flat/dS order, verify poset, and return ONLY (label, 35-feature record)."""
    n_pts, cls_y, split_name, idx, h_tau, include_spectra = args
    if cls_y == 0 or h_tau == 0.0:
        s_seed = worlds.derive_world_seed(
            f"s2_o2_c{cls_y}", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{h_tau}"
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
            "s2_o2_ds", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{h_tau}"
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
        f"s2_perm_o2_c{cls_y}", n_pts, split_name, idx, extra=f"h{h_tau}"
    )
    inp = worlds.to_model_input(sample, p_seed, output_backend="numpy", verify_poset=False)
    rec = baselines.extract_poset_features(
        inp.adj, validate=True, include_spectra=include_spectra, backend="numpy"
    )
    return cls_y, rec


def _worker_gen_dim_item(args: tuple[int, str, int, str, str, int]) -> tuple[dict[str, Any], dict[str, Any], Any]:
    n_pts, fam, dim, region, split_name, idx = args
    rng = random.Random(
        worlds.derive_world_seed("s2_dim_cfg", n_pts, split_name, idx, dim=dim, region=region, extra=fam)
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
        fam, n_pts, split_name, idx, dim=dim, region=region, extra=f"s2dim_c{curv}_a{aspect}"
    )
    sample = worlds.generate_spacetime_order(
        fam, n_pts, dim, region, s_seed, curvature=curv, aspect=aspect, backend="numpy", verify_poset=True
    )
    p_seed = worlds.derive_world_seed("s2_perm_dim", n_pts, split_name, idx, dim=dim, region=region, extra=fam)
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


def _worker_gen_trap4_pair(
    args: tuple[str, int, int, str, str] | tuple[str, int, int, str, str, str],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    if len(args) == 6:
        fam_name, n_pts, idx, trap4_path, expected_sha, split_tag = args
    else:
        fam_name, n_pts, idx, trap4_path, expected_sha = args
        split_tag = "trap4"
    t4 = load_trap4_twin_module(trap4_path, expected_sha256=expected_sha)
    seed_1a = worlds.derive_world_seed(f"s2_trap4_1a_{fam_name}", n_pts, split_tag, idx)
    perm_1a = worlds.derive_world_seed(f"s2_trap4_1a_perm_{fam_name}", n_pts, split_tag, idx)
    seed_1b = worlds.derive_world_seed(f"s2_trap4_1b_{fam_name}", n_pts, split_tag, idx)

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
        raise Stage2LocalError(f"Unknown Trap-4 family: {fam_name!r}")

    inp_a = worlds.to_model_input(s_a, perm_1a, output_backend="numpy", verify_poset=False)
    adj_b = t_b.to_numpy().astype("uint8", copy=False)
    worlds.assert_valid_strict_poset(adj_b)
    rec_a = baselines.extract_poset_features(inp_a.adj, validate=True, include_spectra=True, backend="numpy")
    rec_b = baselines.extract_poset_features(adj_b, validate=True, include_spectra=True, backend="numpy")
    return rec_a, rec_b, inp_a.adj, adj_b


# ---------------------------------------------------------------------------
# GPU Training & Inference Helpers (ORDER-3)
# ---------------------------------------------------------------------------
def _permute_tensor_batch(adj_t: Any, rng: random.Random) -> Any:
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
    batch_size: int = 16,
    device: Any = None,
) -> list[float]:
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


def train_order3_on_pool(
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
    eval_every: int = 100,
    shuffle_train_labels: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Train an ORDER-3 model on an in-memory pool with pre/post BatchNorm, param, and invariance guards."""
    import torch

    t0 = time.perf_counter()
    models._set_all_seeds(seed)
    model = models.build_order_model(arch).to(device=device)
    out_key = models._task_output_key(task)
    higher_is_better = task != "dim"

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

    probe_n = max(n for n in sizes if n <= 512) if any(n <= 512 for n in sizes) else sizes[0]
    probe_batch = torch.stack([torch.as_tensor(a, dtype=torch.uint8, device=device) for a in pools[probe_n][0][:4]], dim=0)
    pre_guards = models.run_all_model_guards(model, probe_batch, max_params=models.MAX_PARAM_BUDGET, seed=seed, n_perms=10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    warmup = min(max(10, steps // 15), max(1, steps // 4))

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
    val_bsz = 16 if len(val_adjs) > 0 and len(val_adjs[0]) <= 256 else 8

    for step in range(1, int(steps) + 1):
        n_pts = sizes[(step - 1) % len(sizes)]
        adjs_n, ys_n, idx0, idx1 = pools[n_pts]
        bsz = int(batch_size_by_n.get(n_pts, 16))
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
            raise Stage2LocalError(f"Non-finite loss for arch={arch} task={task} seed={seed} step={step}")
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
                f"  [train] arch={arch} task={task} seed={seed} shuf={shuffle_train_labels} "
                f"step={step}/{steps} loss={loss.item():.4f} val={'mae' if task == 'dim' else 'acc'}={metric:.4f} best={best_metric:.4f}"
            )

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
        "seed": int(seed),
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


# ---------------------------------------------------------------------------
# Section 1: Stage-2 O1 Spacetime ORDER-2 + Shuffled-Label Controls
# ---------------------------------------------------------------------------
def run_stage2_o1_spacetime(
    *,
    models_dir: Path,
    workers: int = 10,
    shuffled_mpnn_steps: int = 400,
    device: Any = None,
) -> dict[str, Any]:
    """Generate 4,000 stratified paired train + 1,000 val + 200 N=2048 preview, fit & freeze ORDER-2, run shuffled controls."""
    import torch

    t0 = time.perf_counter()
    _log("=== SECTION 1: STAGE-2 O1 SPACETIME (4,000 train + 1,000 val + 200 N=2048 preview) ===")

    # Verify fixed ORDER-2 torch.round backend explicitly!
    tiny = worlds.generate_spacetime_order("flat", 32, 4, "double_cone", 77, backend="numpy")
    r_np = baselines.extract_poset_features(tiny.adj, validate=True, include_spectra=True, backend="numpy")
    r_th = baselines.extract_poset_features(tiny.adj, validate=True, include_spectra=True, backend="torch")
    max_be_diff = max(abs(r_np["scalars"][k] - r_th["scalars"][k]) for k in baselines.FULL_FEATURE_NAMES)
    if max_be_diff > 1e-11:
        raise Stage2LocalError(f"ORDER-2 torch vs numpy feature mismatch: {max_be_diff:.3e}")
    torch_backend_check = {"passed": True, "backend_used": r_th["backend"], "max_abs_diff_vs_numpy": max_be_diff}
    _log(f"  -> ORDER-2 torch.round backend parity verified: {torch_backend_check}")

    specs = (
        [("train", n, cnt, 110000 + n) for n, cnt in sorted(STAGE2_O1_TRAIN_COUNTS.items())]
        + [("val", n, cnt, 210000 + n) for n, cnt in sorted(STAGE2_O1_VAL_COUNTS.items())]
        + [("val_preview", 2048, STAGE2_O1_PREVIEW_N2048_COUNT, 212048)]
    )

    trap_reports: dict[str, Any] = {}
    records_by_split: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "val": {}, "val_preview": {}}
    # Retain adjs ONLY for train (N <= 512) and val (N <= 1024) for ORDER-3 mpnn shuffled-label control
    shuf_train_adjs: dict[int, tuple[list[Any], list[float]]] = {}
    shuf_val_adjs: dict[int, tuple[list[Any], list[int]]] = {}
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "val_preview": []}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for split, n_pts, total_cnt, batch_seed in specs:
            half = total_cnt // 2
            tg0 = time.perf_counter()
            _log(f"  O1 generating {split} N={n_pts} ({total_cnt} stratified paired orders)...")
            batch = worlds.generate_stratified_matched_batch(
                n_pts,
                half,
                "val" if split == "val_preview" else split,
                batch_seed,
                matched=True,
                backend="numpy",
                verify_poset=True,
                enforce_trap1=True,
            )
            tg = time.perf_counter() - tg0
            model_inputs = batch["model_inputs"]
            inputs = [inp for inp, _ in model_inputs]
            infos = [info for _, info in model_inputs]
            fams = [str(info["family"]) for info in infos]
            labels = [int(info["label"]) for info in infos]

            # Trap 2 ordering leak (pooled + per-family) & metadata stripping
            for inp in inputs:
                worlds.assert_model_input_stripped(inp)
            leak_rep = worlds.validate_no_order_leak(inputs, families=fams, fail_closed=True)
            t1_rep = batch["trap1_report"]
            assert t1_rep is not None and t1_rep["passed"]

            adjs = [inp.adj for inp in inputs]
            tf0 = time.perf_counter()
            recs = list(ex.map(_worker_extract_one, adjs, [True] * len(adjs), chunksize=max(1, len(adjs) // (workers * 2))))
            tf = time.perf_counter() - tf0

            perm_check = baselines.assert_permutation_invariant(
                lambda a: baselines.extract_poset_features(a, validate=True, include_spectra=True, backend="numpy"),
                adjs[0],
                rng=STAGE2_SEEDS[0] + n_pts,
                n_trials=3,
            )

            trap_reports[f"{split}_N{n_pts}"] = {
                "split": split,
                "n_elements": n_pts,
                "n_total": len(adjs),
                "gen_s": round(tg, 2),
                "feat_s": round(tf, 2),
                "trap1_paired_report": t1_rep,
                "f2_rejection_stats": batch.get("f2_rejection_stats"),
                "trap2_order_leak": leak_rep,
                "trap5_strict_poset_passed": True,
                "order2_perm_invariance": perm_check,
            }
            rej_st = batch.get("f2_rejection_stats") or {}
            _log(
                f"    -> {split} N={n_pts}: gen={tg:.1f}s feat={tf:.1f}s | Trap1_paired=PASS "
                f"(pooled_df2={t1_rep['abs_delta_f2']:.5f}, f2_nonlin_auc={t1_rep['f2_distribution_audit']['nonlinear_max_auc']:.4f}, "
                f"f2_rej={rej_st.get('n_rejected_total', 0)}/{rej_st.get('n_spacetime_draws', 0)}) | "
                f"Trap2=PASS"
            )

            ids = [f"{split}|N{n_pts}|b{batch_seed}|i{i}" for i in range(len(adjs))]
            split_ids[split].extend(ids)
            records_by_split[split][n_pts] = {"records": recs, "labels": labels, "families": fams}

            if split == "train" and n_pts <= 512:
                shuf_train_adjs[n_pts] = (adjs, [float(y) for y in labels])
            elif split == "val":
                shuf_val_adjs[n_pts] = (adjs, labels)
            del batch, model_inputs, inputs, adjs

    disjoint_rep = baselines.assert_disjoint_splits(
        split_ids["train"], split_ids["val"] + split_ids["val_preview"], context="stage2_o1_train_vs_val"
    )

    # Assemble 4,000-order training feature matrices
    tr_recs: list[dict[str, Any]] = []
    tr_y: list[int] = []
    for n_pts in sorted(records_by_split["train"].keys()):
        cell = records_by_split["train"][n_pts]
        tr_recs.extend(cell["records"])
        tr_y.extend(cell["labels"])

    x_tr_full = baselines.select_feature_matrix(tr_recs, baselines.FULL_FEATURE_NAMES)
    x_tr_pat = baselines.select_feature_matrix(tr_recs, baselines.PATTERN_FEATURE_NAMES)
    x_tr_triv = baselines.select_feature_matrix(tr_recs, baselines.TRIVIAL_FEATURE_NAMES)

    _log(f"  O1 fitting all ORDER-2 models on {len(tr_y)} stratified paired training orders...")
    logreg_01 = baselines.LogisticRegressionL2(l2=1e-2, max_iter=120).fit(x_tr_full, tr_y)
    assert logreg_01.scaler_ is not None
    scaler_guard = baselines.assert_scaler_fit_on_train_only(logreg_01.scaler_, x_tr_full)
    logreg_10 = baselines.LogisticRegressionL2(l2=1.0, max_iter=120).fit(x_tr_full, tr_y)
    tree = baselines.SmallDecisionTree(task="classification", max_depth=4).fit(x_tr_full, tr_y)
    boosted = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr_full, tr_y)
    sparse = baselines.SparsePatternRuleSelector(
        task="binary", max_patterns=6, l2=1e-2, cv_folds=5, seed=STAGE2_SEEDS[0]
    ).fit(x_tr_pat, tr_y, pattern_names=baselines.PATTERN_FEATURE_NAMES)
    triv_logreg = baselines.LogisticRegressionL2(l2=1e-2).fit(x_tr_triv, tr_y)
    triv_boosted = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr_triv, tr_y)

    # Serialize frozen models & verify exact round-trip scoring parity (< 1e-12)
    serialized_models = {
        "logistic_l2_0p01_35": serialize_order2_model(logreg_01, baselines.FULL_FEATURE_NAMES),
        "logistic_l2_1p0_35": serialize_order2_model(logreg_10, baselines.FULL_FEATURE_NAMES),
        "decision_tree_d4_35": serialize_order2_model(tree, baselines.FULL_FEATURE_NAMES),
        "boosted_stumps_16_35": serialize_order2_model(boosted, baselines.FULL_FEATURE_NAMES),
        "sparse_pattern_le6": serialize_order2_model(sparse, baselines.PATTERN_FEATURE_NAMES),
        "trivial_logistic_3": serialize_order2_model(triv_logreg, baselines.TRIVIAL_FEATURE_NAMES),
        "trivial_boosted_3": serialize_order2_model(triv_boosted, baselines.TRIVIAL_FEATURE_NAMES),
    }

    probe_recs = records_by_split["val"][1024]["records"][:32]
    live_probe_map = {
        "logistic_l2_0p01_35": [p[1] for p in logreg_01.predict_proba(baselines.select_feature_matrix(probe_recs, baselines.FULL_FEATURE_NAMES))],
        "boosted_stumps_16_35": [p[1] for p in boosted.predict_proba(baselines.select_feature_matrix(probe_recs, baselines.FULL_FEATURE_NAMES))],
        "decision_tree_d4_35": [p[1] for p in tree.predict_proba(baselines.select_feature_matrix(probe_recs, baselines.FULL_FEATURE_NAMES))],
        "sparse_pattern_le6": [p[1] for p in sparse.predict_proba(baselines.select_feature_matrix(probe_recs, baselines.PATTERN_FEATURE_NAMES))],
    }
    max_ser_diff = 0.0
    for m_key, live_p in live_probe_map.items():
        frz_p = score_frozen_order2_model(serialized_models[m_key], probe_recs)
        diff = max(abs(a - b) for a, b in zip(live_p, frz_p))
        max_ser_diff = max(max_ser_diff, diff)
    if max_ser_diff > 1e-12:
        raise Stage2LocalError(f"Frozen ORDER-2 serialization parity drift {max_ser_diff:.3e} > 1e-12")

    def _eval_subset(recs: Sequence[Mapping[str, Any]], ys: Sequence[int], fams: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m_key, spec in serialized_models.items():
            probs = score_frozen_order2_model(spec, recs)
            out[m_key] = evaluate_binary_predictions(ys, [p - 0.5 for p in probs], threshold=0.0, families=fams)
        return out

    val_per_size: dict[str, Any] = {}
    val_all_recs: list[dict[str, Any]] = []
    val_all_y: list[int] = []
    val_all_fams: list[str] = []
    for n_pts in sorted(records_by_split["val"].keys()):
        cell = records_by_split["val"][n_pts]
        val_per_size[f"N{n_pts}"] = _eval_subset(cell["records"], cell["labels"], cell["families"])
        val_all_recs.extend(cell["records"])
        val_all_y.extend(cell["labels"])
        val_all_fams.extend(cell["families"])

    val_pooled = _eval_subset(val_all_recs, val_all_y, val_all_fams)
    prev_2048 = records_by_split["val_preview"][2048]
    val_n2048_preview = _eval_subset(prev_2048["records"], prev_2048["labels"], prev_2048["families"])

    # Select best_simple strictly on val N=1,024 class-balanced macro error (non-trivial models only!)
    candidate_names = ("logistic_l2_0p01_35", "logistic_l2_1p0_35", "decision_tree_d4_35", "boosted_stumps_16_35", "sparse_pattern_le6")
    best_simple_name = min(
        candidate_names,
        key=lambda m: float(val_per_size["N1024"][m].get("class_balanced_macro_error", val_per_size["N1024"][m]["error_rate"])),
    )
    _log(
        f"  -> O1 ORDER-2 val(N=1024): best_simple={best_simple_name} "
        f"(acc={val_per_size['N1024'][best_simple_name]['accuracy']:.4f}, "
        f"macro_err={val_per_size['N1024'][best_simple_name]['class_balanced_macro_error']:.4f}) | "
        f"N=2048 preview acc={val_n2048_preview[best_simple_name]['accuracy']:.4f}"
    )

    # Mandatory Shuffled-Label Control on ORDER-2 (n_shuffles=5, honest between-shuffle Student-t 95% CI, strict=True!)
    x_va_full = baselines.select_feature_matrix(val_all_recs, baselines.FULL_FEATURE_NAMES)
    shuf_lr = baselines.run_shuffled_label_control(
        x_tr_full,
        tr_y,
        x_va_full,
        val_all_y,
        lambda: baselines.LogisticRegressionL2(l2=1e-2, max_iter=80),
        seed=STAGE2_SEEDS[0] + 101,
        n_shuffles=5,
        chance_level=0.5,
        n_boot=1000,
        strict=True,
    )
    shuf_bst = baselines.run_shuffled_label_control(
        x_tr_full,
        tr_y,
        x_va_full,
        val_all_y,
        lambda: baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2),
        seed=STAGE2_SEEDS[0] + 202,
        n_shuffles=5,
        chance_level=0.5,
        n_boot=1000,
        strict=True,
    )
    _log(
        f"  -> ORDER-2 shuffled-label (Student-t strict=True): "
        f"logreg acc={shuf_lr['accuracy']:.4f} t_ci={shuf_lr['chance_ci95']} PASS | "
        f"boosted acc={shuf_bst['accuracy']:.4f} t_ci={shuf_bst['chance_ci95']} PASS"
    )

    # Mandatory Shuffled-Label Control on ORDER-3 mpnn (from scratch, 400 steps on 3,000 train orders N<=512)
    dev = device if device is not None else models._resolve_device()
    shuf_ckpt = models_dir / "s2_mpnn_spacetime_shuffled_ctrl.pt"
    shuf_mdl, shuf_mpnn_train = train_order3_on_pool(
        arch="mpnn",
        task="spacetime",
        train_pools_by_n=shuf_train_adjs,
        val_adjs=shuf_val_adjs[512][0],
        val_targets=[float(y) for y in shuf_val_adjs[512][1]],
        steps=int(shuffled_mpnn_steps),
        batch_size_by_n={128: 16, 256: 16, 512: 16},
        seed=STAGE2_SEEDS[0] + 303,
        lr=3e-4,
        ckpt_path=shuf_ckpt,
        device=dev,
        eval_every=100,
        shuffle_train_labels=True,
    )
    shuf_all_sc: list[float] = []
    shuf_all_y: list[int] = []
    shuf_mpnn_per_size: dict[str, Any] = {}
    for n_pts in sorted(shuf_val_adjs.keys()):
        v_adjs, v_ys = shuf_val_adjs[n_pts]
        sc = _score_adj_list_with_model(shuf_mdl, v_adjs, output_key="spacetime_logit", batch_size=8, device=dev)
        o5c = baselines.evaluate_o5_chance_check(v_ys, [1 if s > 0.0 else 0 for s in sc], chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED)
        auc_c = bootstrap_roc_auc_ci(
            [s for s, y in zip(sc, v_ys) if y == 0],
            [s for s, y in zip(sc, v_ys) if y == 1],
            n_boot=1000,
            seed=STAGE2_BOOTSTRAP_SEED,
        )
        shuf_mpnn_per_size[f"N{n_pts}"] = {**o5c, "roc_auc": auc_c["auc"], "roc_auc_ci95": [auc_c["ci95_lo"], auc_c["ci95_hi"]]}
        shuf_all_sc.extend(sc)
        shuf_all_y.extend(v_ys)
    shuf_mpnn_o5 = baselines.evaluate_o5_chance_check(
        shuf_all_y, [1 if s > 0.0 else 0 for s in shuf_all_sc], chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED
    )
    shuf_mpnn_auc = bootstrap_roc_auc_ci(
        [s for s, y in zip(shuf_all_sc, shuf_all_y) if y == 0],
        [s for s, y in zip(shuf_all_sc, shuf_all_y) if y == 1],
        n_boot=1000,
        seed=STAGE2_BOOTSTRAP_SEED,
    )
    shuf_mpnn_eq = evaluate_o5_dual_equivalence(
        accuracy=shuf_mpnn_o5["accuracy"],
        acc_ci95=shuf_mpnn_o5["wilson_ci95"],
        roc_auc=shuf_mpnn_auc["auc"],
        auc_ci95=[shuf_mpnn_auc["ci95_lo"], shuf_mpnn_auc["ci95_hi"]],
        n_eval=len(shuf_all_y),
        min_n_eval=1000,
    )
    shuf_mpnn_report = {
        "train": shuf_mpnn_train,
        "val_pooled": {
            **shuf_mpnn_o5,
            "roc_auc": shuf_mpnn_auc["auc"],
            "roc_auc_ci95": [shuf_mpnn_auc["ci95_lo"], shuf_mpnn_auc["ci95_hi"]],
            "equivalence": shuf_mpnn_eq,
        },
        "val_per_size": shuf_mpnn_per_size,
    }
    _log(
        f"  -> ORDER-3 mpnn shuffled-label: acc={shuf_mpnn_o5['accuracy']:.4f} "
        f"wilson={shuf_mpnn_o5['wilson_ci95']} auc={shuf_mpnn_auc['auc']:.4f} eq={shuf_mpnn_eq['strict_o5_band_pass']}"
    )
    del shuf_mdl, shuf_train_adjs, shuf_val_adjs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    frozen_payload = {
        "schema": SCHEMA_FROZEN_ORDER2,
        "task": "spacetime_o1",
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "train_counts": {str(k): v for k, v in STAGE2_O1_TRAIN_COUNTS.items()},
        "val_counts": {str(k): v for k, v in STAGE2_O1_VAL_COUNTS.items()},
        "preview_n2048_count": STAGE2_O1_PREVIEW_N2048_COUNT,
        "best_simple_val_n1024": best_simple_name,
        "sparse_selected_patterns": list(sparse.selected_names_),
        "serialization_max_abs_diff": max_ser_diff,
        "scaler_train_only_guard": scaler_guard,
        "torch_backend_parity": torch_backend_check,
        "disjoint_splits": disjoint_rep,
        "trap_reports": trap_reports,
        "val_per_size": val_per_size,
        "val_pooled": val_pooled,
        "val_n2048_preview": val_n2048_preview,
        "models": serialized_models,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "order2_spacetime.json"
    sha = atomic_write_json(out_path, frozen_payload)
    _log(f"  -> Saved frozen {out_path.name} (SHA-256: {sha})")

    return {
        "frozen_json_filename": out_path.name,
        "frozen_json_sha256": sha,
        "summary": {k: v for k, v in frozen_payload.items() if k != "models"},
        "serialized_models": serialized_models,
        "shuffled_label_controls": {
            "order2_logistic_l2": shuf_lr,
            "order2_boosted_stumps": shuf_bst,
            "order3_mpnn": shuf_mpnn_report,
        },
    }


# ---------------------------------------------------------------------------
# Section 2: Stage-2 O3 Dimension Estimation (ORDER-2 + 9 ORDER-3 Checkpoints)
# ---------------------------------------------------------------------------
def run_stage2_o3_dimension(
    *,
    models_dir: Path,
    n_pts: int = 256,
    train_per_cell: int = 100,
    in_region_per_cell: int = 20,
    blind_unseen_total: int = 800,
    steps_per_model: int = 800,
    workers: int = 10,
    device: Any = None,
) -> dict[str, Any]:
    """Run full Stage-2 O3 ORDER-2 baselines + 9 ORDER-3 dim models (3 archs x 3 seeds, 800 steps each)."""
    import torch

    t0 = time.perf_counter()
    dim_dir = models_dir / "dim"
    dim_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else models._resolve_device()

    fams = ("flat", "ds", "ads")
    dims = worlds.TRAIN_DIMS

    tr_tasks = [
        (int(n_pts), fam, int(dim), reg, "train", i)
        for fam in fams
        for reg in STAGE2_O3_TRAIN_REGIONS
        for dim in dims
        for i in range(int(train_per_cell))
    ]
    ir_tasks = [
        (int(n_pts), fam, int(dim), reg, "val_inreg", i)
        for fam in fams
        for reg in STAGE2_O3_TRAIN_REGIONS
        for dim in dims
        for i in range(int(in_region_per_cell))
    ]
    # Exact n = 800 balanced blind unseen-region orders: 100 per (region, dim) cell across (ball, slab) x (2,3,4,5)
    n_reg_dim_cells = len(STAGE2_O3_UNSEEN_REGIONS) * len(dims)
    if blind_unseen_total % n_reg_dim_cells != 0:
        raise Stage2LocalError(f"blind_unseen_total={blind_unseen_total} must be divisible by {n_reg_dim_cells}")
    per_reg_dim = blind_unseen_total // n_reg_dim_cells
    un_tasks: list[tuple[int, str, int, str, str, int]] = []
    cell_counter = 0
    for reg in STAGE2_O3_UNSEEN_REGIONS:
        for dim in dims:
            base_c, rem_c = divmod(per_reg_dim, len(fams))
            for f_i, fam in enumerate(fams):
                cnt_f = base_c + (1 if ((f_i + cell_counter) % len(fams)) < rem_c else 0)
                for idx in range(cnt_f):
                    un_tasks.append((int(n_pts), fam, int(dim), reg, "val_unseen", idx))
            cell_counter += 1

    _log(
        f"=== SECTION 2: STAGE-2 O3 DIMENSION (N={n_pts}, train={len(tr_tasks)} {STAGE2_O3_TRAIN_REGIONS}, "
        f"in_reg_val={len(ir_tasks)}, blind_unseen={len(un_tasks)} {STAGE2_O3_UNSEEN_REGIONS}) ==="
    )
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        tr_out = list(ex.map(_worker_gen_dim_item, tr_tasks, chunksize=16))
        ir_out = list(ex.map(_worker_gen_dim_item, ir_tasks, chunksize=8))
        un_out = list(ex.map(_worker_gen_dim_item, un_tasks, chunksize=8))

    def _unpack(items: Sequence[tuple[dict[str, Any], dict[str, Any], Any]]) -> dict[str, Any]:
        metas = [x[0] for x in items]
        recs = [x[1] for x in items]
        adjs = [x[2] for x in items]
        ys = [float(m["dim"]) for m in metas]
        return {"metas": metas, "records": recs, "adjs": adjs, "dims": ys}

    ds_tr = _unpack(tr_out)
    ds_ir = _unpack(ir_out)
    ds_un = _unpack(un_out)

    # Fit ORDER-2 O3 estimators strictly on ds_tr
    x_tr = baselines.select_feature_matrix(ds_tr["records"], baselines.FULL_FEATURE_NAMES)
    x_tr_f2 = baselines.select_feature_matrix(ds_tr["records"], ("pair_fraction",))
    x_tr_pat = baselines.select_feature_matrix(ds_tr["records"], baselines.PATTERN_FEATURE_NAMES)

    ridge_001 = baselines.RidgeRegressionL2(l2=1e-2).fit(x_tr, ds_tr["dims"])
    ridge_010 = baselines.RidgeRegressionL2(l2=1e-1).fit(x_tr, ds_tr["dims"])
    tree_r = baselines.SmallDecisionTree(task="regression", max_depth=4).fit(x_tr, ds_tr["dims"])
    boost_r = baselines.BoostedStumpsEnsemble(task="regression", n_estimators=16, max_depth=2).fit(x_tr, ds_tr["dims"])
    sparse_r = baselines.SparsePatternRuleSelector(
        task="regression", max_patterns=6, l2=1e-2, cv_folds=5, seed=STAGE2_SEEDS[0]
    ).fit(x_tr_pat, ds_tr["dims"], pattern_names=baselines.PATTERN_FEATURE_NAMES)
    f2_tree = baselines.SmallDecisionTree(task="regression", max_depth=4).fit(x_tr_f2, ds_tr["dims"])
    f2_boost = baselines.BoostedStumpsEnsemble(task="regression", n_estimators=16, max_depth=2).fit(x_tr_f2, ds_tr["dims"])

    serialized_o2_dim = {
        "ridge_l2_0p01_35": serialize_order2_model(ridge_001, baselines.FULL_FEATURE_NAMES),
        "ridge_l2_0p1_35": serialize_order2_model(ridge_010, baselines.FULL_FEATURE_NAMES),
        "decision_tree_d4_35": serialize_order2_model(tree_r, baselines.FULL_FEATURE_NAMES),
        "boosted_stumps_16_35": serialize_order2_model(boost_r, baselines.FULL_FEATURE_NAMES),
        "sparse_pattern_le6": serialize_order2_model(sparse_r, baselines.PATTERN_FEATURE_NAMES),
        "f2_only_tree": serialize_order2_model(f2_tree, ("pair_fraction",)),
        "f2_only_boosted": serialize_order2_model(f2_boost, ("pair_fraction",)),
    }

    mm_raw_un = [float(r["myrheim_meyer_dim"]) for r in ds_un["records"]]
    mm_clamp_un = [max(2.0, min(5.0, v)) for v in mm_raw_un]

    def _summarize_preds(preds: Sequence[float], ds_eval: Mapping[str, Any]) -> dict[str, Any]:
        true_d = ds_eval["dims"]
        mm_r = [float(r["myrheim_meyer_dim"]) for r in ds_eval["records"]]
        mm_c = [max(2.0, min(5.0, v)) for v in mm_r]
        vs_raw = baselines.evaluate_o3_dimension_mae(true_d, preds, mm_r, n_boot=2000, seed=STAGE2_BOOTSTRAP_SEED)
        vs_clamp = baselines.evaluate_o3_dimension_mae(true_d, preds, mm_c, n_boot=2000, seed=STAGE2_BOOTSTRAP_SEED)
        by_reg: dict[str, list[float]] = {}
        by_dim: dict[str, list[float]] = {}
        by_fam: dict[str, list[float]] = {}
        for m, p, y in zip(ds_eval["metas"], preds, true_d):
            err = abs(float(p) - float(y))
            by_reg.setdefault(str(m["region"]), []).append(err)
            by_dim.setdefault(f"d{int(y)}", []).append(err)
            by_fam.setdefault(str(m["family"]), []).append(err)
        return {
            "mae": vs_raw["model_mae"],
            "mae_ci95": vs_raw["model_mae_ci95"],
            "mm_raw_mae": vs_raw["myrheim_meyer_mae"],
            "ratio_vs_mm_raw": vs_raw["mae_ratio"],
            "ratio_vs_mm_raw_ci95": vs_raw["mae_ratio_ci95"],
            "mm_clamped_mae": vs_clamp["myrheim_meyer_mae"],
            "ratio_vs_mm_clamped": vs_clamp["mae_ratio"],
            "ratio_vs_mm_clamped_ci95": vs_clamp["mae_ratio_ci95"],
            "passes_o3_point": bool(vs_raw["passes_o3_point"] and vs_clamp["passes_o3_point"]),
            "passes_o3_ci_upper": bool(vs_raw["passes_o3_ci_upper"] and vs_clamp["passes_o3_ci_upper"]),
            "per_region_mae": {k: sum(v) / float(len(v)) for k, v in sorted(by_reg.items())},
            "per_dim_mae": {k: sum(v) / float(len(v)) for k, v in sorted(by_dim.items())},
            "per_family_mae": {k: sum(v) / float(len(v)) for k, v in sorted(by_fam.items())},
        }

    order2_unseen_metrics = {
        "mm_raw": _summarize_preds(mm_raw_un, ds_un),
        "mm_clamped_2_5": _summarize_preds(mm_clamp_un, ds_un),
        "constant_3_5": _summarize_preds([3.5] * len(ds_un["dims"]), ds_un),
    }
    order2_in_region_metrics: dict[str, Any] = {
        "mm_raw": _summarize_preds([float(r["myrheim_meyer_dim"]) for r in ds_ir["records"]], ds_ir),
        "mm_clamped_2_5": _summarize_preds([max(2.0, min(5.0, float(r["myrheim_meyer_dim"]))) for r in ds_ir["records"]], ds_ir),
    }
    for m_key, spec in serialized_o2_dim.items():
        order2_unseen_metrics[m_key] = _summarize_preds(score_frozen_order2_model(spec, ds_un["records"]), ds_un)
        order2_in_region_metrics[m_key] = _summarize_preds(score_frozen_order2_model(spec, ds_ir["records"]), ds_ir)

    _log(
        f"  -> O3 ORDER-2 unseen(n={len(ds_un['dims'])}): mm_raw={order2_unseen_metrics['mm_raw']['mae']:.4f}, "
        f"mm_clamp={order2_unseen_metrics['mm_clamped_2_5']['mae']:.4f}, "
        f"f2_boost={order2_unseen_metrics['f2_only_boosted']['mae']:.4f}, "
        f"ridge0.01={order2_unseen_metrics['ridge_l2_0p01_35']['mae']:.4f}, "
        f"ridge0.1={order2_unseen_metrics['ridge_l2_0p1_35']['mae']:.4f}, "
        f"boost35={order2_unseen_metrics['boosted_stumps_16_35']['mae']:.4f}"
    )

    order2_dim_payload = {
        "schema": SCHEMA_FROZEN_ORDER2,
        "task": "dim_o3",
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "n_elements": int(n_pts),
        "train_regions": list(STAGE2_O3_TRAIN_REGIONS),
        "unseen_regions": list(STAGE2_O3_UNSEEN_REGIONS),
        "n_train": len(ds_tr["dims"]),
        "n_val_in_region": len(ds_ir["dims"]),
        "n_blind_unseen": len(ds_un["dims"]),
        "sparse_selected_patterns": list(sparse_r.selected_names_),
        "unseen_region_metrics": order2_unseen_metrics,
        "in_region_metrics": order2_in_region_metrics,
        "models": serialized_o2_dim,
    }
    o2_dim_path = dim_dir / "order2_o3_dim.json"
    o2_dim_sha = atomic_write_json(o2_dim_path, order2_dim_payload)

    # Train all 9 ORDER-3 dim models (mpnn, motif, transformer x 3 seeds, 800 steps each at N=256!)
    order3_dim_results: dict[str, Any] = {}
    frozen_seed0_models: dict[str, Any] = {}

    for arch in ("mpnn", "motif", "transformer"):
        per_seed: dict[str, Any] = {}
        preds_un_seeds: list[list[float]] = []
        preds_ir_seeds: list[list[float]] = []
        for s_idx, seed in enumerate(STAGE2_SEEDS):
            ckpt = dim_dir / f"dim_{arch}_seed{seed}_best.pt"
            mdl, tr_rep = train_order3_on_pool(
                arch=arch,
                task="dim",
                train_pools_by_n={int(n_pts): (ds_tr["adjs"], ds_tr["dims"])},
                val_adjs=ds_ir["adjs"],
                val_targets=ds_ir["dims"],
                steps=int(steps_per_model),
                batch_size_by_n={int(n_pts): 16},
                seed=int(seed),
                lr=3e-4,
                ckpt_path=ckpt,
                device=dev,
                eval_every=100,
            )
            p_un = _score_adj_list_with_model(mdl, ds_un["adjs"], output_key="dim_pred", batch_size=16, device=dev)
            p_ir = _score_adj_list_with_model(mdl, ds_ir["adjs"], output_key="dim_pred", batch_size=16, device=dev)
            preds_un_seeds.append(p_un)
            preds_ir_seeds.append(p_ir)
            per_seed[str(seed)] = {
                "train": tr_rep,
                "in_region": _summarize_preds(p_ir, ds_ir),
                "blind_unseen": _summarize_preds(p_un, ds_un),
            }
            if s_idx == 0:
                frozen_seed0_models[arch] = mdl
            else:
                del mdl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 3-seed mean MAE (primary per Plan §4.3) AND 3-seed prediction ensemble MAE
        seed_maes_un = [per_seed[str(s)]["blind_unseen"]["mae"] for s in STAGE2_SEEDS]
        seed_maes_ir = [per_seed[str(s)]["in_region"]["mae"] for s in STAGE2_SEEDS]
        mean_mae_un = sum(seed_maes_un) / float(len(seed_maes_un))
        sd_mae_un = math.sqrt(sum((v - mean_mae_un) ** 2 for v in seed_maes_un) / float(max(1, len(seed_maes_un) - 1)))
        ens_un = [sum(preds_un_seeds[k][i] for k in range(len(STAGE2_SEEDS))) / float(len(STAGE2_SEEDS)) for i in range(len(ds_un["dims"]))]
        ens_ir = [sum(preds_ir_seeds[k][i] for k in range(len(STAGE2_SEEDS))) / float(len(STAGE2_SEEDS)) for i in range(len(ds_ir["dims"]))]
        ens_un_rep = _summarize_preds(ens_un, ds_un)
        ens_ir_rep = _summarize_preds(ens_ir, ds_ir)

        order3_dim_results[arch] = {
            "per_seed": per_seed,
            "three_seed_mean_unseen_mae": mean_mae_un,
            "three_seed_sd_unseen_mae": sd_mae_un,
            "three_seed_mean_ratio_vs_mm_raw": mean_mae_un / order2_unseen_metrics["mm_raw"]["mae"],
            "three_seed_mean_ratio_vs_mm_clamped": mean_mae_un / order2_unseen_metrics["mm_clamped_2_5"]["mae"],
            "three_seed_mean_in_region_mae": sum(seed_maes_ir) / float(len(seed_maes_ir)),
            "three_seed_ensemble_unseen": ens_un_rep,
            "three_seed_ensemble_in_region": ens_ir_rep,
        }
        _log(
            f"  -> O3 ORDER-3 {arch} (3 seeds x {steps_per_model} steps): "
            f"3-seed mean unseen MAE={mean_mae_un:.4f}+/-{sd_mae_un:.4f} "
            f"(ratio_raw={mean_mae_un/order2_unseen_metrics['mm_raw']['mae']:.3f}, "
            f"ratio_clamp={mean_mae_un/order2_unseen_metrics['mm_clamped_2_5']['mae']:.3f}) | "
            f"ensemble MAE={ens_un_rep['mae']:.4f} | in_reg mean={sum(seed_maes_ir)/3.0:.4f}"
        )

    dim_summary = {
        "schema": SCHEMA_R8_ORDER_STAGE2_LOCAL,
        "section": "o3_dimension",
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "order2_o3_json_filename": o2_dim_path.name,
        "order2_o3_json_sha256": o2_dim_sha,
        "order2_unseen_metrics": order2_unseen_metrics,
        "order2_in_region_metrics": order2_in_region_metrics,
        "order3_dim_9models": order3_dim_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    dim_sum_path = dim_dir / "dim_summary.json"
    dim_sum_sha = atomic_write_json(dim_sum_path, dim_summary)

    del ds_tr, ds_ir, ds_un
    return {
        "summary": dim_summary,
        "dim_summary_sha256": dim_sum_sha,
        "order2_dim_serialized": serialized_o2_dim,
        "frozen_order3_dim_seed0": frozen_seed0_models,
    }


# ---------------------------------------------------------------------------
# Section 3: Stage-2 O2 Curvature Full Ladder (M_cal=500, M_test=500/class)
# ---------------------------------------------------------------------------
def evaluate_o2_order2_for_size(
    cal_y: Sequence[int],
    cal_recs: Sequence[Mapping[str, Any]],
    test_y: Sequence[int],
    test_recs: Sequence[Mapping[str, Any]],
    *,
    n_pts: int,
) -> dict[str, Any]:
    """Fit all ORDER-2 models strictly on cal (500+500) and evaluate on held-out test (500+500)."""
    # 1. f_2 alone (MAP-4b)
    cal_f2 = [float(r["pair_fraction"]) for r in cal_recs]
    test_f2 = [float(r["pair_fraction"]) for r in test_recs]
    tau_f2, cal_bacc_f2 = models._calibrate_binary_threshold(cal_f2, cal_y)
    pred_f2 = [1 if v > tau_f2 else 0 for v in test_f2]
    rep_f2 = baselines.evaluate_o2_map4b_accuracy(test_y, pred_f2)
    rep_f2["cal_threshold"] = tau_f2
    rep_f2["cal_balanced_acc"] = cal_bacc_f2
    rep_f2["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(test_f2, test_y) if y == 0], [s for s, y in zip(test_f2, test_y) if y == 1]
    )

    # 2. s_{1/4} alone
    cal_s14 = [float(r["s_quarter"]) for r in cal_recs]
    test_s14 = [float(r["s_quarter"]) for r in test_recs]
    mu0_s = sum(v for v, y in zip(cal_s14, cal_y) if y == 0) / float(max(1, list(cal_y).count(0)))
    mu1_s = sum(v for v, y in zip(cal_s14, cal_y) if y == 1) / float(max(1, list(cal_y).count(1)))
    sgn_s = 1.0 if mu1_s >= mu0_s else -1.0
    cal_s14_o = [sgn_s * v for v in cal_s14]
    test_s14_o = [sgn_s * v for v in test_s14]
    tau_s14, cal_bacc_s14 = models._calibrate_binary_threshold(cal_s14_o, cal_y)
    pred_s14 = [1 if v > tau_s14 else 0 for v in test_s14_o]
    rep_s14 = baselines.evaluate_o2_map4b_accuracy(test_y, pred_s14)
    rep_s14["cal_threshold"] = tau_s14
    rep_s14["cal_sign"] = sgn_s
    rep_s14["cal_balanced_acc"] = cal_bacc_s14
    rep_s14["roc_auc"] = roc_auc_tie_aware(
        [s for s, y in zip(test_s14_o, test_y) if y == 0], [s for s, y in zip(test_s14_o, test_y) if y == 1]
    )

    # 3. LR-35 (l2=0.1 and l2=1.0), Patterns-21 (l2=1.0), Boosted-35, Sparse <=6
    x_cal = baselines.select_feature_matrix(cal_recs, baselines.FULL_FEATURE_NAMES)
    x_test = baselines.select_feature_matrix(test_recs, baselines.FULL_FEATURE_NAMES)
    x_cal_pat = baselines.select_feature_matrix(cal_recs, baselines.PATTERN_FEATURE_NAMES)
    x_test_pat = baselines.select_feature_matrix(test_recs, baselines.PATTERN_FEATURE_NAMES)

    lr_01 = baselines.LogisticRegressionL2(l2=0.1, max_iter=120).fit(x_cal, cal_y)
    lr_10 = baselines.LogisticRegressionL2(l2=1.0, max_iter=120).fit(x_cal, cal_y)
    lr_pat = baselines.LogisticRegressionL2(l2=1.0, max_iter=120).fit(x_cal_pat, cal_y)
    bst = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_cal, cal_y)
    sp = baselines.SparsePatternRuleSelector(
        task="binary", max_patterns=6, l2=0.1, cv_folds=5, seed=STAGE2_SEEDS[0] + int(n_pts)
    ).fit(x_cal_pat, cal_y, pattern_names=baselines.PATTERN_FEATURE_NAMES)

    serialized = {
        "f2_map4b": {"kind": "scalar_threshold", "feature_name": "pair_fraction", "sign": 1.0, "threshold": tau_f2},
        "s_quarter": {"kind": "scalar_threshold", "feature_name": "s_quarter", "sign": sgn_s, "threshold": tau_s14},
        "logistic_l2_0p1_35": serialize_order2_model(lr_01, baselines.FULL_FEATURE_NAMES),
        "logistic_l2_1p0_35": serialize_order2_model(lr_10, baselines.FULL_FEATURE_NAMES),
        "patterns_21_lr_1p0": serialize_order2_model(lr_pat, baselines.PATTERN_FEATURE_NAMES),
        "boosted_stumps_16_35": serialize_order2_model(bst, baselines.FULL_FEATURE_NAMES),
        "sparse_patterns_le6": serialize_order2_model(sp, baselines.PATTERN_FEATURE_NAMES),
    }

    def _eval_prob_model(mdl: Any, x_te: Sequence[Sequence[float]]) -> tuple[dict[str, Any], list[int]]:
        p1 = [pr[1] for pr in mdl.predict_proba(x_te)]
        preds = [1 if p > 0.5 else 0 for p in p1]
        rep = baselines.evaluate_o2_map4b_accuracy(test_y, preds)
        rep["roc_auc"] = roc_auc_tie_aware(
            [s for s, y in zip(p1, test_y) if y == 0], [s for s, y in zip(p1, test_y) if y == 1]
        )
        return rep, [1 if p == y else 0 for p, y in zip(preds, test_y)]

    rep_lr01, fl_lr01 = _eval_prob_model(lr_01, x_test)
    rep_lr10, fl_lr10 = _eval_prob_model(lr_10, x_test)
    rep_pat, fl_pat = _eval_prob_model(lr_pat, x_test_pat)
    rep_bst, fl_bst = _eval_prob_model(bst, x_test)
    rep_sp, fl_sp = _eval_prob_model(sp, x_test_pat)
    rep_sp["selected_patterns"] = list(sp.selected_names_)

    return {
        "n_elements": int(n_pts),
        "m_cal_per_class": len(cal_y) // 2,
        "m_test_per_class": len(test_y) // 2,
        "metrics": {
            "f2_map4b": rep_f2,
            "s_quarter": rep_s14,
            "logistic_l2_0p1_35": rep_lr01,
            "logistic_l2_1p0_35": rep_lr10,
            "patterns_21_lr_1p0": rep_pat,
            "boosted_stumps_16_35": rep_bst,
            "sparse_patterns_le6": rep_sp,
        },
        "correct_flags": {
            "f2_map4b": [1 if p == y else 0 for p, y in zip(pred_f2, test_y)],
            "s_quarter": [1 if p == y else 0 for p, y in zip(pred_s14, test_y)],
            "logistic_l2_0p1_35": fl_lr01,
            "logistic_l2_1p0_35": fl_lr10,
            "patterns_21_lr_1p0": fl_pat,
            "boosted_stumps_16_35": fl_bst,
            "sparse_patterns_le6": fl_sp,
        },
        "models": serialized,
    }


def run_stage2_o2_curvature(
    *,
    models_dir: Path,
    sizes: Sequence[int] = STAGE2_O2_SIZES,
    m_cal: int = 500,
    m_test: int = 500,
    h_tau: float = 1.0,
    workers: int = 10,
) -> dict[str, Any]:
    """Run full Stage-2 O2 ladder (N=256..2048, M_cal=500, M_test=500/class) + flat-vs-flat null at N=1,650."""
    t0 = time.perf_counter()
    _log(f"=== SECTION 3: STAGE-2 O2 CURVATURE LADDER ({list(sizes)}, M_cal={m_cal}, M_test={m_test}/class) ===")

    per_size: dict[str, Any] = {}
    models_by_size: dict[str, Any] = {}
    flags_by_model: dict[str, dict[int, list[int]]] = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for n_pts in [int(s) for s in sizes]:
            ts = time.perf_counter()
            cal_tasks = [(n_pts, c, "cal", i, float(h_tau), True) for c in (0, 1) for i in range(int(m_cal))]
            test_tasks = [(n_pts, c, "test", i, float(h_tau), True) for c in (0, 1) for i in range(int(m_test))]
            _log(f"  O2 N={n_pts}: generating & extracting 35 features for {len(cal_tasks)+len(test_tasks)} orders...")
            cal_res = list(ex.map(_worker_gen_o2_record_only, cal_tasks, chunksize=max(1, len(cal_tasks) // (workers * 2))))
            test_res = list(ex.map(_worker_gen_o2_record_only, test_tasks, chunksize=max(1, len(test_tasks) // (workers * 2))))

            cal_y = [x[0] for x in cal_res]
            cal_recs = [x[1] for x in cal_res]
            test_y = [x[0] for x in test_res]
            test_recs = [x[1] for x in test_res]

            rep = evaluate_o2_order2_for_size(cal_y, cal_recs, test_y, test_recs, n_pts=n_pts)
            for m_key, fl in rep["correct_flags"].items():
                flags_by_model.setdefault(m_key, {})[n_pts] = fl
            per_size[f"N{n_pts}"] = {
                "n_elements": n_pts,
                "m_cal_per_class": int(m_cal),
                "m_test_per_class": int(m_test),
                "metrics": rep["metrics"],
                "elapsed_s": round(time.perf_counter() - ts, 2),
            }
            models_by_size[f"N{n_pts}"] = rep["models"]
            m = rep["metrics"]
            _log(
                f"    -> O2 N={n_pts} ({per_size[f'N{n_pts}']['elapsed_s']:.1f}s): "
                f"f2={m['f2_map4b']['accuracy']:.4f} (auc={m['f2_map4b']['roc_auc']:.4f}), "
                f"s14={m['s_quarter']['accuracy']:.4f}, "
                f"lr0.1={m['logistic_l2_0p1_35']['accuracy']:.4f}, "
                f"lr1.0={m['logistic_l2_1p0_35']['accuracy']:.4f}, "
                f"pat21={m['patterns_21_lr_1p0']['accuracy']:.4f}, "
                f"bst35={m['boosted_stumps_16_35']['accuracy']:.4f}, "
                f"sp6={m['sparse_patterns_le6']['accuracy']:.4f}"
            )

        # Flat-vs-flat null control at N=1,650 (500+500 held-out orders) evaluated with frozen N=1650 O2 models!
        _log(f"  O2 flat-vs-flat null control (H*tau=0.00, N=1650, {m_test}+{m_test} orders)...")
        null_tasks = [(1650, c, "null_test", i, 0.0, True) for c in (0, 1) for i in range(int(m_test))]
        null_res = list(ex.map(_worker_gen_o2_record_only, null_tasks, chunksize=max(1, len(null_tasks) // (workers * 2))))
        null_y = [x[0] for x in null_res]
        null_recs = [x[1] for x in null_res]

    null_eval: dict[str, Any] = {}
    for m_key, spec in models_by_size["N1650"].items():
        scores = score_frozen_order2_model(spec, null_recs)
        thr = float(spec["threshold"]) if spec["kind"] == "scalar_threshold" else 0.5
        preds = [1 if s > thr else 0 for s in scores]
        o5c = baselines.evaluate_o5_chance_check(null_y, preds, chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED)
        auc_ci = bootstrap_roc_auc_ci(
            [s for s, y in zip(scores, null_y) if y == 0],
            [s for s, y in zip(scores, null_y) if y == 1],
            n_boot=1000,
            seed=STAGE2_BOOTSTRAP_SEED,
        )
        null_eval[m_key] = {
            **o5c,
            "roc_auc": auc_ci["auc"],
            "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
            "equivalence": evaluate_o5_dual_equivalence(
                accuracy=o5c["accuracy"],
                acc_ci95=o5c["wilson_ci95"],
                roc_auc=auc_ci["auc"],
                auc_ci95=[auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
                n_eval=len(null_y),
                min_n_eval=1000,
            ),
        }

    ns_sorted = sorted(int(s) for s in sizes)
    n95_probit: dict[str, Any] = {}
    for m_key, fl_by_n in sorted(flags_by_model.items()):
        n95_probit[m_key] = models._bootstrap_n95_ci(
            ns_sorted, fl_by_n, target_acc=0.95, n_boot=2000, seed=STAGE2_BOOTSTRAP_SEED
        )
        _log(
            f"  -> O2 N_95 probit {m_key:24s}: point={n95_probit[m_key]['point']} "
            f"CI95=[{n95_probit[m_key]['ci95_lo']}, {n95_probit[m_key]['ci95_hi']}]"
        )

    o2_payload = {
        "schema": SCHEMA_FROZEN_ORDER2,
        "task": "curvature_o2",
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "h_tau": float(h_tau),
        "sizes": ns_sorted,
        "m_cal_per_class": int(m_cal),
        "m_test_per_class": int(m_test),
        "per_size": per_size,
        "n95_probit_bootstrap": n95_probit,
        "flat_vs_flat_null_n1650": null_eval,
        "models_by_size": models_by_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "order2_o2.json"
    sha = atomic_write_json(out_path, o2_payload)
    _log(f"  -> Saved frozen {out_path.name} (SHA-256: {sha})")

    return {
        "frozen_json_filename": out_path.name,
        "frozen_json_sha256": sha,
        "summary": {k: v for k, v in o2_payload.items() if k != "models_by_size"},
    }


# ---------------------------------------------------------------------------
# Section 4: Mandatory O5 Re-Verification (Fixed Trap-4 Twins, 4,000 eval orders/twin)
# ---------------------------------------------------------------------------
def run_stage2_o5_verification(
    *,
    trap4_module_path: str | Path,
    frozen_order2_specs: Mapping[str, Mapping[str, Any]],
    frozen_order3_dim_models: Mapping[str, Any],
    models_dir: Path,
    n_pairs_per_family: int = O5_TWIN_DEFAULT_EVAL_PAIRS,
    n_train_pairs_per_family: int = O5_TWIN_DEFAULT_TRAIN_PAIRS,
    sizes: Sequence[int] = STAGE2_TWIN_SIZES,
    mpnn_steps: int = 240,
    workers: int = 8,
    device: Any = None,
) -> dict[str, Any]:
    """Re-verify amended O5 Trap-4a & Trap-4b on 4,000 held-out eval orders (2,000+2,000) per twin family & size."""
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    trap4_sha = compute_file_sha256(trap4_module_path)
    load_trap4_twin_module(trap4_module_path, expected_sha256=EXPECTED_TRAP4_SHA256)
    _log(
        f"=== SECTION 4: STAGE-2 O5 TRAP-4 RE-VERIFICATION (SHA={trap4_sha[:16]}..., "
        f"train={n_train_pairs_per_family} pairs, eval={n_pairs_per_family} pairs = {2 * int(n_pairs_per_family)} orders/fam, "
        f"sizes={list(sizes)}) ==="
    )

    o5_dir = models_dir / "o5_trap4"
    o5_dir.mkdir(parents=True, exist_ok=True)
    per_size: dict[str, Any] = {}
    leak_flags: list[str] = []
    all_amended_ok = True
    all_legacy_v1_ok = True

    for n_pts in [int(s) for s in sizes]:
        size_key = f"N{n_pts}"
        per_fam: dict[str, Any] = {}
        pvals_lr: dict[str, float] = {}
        pvals_bst: dict[str, float] = {}
        pvals_mpnn: dict[str, float] = {}

        for fam_idx, fam_name in enumerate(STAGE2_TWIN_FAMILIES):
            tf0 = time.perf_counter()
            _log(
                f"  O5 Trap-4 generating {n_train_pairs_per_family} train + {n_pairs_per_family} eval pairs "
                f"({2 * int(n_pairs_per_family)} eval orders) for {fam_name} at N={n_pts}..."
            )
            train_tasks = [
                (fam_name, n_pts, i, str(trap4_module_path), EXPECTED_TRAP4_SHA256, "trap4_train")
                for i in range(int(n_train_pairs_per_family))
            ]
            eval_tasks = [
                (fam_name, n_pts, i, str(trap4_module_path), EXPECTED_TRAP4_SHA256, "trap4_eval")
                for i in range(int(n_pairs_per_family))
            ]
            ctx = mp.get_context("spawn")
            w_eff = max(1, min(8, int(workers)))
            with ProcessPoolExecutor(max_workers=w_eff, mp_context=ctx) as ex:
                train_pairs = list(ex.map(_worker_gen_trap4_pair, train_tasks, chunksize=max(1, len(train_tasks) // (w_eff * 2))))
                eval_pairs = list(ex.map(_worker_gen_trap4_pair, eval_tasks, chunksize=max(1, len(eval_tasks) // (w_eff * 2))))

            tr_recs_1a = [p[0] for p in train_pairs]
            tr_recs_1b = [p[1] for p in train_pairs]
            tr_adjs_1a = [p[2] for p in train_pairs]
            tr_adjs_1b = [p[3] for p in train_pairs]

            recs_1a = [p[0] for p in eval_pairs]
            recs_1b = [p[1] for p in eval_pairs]
            adjs_1a = [p[2] for p in eval_pairs]
            adjs_1b = [p[3] for p in eval_pairs]

            feat_diag: dict[str, Any] = {}
            for fn in ("pair_fraction", "links_per_event", "n0_ratio", "n1_ratio", "p3_4_frac", "s_quarter"):
                va = [float(r[fn]) for r in recs_1a]
                vb = [float(r[fn]) for r in recs_1b]
                ma = sum(va) / float(len(va))
                mb = sum(vb) / float(len(vb))
                sa = math.sqrt(sum((v - ma) ** 2 for v in va) / float(len(va)))
                sb = math.sqrt(sum((v - mb) ** 2 for v in vb) / float(len(vb)))
                pooled_sd = math.sqrt(0.5 * (sa * sa + sb * sb))
                feat_diag[fn] = {
                    "mean_1a": ma,
                    "std_1a": sa,
                    "mean_1b": mb,
                    "std_1b": sb,
                    "cohen_d": (mb - ma) / pooled_sd if pooled_sd > 1e-12 else 0.0,
                    "roc_auc": roc_auc_tie_aware(va, vb),
                    "ks_stat": ks_two_sample(va, vb),
                }

            # Strictly disjoint splits: trap4_train (500+500) -> trap4_eval (2,000+2,000 = 4,000 held-out orders)
            n_tr = len(tr_recs_1a)
            n_te = len(recs_1a)
            tr_recs = tr_recs_1a + tr_recs_1b
            tr_y = [0] * n_tr + [1] * n_tr
            te_recs = recs_1a + recs_1b
            te_y = [0] * n_te + [1] * n_te
            te_adjs = adjs_1a + adjs_1b

            x_tr = baselines.select_feature_matrix(tr_recs, baselines.FULL_FEATURE_NAMES)
            x_te = baselines.select_feature_matrix(te_recs, baselines.FULL_FEATURE_NAMES)

            # Trap 4a-1: ORDER-2 LogisticRegressionL2
            lr_d = baselines.LogisticRegressionL2(l2=1e-2, max_iter=100).fit(x_tr, tr_y)
            lr_p = [pr[1] for pr in lr_d.predict_proba(x_te)]
            lr_o5 = baselines.evaluate_o5_chance_check(te_y, [1 if p > 0.5 else 0 for p in lr_p], chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED)
            lr_auc = bootstrap_roc_auc_ci([s for s, y in zip(lr_p, te_y) if y == 0], [s for s, y in zip(lr_p, te_y) if y == 1], n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED)
            lr_eq = evaluate_o5_dual_equivalence(
                accuracy=lr_o5["accuracy"],
                acc_ci95=lr_o5["wilson_ci95"],
                roc_auc=lr_auc["auc"],
                auc_ci95=[lr_auc["ci95_lo"], lr_auc["ci95_hi"]],
                n_eval=len(te_y),
                min_n_eval=O5_TWIN_MIN_EVAL_ORDERS,
            )
            pvals_lr[fam_name] = lr_o5["exact_binomial_p"]

            # Trap 4a-2: ORDER-2 BoostedStumpsEnsemble
            bst_d = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr, tr_y)
            bst_p = [pr[1] for pr in bst_d.predict_proba(x_te)]
            bst_o5 = baselines.evaluate_o5_chance_check(te_y, [1 if p > 0.5 else 0 for p in bst_p], chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 1)
            bst_auc = bootstrap_roc_auc_ci([s for s, y in zip(bst_p, te_y) if y == 0], [s for s, y in zip(bst_p, te_y) if y == 1], n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 1)
            bst_eq = evaluate_o5_dual_equivalence(
                accuracy=bst_o5["accuracy"],
                acc_ci95=bst_o5["wilson_ci95"],
                roc_auc=bst_auc["auc"],
                auc_ci95=[bst_auc["ci95_lo"], bst_auc["ci95_hi"]],
                n_eval=len(te_y),
                min_n_eval=O5_TWIN_MIN_EVAL_ORDERS,
            )
            pvals_bst[fam_name] = bst_o5["exact_binomial_p"]

            # Trap 4a-3: ORDER-3 mpnn discriminator (inner 80/20 on trap4_train, blind 4,000-order trap4_eval test)
            n_in = max(1, int(0.8 * n_tr))
            mpnn_tr_adjs = tr_adjs_1a[:n_in] + tr_adjs_1b[:n_in]
            mpnn_tr_y = [0.0] * n_in + [1.0] * n_in
            mpnn_va_adjs = tr_adjs_1a[n_in:n_tr] + tr_adjs_1b[n_in:n_tr]
            mpnn_va_y = [0.0] * (n_tr - n_in) + [1.0] * (n_tr - n_in)

            disc_ckpt = o5_dir / f"s2_trap4a_mpnn_{fam_name}_N{n_pts}.pt"
            mpnn_d, mpnn_tr_rep = train_order3_on_pool(
                arch="mpnn",
                task="spacetime",
                train_pools_by_n={n_pts: (mpnn_tr_adjs, mpnn_tr_y)},
                val_adjs=mpnn_va_adjs,
                val_targets=mpnn_va_y,
                steps=int(mpnn_steps),
                batch_size_by_n={n_pts: 16 if n_pts <= 256 else 8},
                seed=STAGE2_SEEDS[0] + 600 + n_pts + 17 * fam_idx,
                lr=3e-4,
                ckpt_path=disc_ckpt,
                device=dev,
                eval_every=max(60, int(mpnn_steps) // 4),
            )
            mpnn_sc = _score_adj_list_with_model(mpnn_d, te_adjs, output_key="spacetime_logit", batch_size=16 if n_pts <= 256 else 8, device=dev)
            mpnn_o5 = baselines.evaluate_o5_chance_check(te_y, [1 if s > 0.0 else 0 for s in mpnn_sc], chance_level=0.5, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 2)
            mpnn_auc = bootstrap_roc_auc_ci([s for s, y in zip(mpnn_sc, te_y) if y == 0], [s for s, y in zip(mpnn_sc, te_y) if y == 1], n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 2)
            mpnn_eq = evaluate_o5_dual_equivalence(
                accuracy=mpnn_o5["accuracy"],
                acc_ci95=mpnn_o5["wilson_ci95"],
                roc_auc=mpnn_auc["auc"],
                auc_ci95=[mpnn_auc["ci95_lo"], mpnn_auc["ci95_hi"]],
                n_eval=len(te_y),
                min_n_eval=O5_TWIN_MIN_EVAL_ORDERS,
            )
            pvals_mpnn[fam_name] = mpnn_o5["exact_binomial_p"]
            del mpnn_d
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Trap 4b: Frozen Stage-2 ORDER-2 & ORDER-3 dim models across all 4,000 held-out twin orders (2,000 1a vs 2,000 1b)
            nh = len(recs_1a)
            n_eval_total = len(te_recs)
            trap4b: dict[str, Any] = {}
            for m_name, spec in frozen_order2_specs.items():
                sc_all = score_frozen_order2_model(spec, te_recs)
                s_a, s_b = sc_all[:nh], sc_all[nh:]
                auc_ci = bootstrap_roc_auc_ci(s_a, s_b, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 10)
                ci_within = bool(0.45 <= auc_ci["ci95_lo"] and auc_ci["ci95_hi"] <= 0.55)
                cov_050 = bool(auc_ci["ci95_lo"] <= 0.50 <= auc_ci["ci95_hi"])
                amended_ok = bool(ci_within and n_eval_total >= O5_TWIN_MIN_EVAL_ORDERS)
                legacy_ok = bool(cov_050 and ci_within)
                all_amended_ok = all_amended_ok and amended_ok
                all_legacy_v1_ok = all_legacy_v1_ok and legacy_ok
                trap4b[f"order2_{m_name}"] = {
                    "n_eval": n_eval_total,
                    "roc_auc": auc_ci["auc"],
                    "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
                    "ks_stat": ks_two_sample(s_a, s_b),
                    "ci_within_045_055": ci_within,
                    "amended_o5_pass": amended_ok,
                    "covers_050": cov_050,
                    "legacy_o5_v1_pass": legacy_ok,
                }
            for arch_name, mdl in frozen_order3_dim_models.items():
                sc_all = _score_adj_list_with_model(mdl, te_adjs, output_key="dim_pred", batch_size=16 if n_pts <= 256 else 8, device=dev)
                s_a, s_b = sc_all[:nh], sc_all[nh:]
                auc_ci = bootstrap_roc_auc_ci(s_a, s_b, n_boot=1000, seed=STAGE2_BOOTSTRAP_SEED + 20)
                ci_within = bool(0.45 <= auc_ci["ci95_lo"] and auc_ci["ci95_hi"] <= 0.55)
                cov_050 = bool(auc_ci["ci95_lo"] <= 0.50 <= auc_ci["ci95_hi"])
                amended_ok = bool(ci_within and n_eval_total >= O5_TWIN_MIN_EVAL_ORDERS)
                legacy_ok = bool(cov_050 and ci_within)
                all_amended_ok = all_amended_ok and amended_ok
                all_legacy_v1_ok = all_legacy_v1_ok and legacy_ok
                trap4b[f"order3_dim_{arch_name}"] = {
                    "n_eval": n_eval_total,
                    "roc_auc": auc_ci["auc"],
                    "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
                    "ks_stat": ks_two_sample(s_a, s_b),
                    "ci_within_045_055": ci_within,
                    "amended_o5_pass": amended_ok,
                    "covers_050": cov_050,
                    "legacy_o5_v1_pass": legacy_ok,
                }

            all_amended_ok = all_amended_ok and lr_eq["strict_o5_band_pass"] and bst_eq["strict_o5_band_pass"] and mpnn_eq["strict_o5_band_pass"]
            all_legacy_v1_ok = all_legacy_v1_ok and lr_eq["legacy_o5_v1_pass"] and bst_eq["legacy_o5_v1_pass"] and mpnn_eq["legacy_o5_v1_pass"]

            any_fail = (
                (not lr_eq["strict_o5_band_pass"])
                or (not bst_eq["strict_o5_band_pass"])
                or (not mpnn_eq["strict_o5_band_pass"])
                or any(not v["amended_o5_pass"] for v in trap4b.values())
            )
            if any_fail:
                leak_flags.append(
                    f"N={n_pts} {fam_name}: lr={lr_o5['accuracy']:.4f}(auc={lr_auc['auc']:.4f},ok={lr_eq['strict_o5_band_pass']}), "
                    f"bst={bst_o5['accuracy']:.4f}(auc={bst_auc['auc']:.4f},ok={bst_eq['strict_o5_band_pass']}), "
                    f"mpnn={mpnn_o5['accuracy']:.4f}(auc={mpnn_auc['auc']:.4f},ok={mpnn_eq['strict_o5_band_pass']})"
                )
            _log(
                f"    -> O5 N={n_pts} {fam_name}: links/ev d={feat_diag['links_per_event']['cohen_d']:+.3f} | "
                f"4a(n={len(te_y)}) lr={lr_o5['accuracy']:.4f}(auc={lr_auc['auc']:.4f},ok={lr_eq['strict_o5_band_pass']}), "
                f"bst={bst_o5['accuracy']:.4f}(auc={bst_auc['auc']:.4f},ok={bst_eq['strict_o5_band_pass']}), "
                f"mpnn={mpnn_o5['accuracy']:.4f}(auc={mpnn_auc['auc']:.4f},ok={mpnn_eq['strict_o5_band_pass']})"
            )

            per_fam[fam_name] = {
                "n_train_pairs": int(n_tr),
                "n_train_total": len(tr_y),
                "n_eval_pairs": int(n_te),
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
                        "ckpt_filename": mpnn_tr_rep["ckpt_filename"],
                        "ckpt_sha256": mpnn_tr_rep["ckpt_sha256"],
                        "post_guards_passed": mpnn_tr_rep["post_guards"]["passed"],
                    },
                },
                "trap4b_frozen_main_models": trap4b,
                "elapsed_s": round(time.perf_counter() - tf0, 2),
            }
            del train_pairs, eval_pairs, tr_adjs_1a, tr_adjs_1b, adjs_1a, adjs_1b, te_adjs

        per_size[size_key] = {
            "n_elements": n_pts,
            "per_family": per_fam,
            "holm_bonferroni_pvals": {
                "order2_logistic_l2": holm_bonferroni_adjust(pvals_lr),
                "order2_boosted_stumps": holm_bonferroni_adjust(pvals_bst),
                "order3_mpnn": holm_bonferroni_adjust(pvals_mpnn),
            },
        }

    o5_payload = {
        "schema": SCHEMA_R8_ORDER_STAGE2_LOCAL,
        "section": "o5_trap4_verification",
        "o5_rule_version": "amended_2027-01-01_equivalence_band_only",
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "trap4_twin_generator_sha256": trap4_sha,
        "expected_trap4_sha256": EXPECTED_TRAP4_SHA256,
        "twins_scope_families": list(STAGE2_TWIN_FAMILIES),
        "n_train_pairs_per_family": int(n_train_pairs_per_family),
        "n_pairs_per_family": int(n_pairs_per_family),
        "n_eval_orders_per_family": 2 * int(n_pairs_per_family),
        "sizes": [int(s) for s in sizes],
        "per_size": per_size,
        "flags": leak_flags,
        "all_amended_o5_passed": bool(all_amended_ok),
        "all_legacy_o5_v1_passed": bool(all_legacy_v1_ok),
        "all_holm_pvals_ge_0p05": all(
            p >= 0.05
            for srep in per_size.values()
            for d in srep["holm_bonferroni_pvals"].values()
            for p in d.values()
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "o5_verification.json"
    sha = atomic_write_json(out_path, o5_payload)
    _log(
        f"  -> Saved {out_path.name} (SHA-256: {sha}) | "
        f"amended_o5_passed={o5_payload['all_amended_o5_passed']} | "
        f"legacy_v1_passed={o5_payload['all_legacy_o5_v1_passed']} | "
        f"all_holm_p>=0.05={o5_payload['all_holm_pvals_ge_0p05']}"
    )
    return {"o5_json_filename": out_path.name, "o5_json_sha256": sha, "payload": o5_payload}


# ---------------------------------------------------------------------------
# Full Stage-2 Local Orchestrator & CLI
# ---------------------------------------------------------------------------
def run_stage2_local(
    *,
    models_dir: str | Path,
    trap4_module_path: str | Path,
    workers: int = 10,
    o2_m_cal: int = 500,
    o2_m_test: int = 500,
    o3_steps: int = 800,
    twin_pairs_per_family: int = O5_TWIN_DEFAULT_EVAL_PAIRS,
    twin_train_pairs_per_family: int = O5_TWIN_DEFAULT_TRAIN_PAIRS,
    trap4_mpnn_steps: int = 240,
    shuffled_mpnn_steps: int = 400,
    device: str | None = None,
) -> dict[str, Any]:
    import torch

    t_all = time.perf_counter()
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    dev = models._resolve_device(device)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    # 1. O1 Spacetime ORDER-2 + Shuffled-Label Controls
    s1_o1 = run_stage2_o1_spacetime(
        models_dir=m_dir, workers=workers, shuffled_mpnn_steps=shuffled_mpnn_steps, device=dev
    )

    # 2. O3 Dimension ORDER-2 + 9 ORDER-3 Checkpoints
    s2_o3 = run_stage2_o3_dimension(
        models_dir=m_dir,
        n_pts=256,
        train_per_cell=100,
        in_region_per_cell=20,
        blind_unseen_total=800,
        steps_per_model=o3_steps,
        workers=workers,
        device=dev,
    )

    # 3. O5 Trap-4 Re-Verification (uses frozen Stage-2 ORDER-2 & ORDER-3 dim models for Trap-4b!)
    s4_o5 = run_stage2_o5_verification(
        trap4_module_path=trap4_module_path,
        frozen_order2_specs={
            "spacetime_logreg": s1_o1["serialized_models"]["logistic_l2_0p01_35"],
            "spacetime_boosted": s1_o1["serialized_models"]["boosted_stumps_16_35"],
            "dim_ridge": s2_o3["order2_dim_serialized"]["ridge_l2_0p01_35"],
        },
        frozen_order3_dim_models=s2_o3["frozen_order3_dim_seed0"],
        models_dir=m_dir,
        n_pairs_per_family=twin_pairs_per_family,
        n_train_pairs_per_family=twin_train_pairs_per_family,
        sizes=STAGE2_TWIN_SIZES,
        mpnn_steps=trap4_mpnn_steps,
        workers=min(8, workers),
        device=dev,
    )
    # Free GPU models before O2 CPU pool
    s2_o3["frozen_order3_dim_seed0"].clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. O2 Curvature Full Ladder (N=256..2048, M_cal=500, M_test=500/class + null at N=1,650)
    s3_o2 = run_stage2_o2_curvature(
        models_dir=m_dir,
        sizes=STAGE2_O2_SIZES,
        m_cal=o2_m_cal,
        m_test=o2_m_test,
        h_tau=1.0,
        workers=workers,
    )

    master_payload = {
        "schema": SCHEMA_R8_ORDER_STAGE2_LOCAL,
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
        "artifacts": {
            "order2_spacetime_json": {"filename": s1_o1["frozen_json_filename"], "sha256": s1_o1["frozen_json_sha256"]},
            "order2_o2_json": {"filename": s3_o2["frozen_json_filename"], "sha256": s3_o2["frozen_json_sha256"]},
            "order2_o3_dim_json": {
                "filename": s2_o3["summary"]["order2_o3_json_filename"],
                "sha256": s2_o3["summary"]["order2_o3_json_sha256"],
            },
            "dim_summary_json": {"filename": "dim_summary.json", "sha256": s2_o3["dim_summary_sha256"]},
            "o5_verification_json": {"filename": s4_o5["o5_json_filename"], "sha256": s4_o5["o5_json_sha256"]},
        },
        "section1_o1_spacetime": s1_o1["summary"],
        "section2_o3_dimension": s2_o3["summary"],
        "section3_o2_curvature": s3_o2["summary"],
        "section4_o5_controls": {
            "trap4_verification": s4_o5["payload"],
            "shuffled_label_controls": s1_o1["shuffled_label_controls"],
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    raw_path = m_dir / "r8_order_stage2_local_raw.json"
    raw_sha = atomic_write_json(raw_path, master_payload)
    _log(f"=== STAGE 2 LOCAL COMPLETE in {master_payload['total_elapsed_s']:.1f}s | raw_sha256={raw_sha} ===")
    return {"raw_json_sha256": raw_sha, "raw_json_bytes": raw_path.stat().st_size, "payload": master_payload}


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 8 Job ORDER — Stage 2 Local O5 Verification, ORDER-2 Baselines & ORDER-3 O3 Training"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="out/r8_order_stage2",
        help="Output directory for frozen ORDER-2 JSONs, ORDER-3 dim checkpoints, and raw receipt",
    )
    parser.add_argument(
        "--trap4-module-path",
        type=str,
        default=os.environ.get(
            "PHYSPROOF_R8_TRAP4_PATH",
            str(Path("..") / "physproof-coordination" / "round8" / "exam" / "trap4_twin_generators.py"),
        ),
        help="Path strictly to trap4_twin_generators.py",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--o2-m-cal", type=int, default=500)
    parser.add_argument("--o2-m-test", type=int, default=500)
    parser.add_argument("--o3-steps", type=int, default=800)
    parser.add_argument("--twin-pairs", type=int, default=O5_TWIN_DEFAULT_EVAL_PAIRS)
    parser.add_argument("--twin-train-pairs", type=int, default=O5_TWIN_DEFAULT_TRAIN_PAIRS)
    parser.add_argument("--trap4-mpnn-steps", type=int, default=240)
    parser.add_argument("--shuffled-mpnn-steps", type=int, default=400)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    res = run_stage2_local(
        models_dir=args.models_dir,
        trap4_module_path=args.trap4_module_path,
        workers=args.workers,
        o2_m_cal=args.o2_m_cal,
        o2_m_test=args.o2_m_test,
        o3_steps=args.o3_steps,
        twin_pairs_per_family=args.twin_pairs,
        twin_train_pairs_per_family=args.twin_train_pairs,
        trap4_mpnn_steps=args.trap4_mpnn_steps,
        shuffled_mpnn_steps=args.shuffled_mpnn_steps,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "schema": SCHEMA_R8_ORDER_STAGE2_LOCAL,
                "epistemic_banner": EPISTEMIC_BANNER,
                "kernel_authority": KERNEL_AUTHORITY,
                "raw_json_sha256": res["raw_json_sha256"],
                "raw_json_bytes": res["raw_json_bytes"],
                "total_elapsed_s": res["payload"]["total_elapsed_s"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
