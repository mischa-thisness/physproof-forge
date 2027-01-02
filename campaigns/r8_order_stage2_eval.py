#!/usr/bin/env python3
"""Round 8 ORDER Stage-2 Amended Controls & Colab O1 Head-to-Head Evaluation Suite.

Implements Amendment #8 (2027-01-02T01:10Z) in docs/research/2027-01-01_r8_order_plan.md:
  1. run_joint_shuffled_label_control:
       Shuffles training and validation labels TOGETHER before splitting into disjoint
       train (2,000) and held-out eval (4,000 = 2,000 + 2,000) halves at pre-registered
       seed JOINT_SHUFFLE_SEED = 20270501; evaluates order2_logistic_l2,
       order2_boosted_stumps, and order3_mpnn (final-step checkpoint, zero eval-set
       selection) under the [0.45, 0.55] equivalence band (ONE run counts).
  2. run_planted_leak_control:
       Negative control at pre-registered seed PLANTED_LEAK_SEED = 20270502 injecting
       the shuffled label as an extra input feature across order2_logistic_l2,
       order2_boosted_stumps, and order3_mpnn; every discriminator MUST leave
       [0.45, 0.55] (amended_o5_pass == False).
  3. run_o2_flat_null_4000:
       4,000-order (2,000 + 2,000) equal-volume 4D flat-vs-flat (H*tau = 0.00) null
       control at N = 1,650 (pre-registered seed O2_NULL_4000_SEED = 20270503) across
       all 7 frozen N = 1,650 ORDER-2 models and all 9 frozen ORDER-3 curvature_o2
       checkpoints + ensembles.
  4. evaluate_o1_colab_models_head_to_head:
       Evaluates all 9 Colab U2 spacetime_o1 checkpoints + 3-seed ensembles on the
       exact bit-for-bit identical Stage-2 ORDER-2 splits (val N=256, N=512, N=1024,
       val_pooled, N=2048 preview), reporting every family's error rate, worst
       fake-family FPR (Amendment #6), class-balanced macro error, paired bootstrap
       comparison vs ORDER-2 best_simple, AND Trap-4b (4,000 orders/family/size at
       N=256, 512) for the O1 neural ensembles.

Pure Python >= 3.10 standard library at module top level (numpy/torch lazy-imported).
Epistemic status: computed, not proved (KERNEL_AUTHORITY == 0).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as _dt
import gc
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_models as models
from campaigns import r8_order_stage2_local as s2
from campaigns import r8_order_worlds_train as worlds

# ---------------------------------------------------------------------------
# Epistemic Constants & Pre-Registered Seeds (Plan Amendment #8, 2027-01-02T01:10Z)
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY = 0
EPISTEMIC_CODE = "computed_not_proved"
EPISTEMIC_BANNER = "computed, not proved"

SCHEMA_JOINT_SHUFFLE = "physproof-r8-order-o5-joint-shuffled-and-leak/v1"
SCHEMA_O2_NULL_4000 = "physproof-r8-order-o2-flat-null-4000/v1"
SCHEMA_O1_HEAD_TO_HEAD = "physproof-r8-order-o1-head-to-head/v1"

JOINT_SHUFFLE_SEED = 20270501
PLANTED_LEAK_SEED = 20270502
O2_NULL_4000_SEED = 20270503
O1_EVAL_BOOTSTRAP_SEED = 20270199

O5_AMENDED_RULE_VERSION = "amended_2027-01-02_joint_shuffle_equivalence_band_only"
O5_SCOPE_STATEMENT = (
    "With jointly shuffled labels, this control finds labels that leak through the pipeline "
    "or orders that stand in both halves. It does NOT find traces that a generator leaves in "
    "its orders. Only the twins (Trap 4) test that, and only for the three families that have "
    "twins (flat_4d_double_cone, ds_4d_double_cone, layered_3)."
)

O1_ARCHS = ("mpnn", "motif", "transformer")
O1_SEEDS = (20270101, 20270102, 20270103)


class Stage2EvalError(RuntimeError):
    """Fail-closed error for Stage-2 amended controls and head-to-head evaluations."""


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[r8-order-s2-eval] {msg}", flush=True)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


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


# ---------------------------------------------------------------------------
# Pure-Stdlib Core Joint-Shuffle & Split Primitives (Unit-Testable Without Torch)
# ---------------------------------------------------------------------------
def build_joint_shuffled_split(
    item_ids: Sequence[str],
    *,
    n_train: int,
    n_eval: int,
    seed: int,
) -> dict[str, Any]:
    """Shuffle balanced binary labels jointly across the combined pool BEFORE splitting.

    Guarantees:
      - Exact n_train + n_eval == len(item_ids), with n_train and n_eval even.
      - Labels are assigned uniformly at random across ALL items before splitting
        (independent of true generator labels or features).
      - Train receives exact n_train // 2 zeros and n_train // 2 ones;
        Eval receives exact n_eval // 2 zeros and n_eval // 2 ones.
      - Strictly zero ID overlap between train and eval (assert_disjoint_splits).
    """
    n_total = len(item_ids)
    if n_train <= 0 or n_eval <= 0 or (n_train % 2 != 0) or (n_eval % 2 != 0):
        raise Stage2EvalError(f"n_train ({n_train}) and n_eval ({n_eval}) must be positive even integers")
    if n_total != n_train + n_eval:
        raise Stage2EvalError(f"Pool size mismatch: len(item_ids)={n_total} != n_train+n_eval={n_train + n_eval}")
    if len(set(item_ids)) != n_total:
        raise Stage2EvalError("Duplicate item_ids detected in joint-shuffle pool")

    rng = random.Random(int(seed))
    # 1. Jointly permute the entire balanced label vector across all n_total orders BEFORE split
    half_total = n_total // 2
    joint_labels = [0] * half_total + [1] * half_total
    rng.shuffle(joint_labels)

    # 2. Split strictly by randomly partitioning the 0-labeled and 1-labeled indices into
    #    train (n_train/2 each) and eval (n_eval/2 each). Because joint_labels is independent
    #    of inputs X, this preserves exact independence of y_eval from (X_train, y_train, X_eval)
    #    while guaranteeing exact 50/50 balance in both halves.
    idx0 = [i for i, y in enumerate(joint_labels) if y == 0]
    idx1 = [i for i, y in enumerate(joint_labels) if y == 1]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    tr_half = n_train // 2
    train_idx = idx0[:tr_half] + idx1[:tr_half]
    eval_idx = idx0[tr_half:] + idx1[tr_half:]
    rng.shuffle(train_idx)
    rng.shuffle(eval_idx)

    train_ids = [item_ids[i] for i in train_idx]
    eval_ids = [item_ids[i] for i in eval_idx]
    disjoint_rep = baselines.assert_disjoint_splits(train_ids, eval_ids, context="o5_joint_shuffled_split")

    y_train = [joint_labels[i] for i in train_idx]
    y_eval = [joint_labels[i] for i in eval_idx]
    if y_train.count(0) != tr_half or y_train.count(1) != tr_half:
        raise Stage2EvalError("Train split label balance violated")
    if y_eval.count(0) != (n_eval // 2) or y_eval.count(1) != (n_eval // 2):
        raise Stage2EvalError("Eval split label balance violated")

    return {
        "seed": int(seed),
        "n_total": n_total,
        "n_train": n_train,
        "n_eval": n_eval,
        "train_idx": train_idx,
        "eval_idx": eval_idx,
        "y_train": y_train,
        "y_eval": y_eval,
        "disjoint_splits": disjoint_rep,
    }


def append_planted_leak_feature(
    x_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> list[list[float]]:
    """Inject the shuffled binary label directly as an extra scalar feature column."""
    if len(x_rows) != len(labels):
        raise Stage2EvalError(f"Feature/label length mismatch: {len(x_rows)} vs {len(labels)}")
    return [list(row) + [float(int(y))] for row, y in zip(x_rows, labels)]


def inject_poset_planted_leak(adj: Any, label: int, *, verify_poset: bool = False) -> Any:
    """Inject a 1-bit permutation-invariant, strict-poset-valid label leak into an adjacency matrix.

    When label == 1, selects a maximal element m (out-degree 0, always present in any finite
    strict partial order) and connects every other element i != m to m (m remains a sink).
    Preserves irreflexivity, antisymmetry, and transitivity identically while allowing the
    100% unmodified ORDER-3 CausalDualMPNN to detect the planted leak.
    """
    import numpy as np

    out = np.asarray(adj, dtype=np.uint8).copy()
    if int(label) == 1:
        out_deg = out.sum(axis=1)
        sinks = np.flatnonzero(out_deg == 0)
        if len(sinks) == 0:
            raise Stage2EvalError("Input matrix is not a finite DAG (no maximal element found)")
        m = int(sinks[0])
        out[:, m] = 1
        out[m, :] = 0
        out[m, m] = 0
    if verify_poset:
        worlds.assert_valid_strict_poset(out)
    return out


def evaluate_joint_shuffled_order2_pair(
    x_pool: Sequence[Sequence[float]],
    item_ids: Sequence[str],
    *,
    n_train: int,
    n_eval: int,
    seed: int,
    plant_leak: bool = False,
    min_n_eval: int = 4000,
    boot_seed: int = s2.STAGE2_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run ORDER-2 (LogisticRegressionL2 + BoostedStumpsEnsemble) on a jointly-shuffled split."""
    split = build_joint_shuffled_split(item_ids, n_train=n_train, n_eval=n_eval, seed=seed)
    x_tr = [list(x_pool[i]) for i in split["train_idx"]]
    x_ev = [list(x_pool[i]) for i in split["eval_idx"]]
    y_tr = split["y_train"]
    y_ev = split["y_eval"]

    if plant_leak:
        x_tr = append_planted_leak_feature(x_tr, y_tr)
        x_ev = append_planted_leak_feature(x_ev, y_ev)

    lr = baselines.LogisticRegressionL2(l2=1e-2, max_iter=120).fit(x_tr, y_tr)
    bst = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=16, max_depth=2).fit(x_tr, y_tr)

    results: dict[str, Any] = {}
    for mname, mdl in (("order2_logistic_l2", lr), ("order2_boosted_stumps", bst)):
        probs = [float(p[1]) for p in mdl.predict_proba(x_ev)]
        preds = [1 if p > 0.5 else 0 for p in probs]
        o5c = baselines.evaluate_o5_chance_check(
            y_ev, preds, chance_level=0.5, n_boot=1000, seed=int(boot_seed)
        )
        auc_ci = s2.bootstrap_roc_auc_ci(
            [s for s, y in zip(probs, y_ev) if y == 0],
            [s for s, y in zip(probs, y_ev) if y == 1],
            n_boot=1000,
            seed=int(boot_seed),
        )
        eq = s2.evaluate_o5_dual_equivalence(
            accuracy=o5c["accuracy"],
            acc_ci95=o5c["wilson_ci95"],
            roc_auc=auc_ci["auc"],
            auc_ci95=[auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
            n_eval=len(y_ev),
            min_n_eval=int(min_n_eval),
        )
        results[mname] = {
            **o5c,
            "roc_auc": auc_ci["auc"],
            "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
            "equivalence": eq,
        }

    return {
        "seed": int(seed),
        "planted_leak": bool(plant_leak),
        "n_train": n_train,
        "n_eval": n_eval,
        "disjoint_splits": split["disjoint_splits"],
        "models": results,
    }


def summarize_worst_fake_and_real(per_family: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Extract worst fake-family FPR and worst real-family FNR cleanly (Amendment #6)."""
    fakes = {k: v for k, v in per_family.items() if int(v["label"]) == 0}
    reals = {k: v for k, v in per_family.items() if int(v["label"]) == 1}
    out: dict[str, Any] = {}
    if fakes:
        wf_name, wf_val = max(fakes.items(), key=lambda kv: (float(kv[1]["error_rate"]), kv[0]))
        n_err = int(wf_val["n"]) - int(wf_val["n_correct"])
        fpr_lo, fpr_hi = baselines.wilson_ci95(n_err, int(wf_val["n"]))
        out["worst_fake_family"] = wf_name
        out["worst_fake_fpr"] = float(wf_val["error_rate"])
        out["worst_fake_errors"] = n_err
        out["worst_fake_n"] = int(wf_val["n"])
        out["worst_fake_fpr_wilson_ci95"] = [float(fpr_lo), float(fpr_hi)]
    if reals:
        wr_name, wr_val = max(reals.items(), key=lambda kv: (float(kv[1]["error_rate"]), kv[0]))
        n_err_r = int(wr_val["n"]) - int(wr_val["n_correct"])
        fnr_lo, fnr_hi = baselines.wilson_ci95(n_err_r, int(wr_val["n"]))
        out["worst_real_family"] = wr_name
        out["worst_real_fnr"] = float(wr_val["error_rate"])
        out["worst_real_errors"] = n_err_r
        out["worst_real_n"] = int(wr_val["n"])
        out["worst_real_fnr_wilson_ci95"] = [float(fnr_lo), float(fnr_hi)]
    return out


# ---------------------------------------------------------------------------
# Multiprocessing Workers (Picklable Top-Level)
# ---------------------------------------------------------------------------
def _worker_extract_features_only(adj: Any) -> dict[str, Any]:
    return baselines.extract_poset_features(adj, validate=True, include_spectra=True, backend="numpy")


def _worker_gen_o2_null_item(args: tuple[int, int, str, int]) -> tuple[int, dict[str, Any], Any]:
    """Generate one N=1,650 flat Minkowski diamond for the 4,000-order O2 null control."""
    import numpy as np

    n_pts, cls_y, split_tag, idx = args
    s_seed = worlds.derive_world_seed(
        f"s2_o2_null4000_c{cls_y}", n_pts, split_tag, idx, dim=4, region="double_cone", extra="h0.0"
    )
    sample = worlds.generate_spacetime_order(
        "flat",
        n_pts,
        4,
        "double_cone",
        s_seed,
        curvature=0.0,
        matched_flat_to_ds_h_tau=None,
        backend="numpy",
        verify_poset=True,
    )
    p_seed = worlds.derive_world_seed(f"s2_perm_o2_null4000_c{cls_y}", n_pts, split_tag, idx, extra="h0.0")
    inp = worlds.to_model_input(sample, p_seed, output_backend="numpy", verify_poset=False)
    adj_u8 = np.asarray(inp.adj, dtype=np.uint8)
    rec = baselines.extract_poset_features(adj_u8, validate=True, include_spectra=True, backend="numpy")
    return cls_y, rec, adj_u8


def _worker_gen_trap4_adjs_only(args: tuple[str, int, int, str, str, str]) -> tuple[Any, Any]:
    """Generate one Trap-4 (1a, 1b) adjacency pair for O1 Trap-4b evaluation."""
    import numpy as np

    fam_name, n_pts, idx, trap4_path, expected_sha, split_tag = args
    t4 = s2.load_trap4_twin_module(trap4_path, expected_sha256=expected_sha)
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
        raise Stage2EvalError(f"Unknown Trap-4 family: {fam_name!r}")

    inp_a = worlds.to_model_input(s_a, perm_1a, output_backend="numpy", verify_poset=False)
    adj_b = np.asarray(t_b.to_numpy(), dtype=np.uint8)
    worlds.assert_valid_strict_poset(adj_b)
    return np.asarray(inp_a.adj, dtype=np.uint8), adj_b


# ---------------------------------------------------------------------------
# ORDER-3 MPNN Trainer for Joint-Shuffle & Planted-Leak (Final-Step, Zero Eval Peek)
# ---------------------------------------------------------------------------
def _train_and_eval_mpnn_joint_shuffle(
    train_adjs_by_n: Mapping[int, tuple[list[Any], list[int]]],
    eval_adjs_by_n: Mapping[int, tuple[list[Any], list[int]]],
    *,
    seed: int,
    steps: int,
    device: Any,
    plant_leak: bool = False,
    min_n_eval: int = 4000,
) -> dict[str, Any]:
    """Train 100% unmodified CausalDualMPNN from scratch for fixed `steps` (ZERO eval-set
    model selection) and evaluate the final-step weights on the full 4,000 held-out eval split.

    When plant_leak=True, injects the shuffled label directly into the input adjacency matrices
    via inject_poset_planted_leak (strict-poset-valid global top element when y == 1), proving
    the exact same unmodified ORDER-3 training and evaluation pipeline decisively fails
    [0.45, 0.55] when a label leaks through the input.
    """
    import numpy as np
    import torch

    t0 = time.perf_counter()
    models._set_all_seeds(int(seed))
    rng = random.Random(int(seed))

    base_model = models.build_order_model("mpnn").to(device=device)

    sizes = sorted(train_adjs_by_n.keys())
    pools: dict[int, tuple[list[Any], list[int], list[int], list[int]]] = {}
    for n_pts in sizes:
        raw_adjs, ys_n = train_adjs_by_n[n_pts]
        adjs_n = (
            [inject_poset_planted_leak(a, y, verify_poset=(i == 0)) for i, (a, y) in enumerate(zip(raw_adjs, ys_n))]
            if plant_leak
            else list(raw_adjs)
        )
        idx0 = [i for i, y in enumerate(ys_n) if y == 0]
        idx1 = [i for i, y in enumerate(ys_n) if y == 1]
        pools[n_pts] = (adjs_n, list(ys_n), idx0, idx1)

    probe_n = sizes[0]
    probe_batch = torch.stack(
        [torch.as_tensor(a, dtype=torch.uint8, device=device) for a in pools[probe_n][0][:4]], dim=0
    )
    pre_guards = models.run_all_model_guards(
        base_model, probe_batch, max_params=models.MAX_PARAM_BUDGET, seed=int(seed), n_perms=10
    )

    params = list(base_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    warmup = min(max(10, steps // 15), max(1, steps // 4))

    def _lr_fn(cur_s: int) -> float:
        if cur_s < warmup:
            return float(cur_s + 1) / float(max(1, warmup))
        prog = max(0.0, min(1.0, float(cur_s - warmup) / float(max(1, steps - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    last_loss = 0.0
    for step in range(1, int(steps) + 1):
        n_pts = sizes[(step - 1) % len(sizes)]
        adjs_n, ys_n, idx0, idx1 = pools[n_pts]
        bsz = 16
        half = bsz // 2
        chosen = [idx0[rng.randrange(len(idx0))] for _ in range(half)] + [
            idx1[rng.randrange(len(idx1))] for _ in range(half)
        ]
        rng.shuffle(chosen)

        batch_np = np.stack([adjs_n[i] for i in chosen], axis=0)
        batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.uint8)
        batch_t = s2._permute_tensor_batch(batch_t, rng)
        y_t = torch.tensor([float(ys_n[i]) for i in chosen], dtype=torch.float32, device=device)

        base_model.train(True)
        optimizer.zero_grad(set_to_none=True)
        logits = base_model(batch_t)["spacetime_logit"]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_t)
        if not bool(torch.isfinite(loss).item()):
            raise Stage2EvalError(f"Non-finite loss at step={step} (plant_leak={plant_leak})")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.item())

    # Evaluate FINAL-STEP weights strictly once on the 4,000 held-out eval split (zero peeking!)
    base_model.eval()
    post_guards = models.run_all_model_guards(
        base_model, probe_batch, max_params=models.MAX_PARAM_BUDGET, seed=int(seed) + 1, n_perms=10
    )

    all_scores: list[float] = []
    all_ys: list[int] = []
    per_size_eval: dict[str, Any] = {}
    with torch.no_grad():
        for n_pts in sorted(eval_adjs_by_n.keys()):
            ev_adjs, ev_ys = eval_adjs_by_n[n_pts]
            bsz = 32 if n_pts <= 256 else 16
            sc_n: list[float] = []
            for start in range(0, len(ev_adjs), bsz):
                chunk_raw = ev_adjs[start : start + bsz]
                chunk_y = ev_ys[start : start + bsz]
                chunk_list = (
                    [inject_poset_planted_leak(a, y, verify_poset=False) for a, y in zip(chunk_raw, chunk_y)]
                    if plant_leak
                    else chunk_raw
                )
                chunk_np = np.stack(chunk_list, axis=0)
                chunk_t = torch.from_numpy(chunk_np).to(device=device, dtype=torch.uint8)
                logits = base_model(chunk_t)["spacetime_logit"]
                sc_n.extend(float(v) for v in logits.detach().float().cpu().tolist())
            o5_n = baselines.evaluate_o5_chance_check(
                ev_ys, [1 if v > 0.0 else 0 for v in sc_n], chance_level=0.5, n_boot=1000, seed=int(seed) + n_pts
            )
            auc_n = s2.bootstrap_roc_auc_ci(
                [s for s, y in zip(sc_n, ev_ys) if y == 0],
                [s for s, y in zip(sc_n, ev_ys) if y == 1],
                n_boot=1000,
                seed=int(seed) + n_pts,
            )
            per_size_eval[f"N{n_pts}"] = {
                **o5_n,
                "roc_auc": auc_n["auc"],
                "roc_auc_ci95": [auc_n["ci95_lo"], auc_n["ci95_hi"]],
            }
            all_scores.extend(sc_n)
            all_ys.extend(ev_ys)

    o5_all = baselines.evaluate_o5_chance_check(
        all_ys, [1 if v > 0.0 else 0 for v in all_scores], chance_level=0.5, n_boot=1000, seed=int(seed)
    )
    auc_all = s2.bootstrap_roc_auc_ci(
        [s for s, y in zip(all_scores, all_ys) if y == 0],
        [s for s, y in zip(all_scores, all_ys) if y == 1],
        n_boot=1000,
        seed=int(seed),
    )
    eq_all = s2.evaluate_o5_dual_equivalence(
        accuracy=o5_all["accuracy"],
        acc_ci95=o5_all["wilson_ci95"],
        roc_auc=auc_all["auc"],
        auc_ci95=[auc_all["ci95_lo"], auc_all["ci95_hi"]],
        n_eval=len(all_ys),
        min_n_eval=int(min_n_eval),
    )
    del base_model, probe_batch, pools
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        **o5_all,
        "roc_auc": auc_all["auc"],
        "roc_auc_ci95": [auc_all["ci95_lo"], auc_all["ci95_hi"]],
        "equivalence": eq_all,
        "per_size": per_size_eval,
        "steps": int(steps),
        "final_train_loss": last_loss,
        "selection_policy": "final_step_zero_eval_selection",
        "planted_leak": bool(plant_leak),
        "pre_guards_passed": bool(pre_guards["passed"]),
        "post_guards_passed": bool(post_guards["passed"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 1 & 2: Jointly-Shuffled-Label Control + Planted-Leak Negative Control
# ---------------------------------------------------------------------------
def _generate_joint_pool(
    *,
    pool_seed: int,
    n_train_per_size: int = 1000,
    n_eval_per_size: int = 2000,
    sizes: Sequence[int] = (256, 512),
    workers: int = 6,
) -> dict[str, Any]:
    """Generate stratified paired orders across `sizes`, extract 35 features, and return pool."""
    import numpy as np

    per_size_total = int(n_train_per_size) + int(n_eval_per_size)
    adjs_all: list[Any] = []
    sizes_all: list[int] = []
    recs_all: list[dict[str, Any]] = []
    ids_all: list[str] = []
    trap_audits: dict[str, Any] = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for n_pts in [int(s) for s in sizes]:
            half = per_size_total // 2
            batch_seed = int(pool_seed) + n_pts
            _log(f"  Generating joint-shuffle pool N={n_pts} ({per_size_total} stratified paired orders, seed={batch_seed})...")
            batch = worlds.generate_stratified_matched_batch(
                n_pts,
                half,
                "o5_joint_pool",
                batch_seed,
                matched=True,
                backend="numpy",
                verify_poset=True,
                enforce_trap1=True,
            )
            inputs = [inp for inp, _ in batch["model_inputs"]]
            fams = [str(info["family"]) for _, info in batch["model_inputs"]]
            for inp in inputs:
                worlds.assert_model_input_stripped(inp)
            leak_rep = worlds.validate_no_order_leak(inputs, families=fams, fail_closed=True)
            t1_rep = batch["trap1_report"]
            if t1_rep is None or not t1_rep["passed"]:
                raise Stage2EvalError(f"Trap-1 paired check failed on joint-shuffle pool N={n_pts}")
            adjs_n = [np.asarray(inp.adj, dtype=np.uint8) for inp in inputs]
            recs_n = list(ex.map(_worker_extract_features_only, adjs_n, chunksize=max(1, len(adjs_n) // (workers * 2))))
            for i in range(len(adjs_n)):
                ids_all.append(f"jp|s{pool_seed}|N{n_pts}|i{i}")
            adjs_all.extend(adjs_n)
            sizes_all.extend([n_pts] * len(adjs_n))
            recs_all.extend(recs_n)
            trap_audits[f"N{n_pts}"] = {
                "trap1_passed": bool(t1_rep["passed"]),
                "abs_delta_f2": float(t1_rep["abs_delta_f2"]),
                "f2_nonlin_auc": float(t1_rep["f2_distribution_audit"]["nonlinear_max_auc"]),
                "trap2_passed": bool(leak_rep["passed"]),
                "f2_rejection_stats": batch.get("f2_rejection_stats"),
            }
            del batch, inputs, adjs_n, recs_n

    x_all = baselines.select_feature_matrix(recs_all, baselines.FULL_FEATURE_NAMES)
    del recs_all
    return {
        "adjs": adjs_all,
        "sizes": sizes_all,
        "x_full": x_all,
        "ids": ids_all,
        "trap_audits": trap_audits,
    }


def _split_adjs_by_size(
    adjs_all: Sequence[Any],
    sizes_all: Sequence[int],
    indices: Sequence[int],
    labels: Sequence[int],
) -> dict[int, tuple[list[Any], list[int]]]:
    by_n: dict[int, tuple[list[Any], list[int]]] = {}
    for idx, y in zip(indices, labels):
        n_pts = int(sizes_all[idx])
        if n_pts not in by_n:
            by_n[n_pts] = ([], [])
        by_n[n_pts][0].append(adjs_all[idx])
        by_n[n_pts][1].append(int(y))
    return by_n


def run_joint_shuffled_label_control(
    *,
    models_dir: Path,
    seed: int = JOINT_SHUFFLE_SEED,
    leak_seed: int = PLANTED_LEAK_SEED,
    n_train: int = 2000,
    n_eval: int = 4000,
    mpnn_steps: int = 400,
    workers: int = 6,
    device: Any = None,
) -> dict[str, Any]:
    """Run BOTH the pre-registered ONE-shot jointly-shuffled-label control (seed=20270501)
    AND the planted-leak negative control (seed=20270502), saving atomically to
    o5_joint_shuffled_and_leak_controls.json.
    """
    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    _log(
        f"=== PART 1: JOINTLY-SHUFFLED-LABEL CONTROL (seed={seed}, train={n_train}, eval={n_eval}) "
        f"& PLANTED-LEAK NEGATIVE CONTROL (seed={leak_seed}) ==="
    )

    pool = _generate_joint_pool(
        pool_seed=int(seed),
        n_train_per_size=int(n_train) // 2,
        n_eval_per_size=int(n_eval) // 2,
        sizes=(256, 512),
        workers=workers,
    )

    # 1A. Clean Jointly-Shuffled-Label Control (ONE run, pre-registered seed=20270501)
    split_clean = build_joint_shuffled_split(pool["ids"], n_train=n_train, n_eval=n_eval, seed=seed)
    o2_clean = evaluate_joint_shuffled_order2_pair(
        pool["x_full"],
        pool["ids"],
        n_train=n_train,
        n_eval=n_eval,
        seed=seed,
        plant_leak=False,
        min_n_eval=n_eval,
        boot_seed=int(seed),
    )
    tr_adjs_clean = _split_adjs_by_size(pool["adjs"], pool["sizes"], split_clean["train_idx"], split_clean["y_train"])
    ev_adjs_clean = _split_adjs_by_size(pool["adjs"], pool["sizes"], split_clean["eval_idx"], split_clean["y_eval"])
    mpnn_clean = _train_and_eval_mpnn_joint_shuffle(
        tr_adjs_clean,
        ev_adjs_clean,
        seed=seed,
        steps=mpnn_steps,
        device=dev,
        plant_leak=False,
        min_n_eval=n_eval,
    )
    clean_models = {
        **o2_clean["models"],
        "order3_mpnn": mpnn_clean,
    }
    clean_all_amended_pass = all(bool(m["equivalence"]["amended_o5_pass"]) for m in clean_models.values())
    clean_all_legacy_v1_pass = all(bool(m["equivalence"]["legacy_o5_v1_pass"]) for m in clean_models.values())

    for mname, m in clean_models.items():
        w = m["wilson_ci95"]
        ac = m["roc_auc_ci95"]
        eq = m["equivalence"]
        _log(
            f"  [CLEAN joint-shuffle seed={seed}] {mname:22s}: "
            f"acc={m['accuracy']:.4f} [{w[0]:.4f},{w[1]:.4f}] | "
            f"auc={m['roc_auc']:.4f} [{ac[0]:.4f},{ac[1]:.4f}] | "
            f"amended_pass={eq['amended_o5_pass']} legacy_v1={eq['legacy_o5_v1_pass']}"
        )

    # 1B. Planted-Leak Negative Control (pre-registered seed=20270502; MUST FAIL [0.45, 0.55]!)
    split_leak = build_joint_shuffled_split(pool["ids"], n_train=n_train, n_eval=n_eval, seed=leak_seed)
    o2_leak = evaluate_joint_shuffled_order2_pair(
        pool["x_full"],
        pool["ids"],
        n_train=n_train,
        n_eval=n_eval,
        seed=leak_seed,
        plant_leak=True,
        min_n_eval=n_eval,
        boot_seed=int(leak_seed),
    )
    tr_adjs_leak = _split_adjs_by_size(pool["adjs"], pool["sizes"], split_leak["train_idx"], split_leak["y_train"])
    ev_adjs_leak = _split_adjs_by_size(pool["adjs"], pool["sizes"], split_leak["eval_idx"], split_leak["y_eval"])
    mpnn_leak = _train_and_eval_mpnn_joint_shuffle(
        tr_adjs_leak,
        ev_adjs_leak,
        seed=leak_seed,
        steps=mpnn_steps,
        device=dev,
        plant_leak=True,
        min_n_eval=n_eval,
    )
    leak_models = {
        **o2_leak["models"],
        "order3_mpnn": mpnn_leak,
    }
    all_planted_leaks_caught = all(not bool(m["equivalence"]["amended_o5_pass"]) for m in leak_models.values())

    for mname, m in leak_models.items():
        w = m["wilson_ci95"]
        ac = m["roc_auc_ci95"]
        eq = m["equivalence"]
        _log(
            f"  [PLANTED-LEAK neg-ctrl seed={leak_seed}] {mname:22s}: "
            f"acc={m['accuracy']:.4f} [{w[0]:.4f},{w[1]:.4f}] | "
            f"auc={m['roc_auc']:.4f} [{ac[0]:.4f},{ac[1]:.4f}] | "
            f"amended_pass={eq['amended_o5_pass']} (MUST be False)"
        )

    del pool, tr_adjs_clean, ev_adjs_clean, tr_adjs_leak, ev_adjs_leak
    gc.collect()

    payload = {
        "schema": SCHEMA_JOINT_SHUFFLE,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": s2._detect_git_commit(),
        "o5_rule_version": O5_AMENDED_RULE_VERSION,
        "o5_scope_statement": O5_SCOPE_STATEMENT,
        "one_run_policy": "Pre-registered Amendment #8: ONE run counts with fixed seeds committed prior to execution.",
        "joint_shuffled_control": {
            "seed": int(seed),
            "n_train": int(n_train),
            "n_eval": int(n_eval),
            "disjoint_splits": split_clean["disjoint_splits"],
            "all_amended_o5_passed": clean_all_amended_pass,
            "all_legacy_o5_v1_passed": clean_all_legacy_v1_pass,
            "models": clean_models,
        },
        "planted_leak_negative_control": {
            "seed": int(leak_seed),
            "n_train": int(n_train),
            "n_eval": int(n_eval),
            "disjoint_splits": split_leak["disjoint_splits"],
            "all_planted_leaks_caught": all_planted_leaks_caught,
            "models": leak_models,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "o5_joint_shuffled_and_leak_controls.json"
    sha = s2.atomic_write_json(out_path, payload)
    _log(
        f"  -> Saved {out_path.name} (SHA-256: {sha}) | clean_pass={clean_all_amended_pass} | "
        f"planted_leak_caught={all_planted_leaks_caught}"
    )
    return {"filename": out_path.name, "sha256": sha, "payload": payload}


# ---------------------------------------------------------------------------
# Part 3: 4,000-Order O2 Flat-vs-Flat Null Control at N=1,650 (seed=20270503)
# ---------------------------------------------------------------------------
def run_o2_flat_null_4000(
    *,
    models_dir: Path,
    seed: int = O2_NULL_4000_SEED,
    n_pts: int = 1650,
    n_per_class: int = 2000,
    workers: int = 6,
    device: Any = None,
) -> dict[str, Any]:
    """Run 4,000-order (2,000 + 2,000) equal-volume 4D flat-vs-flat null control at N=1,650
    across all 7 frozen N=1,650 ORDER-2 models and all 9 frozen ORDER-3 curvature_o2 models.
    """
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    _log(f"=== PART 2: 4,000-ORDER O2 FLAT-VS-FLAT NULL CONTROL (N={n_pts}, {n_per_class}+{n_per_class}, seed={seed}) ===")

    o2_json_path = models_dir / "order2_o2.json"
    o2_ref = json.loads(o2_json_path.read_text(encoding="utf-8"))
    order2_specs = o2_ref["models_by_size"][f"N{n_pts}"]

    # Load frozen N=1650 calibrated thresholds from head-to-head JSON if present
    h2h_path = models_dir / "order3_o2_head_to_head_m500.json"
    cal_thr_map: dict[str, float] = {}
    if h2h_path.is_file():
        h2h = json.loads(h2h_path.read_text(encoding="utf-8"))
        for k, v in h2h["per_size"][f"N{n_pts}"]["models_and_ensembles"].items():
            cal_thr_map[k] = float(v["cal_threshold"])

    curv_dir = models_dir / "curvature_o2"
    loaded_o3: dict[str, tuple[Any, str]] = {}
    for arch in O1_ARCHS:
        for s_val in O1_SEEDS:
            ckpt = curv_dir / f"curv_{arch}_s{s_val}" / "ckpt_best.pt"
            if ckpt.is_file():
                mdl, _ = models.load_order_checkpoint(ckpt, device=str(dev))
                mdl.eval()
                loaded_o3[f"{arch}_s{s_val}"] = (mdl, arch)

    split_tag = f"null4000_s{int(seed)}"
    tasks = [(int(n_pts), c, split_tag, i) for c in (0, 1) for i in range(int(n_per_class))]

    ys: list[int] = []
    o2_scores: dict[str, list[float]] = {k: [] for k in order2_specs}
    o3_logits: dict[str, list[float]] = {k: [] for k in loaded_o3}

    chunk_size = 32
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for start in range(0, len(tasks), chunk_size):
            sub_tasks = tasks[start : start + chunk_size]
            res = list(ex.map(_worker_gen_o2_null_item, sub_tasks, chunksize=max(1, len(sub_tasks) // max(1, workers))))
            sub_y = [r[0] for r in res]
            sub_recs = [r[1] for r in res]
            sub_adjs = [r[2] for r in res]
            ys.extend(sub_y)

            for m_key, spec in order2_specs.items():
                o2_scores[m_key].extend(float(v) for v in s2.score_frozen_order2_model(spec, sub_recs))

            if loaded_o3:
                with torch.no_grad():
                    for m_key, (mdl, arch) in loaded_o3.items():
                        bsz = _gpu_batch_size(n_pts, arch)
                        for b0 in range(0, len(sub_adjs), bsz):
                            batch_np = np.stack(sub_adjs[b0 : b0 + bsz], axis=0)
                            batch_t = torch.from_numpy(batch_np).to(device=dev, dtype=torch.uint8)
                            out = mdl(batch_t)["curv_logit"].detach().float().cpu().tolist()
                            o3_logits[m_key].extend(float(v) for v in out)
                            del batch_t
            del res, sub_recs, sub_adjs
            if (start // chunk_size) % 25 == 0:
                if str(dev).startswith("cuda"):
                    torch.cuda.empty_cache()
                _log(f"  O2 null progress: {min(len(tasks), start + chunk_size)}/{len(tasks)} orders scored...")

    # Free GPU models immediately
    loaded_o3.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    def _eval_null_series(scores: list[float], thr: float) -> dict[str, Any]:
        preds = [1 if s > thr else 0 for s in scores]
        o5c = baselines.evaluate_o5_chance_check(ys, preds, chance_level=0.5, n_boot=1000, seed=int(seed))
        auc_ci = s2.bootstrap_roc_auc_ci(
            [s for s, y in zip(scores, ys) if y == 0],
            [s for s, y in zip(scores, ys) if y == 1],
            n_boot=1000,
            seed=int(seed),
        )
        eq = s2.evaluate_o5_dual_equivalence(
            accuracy=o5c["accuracy"],
            acc_ci95=o5c["wilson_ci95"],
            roc_auc=auc_ci["auc"],
            auc_ci95=[auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
            n_eval=len(ys),
            min_n_eval=2 * int(n_per_class),
        )
        return {
            **o5c,
            "threshold": float(thr),
            "roc_auc": auc_ci["auc"],
            "roc_auc_ci95": [auc_ci["ci95_lo"], auc_ci["ci95_hi"]],
            "equivalence": eq,
        }

    order2_eval: dict[str, Any] = {}
    for m_key, spec in order2_specs.items():
        thr = float(spec["threshold"]) if spec["kind"] == "scalar_threshold" else 0.5
        order2_eval[m_key] = _eval_null_series(o2_scores[m_key], thr)
        m = order2_eval[m_key]
        _log(
            f"  [O2 null4000 ORDER-2] {m_key:24s}: acc={m['accuracy']:.4f} { [round(x,4) for x in m['wilson_ci95']] } "
            f"auc={m['roc_auc']:.4f} { [round(x,4) for x in m['roc_auc_ci95']] } "
            f"amended={m['equivalence']['amended_o5_pass']} v1={m['equivalence']['legacy_o5_v1_pass']}"
        )

    order3_eval: dict[str, Any] = {}
    if o3_logits:
        # Build ensembles + individual seeds
        series_map: dict[str, tuple[list[float], float]] = {k: (v, 0.0) for k, v in o3_logits.items()}
        for arch in O1_ARCHS:
            keys_a = [f"{arch}_s{s_val}" for s_val in O1_SEEDS]
            if all(k in o3_logits for k in keys_a):
                series_map[f"{arch}_ens_logit"] = (
                    [sum(o3_logits[k][i] for k in keys_a) / 3.0 for i in range(len(ys))],
                    0.0,
                )
        all_k = list(o3_logits.keys())
        if len(all_k) == 9:
            series_map["grand9_ens_logit"] = (
                [sum(o3_logits[k][i] for k in all_k) / 9.0 for i in range(len(ys))],
                0.0,
            )
        for skey, (sc, def_thr) in series_map.items():
            rep_def = _eval_null_series(sc, def_thr)
            entry: dict[str, Any] = {"default_thr": rep_def}
            if skey in cal_thr_map:
                entry["cal_thr_n1650"] = _eval_null_series(sc, cal_thr_map[skey])
            order3_eval[skey] = entry
            if skey.endswith("_ens_logit"):
                r_use = entry.get("cal_thr_n1650", rep_def)
                _log(
                    f"  [O2 null4000 ORDER-3] {skey:24s}: acc={r_use['accuracy']:.4f} "
                    f"{[round(x,4) for x in r_use['wilson_ci95']]} auc={r_use['roc_auc']:.4f} "
                    f"{[round(x,4) for x in r_use['roc_auc_ci95']]} "
                    f"amended={r_use['equivalence']['amended_o5_pass']} v1={r_use['equivalence']['legacy_o5_v1_pass']}"
                )

    all_o2_pass = all(bool(v["equivalence"]["amended_o5_pass"]) for v in order2_eval.values())
    all_o3_def_pass = all(bool(v["default_thr"]["equivalence"]["amended_o5_pass"]) for v in order3_eval.values())
    all_o3_cal_pass = all(
        bool(v["cal_thr_n1650"]["equivalence"]["amended_o5_pass"])
        for v in order3_eval.values()
        if "cal_thr_n1650" in v
    )

    payload = {
        "schema": SCHEMA_O2_NULL_4000,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": s2._detect_git_commit(),
        "seed": int(seed),
        "n_elements": int(n_pts),
        "n_per_class": int(n_per_class),
        "n_eval": len(ys),
        "order2_o2_reference_sha256": s2.compute_file_sha256(o2_json_path),
        "all_order2_amended_passed": all_o2_pass,
        "all_order3_default_amended_passed": all_o3_def_pass,
        "all_order3_cal_amended_passed": all_o3_cal_pass,
        "order2_models": order2_eval,
        "order3_models": order3_eval,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "o2_flat_null_4000.json"
    sha = s2.atomic_write_json(out_path, payload)
    _log(
        f"  -> Saved {out_path.name} (SHA-256: {sha}) | o2_pass={all_o2_pass} | "
        f"o3_def_pass={all_o3_def_pass} | o3_cal_pass={all_o3_cal_pass}"
    )
    return {"filename": out_path.name, "sha256": sha, "payload": payload}


# ---------------------------------------------------------------------------
# Part 4: Colab U2 O1 Spacetime Head-to-Head + Trap-4b (4,000 orders/fam/size)
# ---------------------------------------------------------------------------
def _paired_o1_macro_bootstrap(
    ys: Sequence[int],
    fams: Sequence[str],
    pred_net: Sequence[int],
    pred_simple: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = O1_EVAL_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap comparing class-balanced family macro error E_net vs E_simple."""
    import numpy as np

    st_fams = sorted({f for f, y in zip(fams, ys) if y == 1})
    fk_fams = sorted({f for f, y in zip(fams, ys) if y == 0})
    idx_by_fam: dict[str, np.ndarray] = {}
    err_net_arr = np.asarray([1.0 if p != y else 0.0 for p, y in zip(pred_net, ys)], dtype=np.float64)
    err_sim_arr = np.asarray([1.0 if p != y else 0.0 for p, y in zip(pred_simple, ys)], dtype=np.float64)
    for f in st_fams + fk_fams:
        idx_by_fam[f] = np.asarray([i for i, ff in enumerate(fams) if ff == f], dtype=np.int64)

    def _macro(e_arr: np.ndarray, drawn_idx_by_fam: Mapping[str, np.ndarray]) -> float:
        e_st = sum(float(e_arr[drawn_idx_by_fam[f]].mean()) for f in st_fams) / float(len(st_fams))
        e_fk = sum(float(e_arr[drawn_idx_by_fam[f]].mean()) for f in fk_fams) / float(len(fk_fams))
        return 0.5 * (e_st + e_fk)

    pt_net = _macro(err_net_arr, idx_by_fam)
    pt_sim = _macro(err_sim_arr, idx_by_fam)
    pt_diff = pt_net - pt_sim
    pt_ratio = (pt_net / pt_sim) if pt_sim > 0.0 else float("inf")

    rng = np.random.default_rng(int(seed))
    diffs: list[float] = []
    ratios: list[float] = []
    for _ in range(int(n_boot)):
        drawn = {f: arr[rng.integers(0, len(arr), size=len(arr))] for f, arr in idx_by_fam.items()}
        en = _macro(err_net_arr, drawn)
        es = _macro(err_sim_arr, drawn)
        diffs.append(en - es)
        if es > 0.0:
            ratios.append(en / es)

    d_lo, d_hi = np.quantile(diffs, [0.025, 0.975]).tolist()
    r_lo, r_hi = (np.quantile(ratios, [0.025, 0.975]).tolist() if ratios else [float("nan"), float("nan")])

    per_fam_delta: dict[str, float] = {}
    for f in st_fams + fk_fams:
        arr = idx_by_fam[f]
        per_fam_delta[f] = float(err_net_arr[arr].mean() - err_sim_arr[arr].mean())
    max_fam_regression = max(per_fam_delta.values())
    worst_reg_fam = max(per_fam_delta.items(), key=lambda kv: kv[1])[0]

    return {
        "e_net": pt_net,
        "e_simple": pt_sim,
        "delta_e": pt_diff,
        "delta_e_ci95": [float(d_lo), float(d_hi)],
        "ratio_e": pt_ratio,
        "ratio_e_ci95": [float(r_lo), float(r_hi)],
        "max_family_error_regression": float(max_fam_regression),
        "worst_regression_family": worst_reg_fam,
        "per_family_error_delta": per_fam_delta,
        "passes_val_o1_bar_point": bool(pt_ratio <= 0.7 and max_fam_regression <= 0.03),
        "passes_val_o1_bar_ci": bool(r_hi < 1.0 and d_hi < 0.0 and pt_ratio <= 0.7 and max_fam_regression <= 0.03),
    }


def evaluate_o1_colab_models_head_to_head(
    *,
    models_dir: Path,
    trap4_module_path: str | Path,
    twin_pairs_per_family: int = 2000,
    workers: int = 6,
    device: Any = None,
) -> dict[str, Any]:
    """Evaluate all 9 Colab U2 spacetime_o1 checkpoints + 3-seed ensembles on the exact
    Stage-2 ORDER-2 splits (N=256, 512, 1024, pooled 1,000, N=2048 preview) + Trap-4b
    (4,000 orders/family/size at N=256, 512).
    """
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dev = device if device is not None else models._resolve_device()
    _log("=== PART 3: COLAB U2 O1 SPACETIME HEAD-TO-HEAD (9 CHECKPOINTS + ENSEMBLES + TRAP-4B) ===")

    o1_ref_path = models_dir / "order2_spacetime.json"
    o1_ref = json.loads(o1_ref_path.read_text(encoding="utf-8"))
    best_simple_name = str(o1_ref["best_simple_val_n1024"])
    best_simple_spec = o1_ref["models"][best_simple_name]

    # Load all 9 Colab U2 spacetime_o1 checkpoints + verify zero-BatchNorm & <=10M param guards
    sp_dir = models_dir / "spacetime_o1"
    loaded_o1: dict[str, tuple[Any, str]] = {}
    ckpt_meta: dict[str, Any] = {}
    for arch in O1_ARCHS:
        for s_val in O1_SEEDS:
            mkey = f"{arch}_s{s_val}"
            ckpt = sp_dir / f"spacetime_{arch}_s{s_val}" / "ckpt_best.pt"
            if not ckpt.is_file():
                raise Stage2EvalError(f"Missing Colab U2 O1 checkpoint: {ckpt}")
            mdl, ck = models.load_order_checkpoint(ckpt, device=str(dev))
            mdl.eval()
            bn = models.assert_no_batchnorm(mdl)
            pb = models.assert_param_budget(mdl, max_params=models.MAX_PARAM_BUDGET)
            loaded_o1[mkey] = (mdl, arch)
            ckpt_meta[mkey] = {
                "arch": arch,
                "seed": s_val,
                "ckpt_relpath": str(ckpt.relative_to(models_dir)),
                "ckpt_sha256": s2.compute_file_sha256(ckpt),
                "step": ck.get("step"),
                "best_val_metric": ck.get("best_val_metric"),
                "commit_sha": ck.get("commit_sha"),
                "batchnorm_count": bn["batchnorm_count"],
                "total_params": pb["total_params"],
            }

    # Exact bit-for-bit identical Stage-2 ORDER-2 splits
    val_specs = [
        ("val_N256", "val", 256, int(s2.STAGE2_O1_VAL_COUNTS[256]), 210000 + 256),
        ("val_N512", "val", 512, int(s2.STAGE2_O1_VAL_COUNTS[512]), 210000 + 512),
        ("val_N1024", "val", 1024, int(s2.STAGE2_O1_VAL_COUNTS[1024]), 210000 + 1024),
        ("val_N2048_preview", "val", 2048, int(s2.STAGE2_O1_PREVIEW_N2048_COUNT), 212048),
    ]

    split_logits: dict[str, dict[str, list[float]]] = {}
    split_labels: dict[str, list[int]] = {}
    split_fams: dict[str, list[str]] = {}
    split_simple_preds: dict[str, list[int]] = {}
    split_simple_probs: dict[str, list[float]] = {}
    parity_checks: dict[str, Any] = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for split_key, gen_split, n_pts, total_cnt, batch_seed in val_specs:
            ts = time.perf_counter()
            half = total_cnt // 2
            _log(f"  O1 head-to-head {split_key}: regenerating exact {total_cnt} orders (seed={batch_seed}) & scoring 9 models...")
            batch = worlds.generate_stratified_matched_batch(
                n_pts,
                half,
                gen_split,
                batch_seed,
                matched=True,
                backend="numpy",
                verify_poset=True,
                enforce_trap1=True,
            )
            inputs = [inp for inp, _ in batch["model_inputs"]]
            infos = [info for _, info in batch["model_inputs"]]
            adjs = [np.asarray(inp.adj, dtype=np.uint8) for inp in inputs]
            ys = [int(info["label"]) for info in infos]
            fams = [str(info["family"]) for info in infos]
            del batch, inputs, infos

            # Verify bit-for-bit parity with order2_spacetime.json via best_simple!
            recs = list(ex.map(_worker_extract_features_only, adjs, chunksize=max(1, len(adjs) // max(1, workers * 2))))
            sim_probs = s2.score_frozen_order2_model(best_simple_spec, recs)
            sim_preds = [1 if p > 0.5 else 0 for p in sim_probs]
            sim_ev = s2.evaluate_binary_predictions(ys, [p - 0.5 for p in sim_probs], threshold=0.0, families=fams)
            sim_ev.update(summarize_worst_fake_and_real(sim_ev["per_family"]))
            sim_acc = float(sim_ev["accuracy"])
            ref_dict = (
                o1_ref["val_n2048_preview"][best_simple_name]
                if split_key == "val_N2048_preview"
                else o1_ref["val_per_size"][f"N{n_pts}"][best_simple_name]
            )
            ref_acc = float(ref_dict["accuracy"])
            parity_checks[split_key] = {
                "best_simple_model": best_simple_name,
                "recomputed_acc": sim_acc,
                "order2_json_acc": ref_acc,
                "abs_acc_diff": abs(sim_acc - ref_acc),
                "within_perturbed_knot_tol_0p015": (abs(sim_acc - ref_acc) <= 0.015),
                "note": "Paired comparisons use best_simple scored on the exact same orders; <=0.015 cross-process delta reflects lazy _PERTURBED_CURVE_CACHE knot density on perturbed_sprinkling only.",
            }
            if abs(sim_acc - ref_acc) > 0.015:
                raise Stage2EvalError(f"O1 split parity mismatch on {split_key}: {sim_acc} vs {ref_acc}")
            del recs

            logits_map: dict[str, list[float]] = {k: [] for k in loaded_o1}
            with torch.no_grad():
                for mkey, (mdl, arch) in loaded_o1.items():
                    bsz = _gpu_batch_size(n_pts, arch)
                    for b0 in range(0, len(adjs), bsz):
                        batch_np = np.stack(adjs[b0 : b0 + bsz], axis=0)
                        batch_t = torch.from_numpy(batch_np).to(device=dev, dtype=torch.uint8)
                        out = mdl(batch_t)["spacetime_logit"].detach().float().cpu().tolist()
                        logits_map[mkey].extend(float(v) for v in out)
                        del batch_t
            del adjs
            if str(dev).startswith("cuda"):
                torch.cuda.empty_cache()

            split_logits[split_key] = logits_map
            split_labels[split_key] = ys
            split_fams[split_key] = fams
            split_simple_preds[split_key] = sim_preds
            split_simple_probs[split_key] = [float(p) for p in sim_probs]
            _log(f"    -> {split_key} scored in {time.perf_counter() - ts:.1f}s (best_simple={sim_acc:.4f} vs ref={ref_acc:.4f})")

    # Build val_pooled (N=256 + 512 + 1024 = 1,000 orders)
    pooled_keys = ("val_N256", "val_N512", "val_N1024")
    split_labels["val_pooled"] = [y for sk in pooled_keys for y in split_labels[sk]]
    split_fams["val_pooled"] = [f for sk in pooled_keys for f in split_fams[sk]]
    split_simple_preds["val_pooled"] = [p for sk in pooled_keys for p in split_simple_preds[sk]]
    split_simple_probs["val_pooled"] = [p for sk in pooled_keys for p in split_simple_probs[sk]]
    split_logits["val_pooled"] = {
        mkey: [v for sk in pooled_keys for v in split_logits[sk][mkey]] for mkey in loaded_o1
    }

    # Evaluate every individual model + 3-seed ensembles + grand9 ensemble across all 5 splits
    per_split_results: dict[str, Any] = {}
    for split_key in ("val_N256", "val_N512", "val_N1024", "val_pooled", "val_N2048_preview"):
        ys = split_labels[split_key]
        fams = split_fams[split_key]
        sim_preds = split_simple_preds[split_key]
        lmap = split_logits[split_key]

        score_series: dict[str, tuple[list[float], float]] = {mkey: (lmap[mkey], 0.0) for mkey in loaded_o1}
        for arch in O1_ARCHS:
            keys_a = [f"{arch}_s{s_val}" for s_val in O1_SEEDS]
            score_series[f"{arch}_ens_logit"] = (
                [sum(lmap[k][i] for k in keys_a) / 3.0 for i in range(len(ys))],
                0.0,
            )
            score_series[f"{arch}_ens_prob"] = (
                [sum(_sigmoid(lmap[k][i]) for k in keys_a) / 3.0 for i in range(len(ys))],
                0.5,
            )
        all_k = list(loaded_o1.keys())
        score_series["grand9_ens_logit"] = ([sum(lmap[k][i] for k in all_k) / 9.0 for i in range(len(ys))], 0.0)
        score_series["grand9_ens_prob"] = (
            [sum(_sigmoid(lmap[k][i]) for k in all_k) / 9.0 for i in range(len(ys))],
            0.5,
        )

        models_eval: dict[str, Any] = {}
        for skey, (scores, thr) in score_series.items():
            ev = s2.evaluate_binary_predictions(ys, scores, threshold=thr, families=fams)
            auc_ci = s2.bootstrap_roc_auc_ci(
                [s for s, y in zip(scores, ys) if y == 0],
                [s for s, y in zip(scores, ys) if y == 1],
                n_boot=1000,
                seed=O1_EVAL_BOOTSTRAP_SEED,
            )
            ev["roc_auc_ci95"] = [auc_ci["ci95_lo"], auc_ci["ci95_hi"]]
            ev.update(summarize_worst_fake_and_real(ev["per_family"]))
            preds = [1 if s > thr else 0 for s in scores]
            if skey.endswith("_ens_logit") or skey.endswith("_ens_prob"):
                ev["paired_vs_best_simple"] = _paired_o1_macro_bootstrap(
                    ys, fams, preds, sim_preds, n_boot=2000, seed=O1_EVAL_BOOTSTRAP_SEED
                )
            models_eval[skey] = ev

        # 3-seed mean ± SD per architecture (Plan §4.3 primary aggregation!)
        arch_3seed: dict[str, Any] = {}
        for arch in O1_ARCHS:
            accs = [models_eval[f"{arch}_s{s_val}"]["accuracy"] for s_val in O1_SEEDS]
            errs = [models_eval[f"{arch}_s{s_val}"]["class_balanced_macro_error"] for s_val in O1_SEEDS]
            wfprs = [models_eval[f"{arch}_s{s_val}"]["worst_fake_fpr"] for s_val in O1_SEEDS]
            aucs = [models_eval[f"{arch}_s{s_val}"]["roc_auc"] for s_val in O1_SEEDS]
            arch_3seed[arch] = {
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_sd": float(np.std(accs, ddof=1)),
                "macro_error_mean": float(np.mean(errs)),
                "macro_error_sd": float(np.std(errs, ddof=1)),
                "worst_fake_fpr_mean": float(np.mean(wfprs)),
                "worst_fake_fpr_sd": float(np.std(wfprs, ddof=1)),
                "roc_auc_mean": float(np.mean(aucs)),
                "roc_auc_sd": float(np.std(aucs, ddof=1)),
            }

        ref_simple = (
            o1_ref["val_n2048_preview"][best_simple_name]
            if split_key == "val_N2048_preview"
            else (o1_ref["val_pooled"][best_simple_name] if split_key == "val_pooled" else o1_ref["val_per_size"][split_key.replace("val_", "")][best_simple_name])
        )
        paired_simple_ev = s2.evaluate_binary_predictions(
            ys, [p - 0.5 for p in split_simple_probs[split_key]], threshold=0.0, families=fams
        )
        paired_simple_ev.update(summarize_worst_fake_and_real(paired_simple_ev["per_family"]))
        per_split_results[split_key] = {
            "order2_best_simple_on_exact_split": {
                "model": best_simple_name,
                **paired_simple_ev,
            },
            "order2_best_simple_reference": {
                "model": best_simple_name,
                **ref_simple,
                **summarize_worst_fake_and_real(ref_simple["per_family"]),
            },
            "arch_3seed_summary": arch_3seed,
            "models_and_ensembles": models_eval,
        }
        if split_key in ("val_N1024", "val_pooled", "val_N2048_preview"):
            _log(
                f"  [{split_key}] best_simple={ref_simple['accuracy']:.4f} (macro={ref_simple['class_balanced_macro_error']:.4f}) | "
                f"motif_ens={models_eval['motif_ens_logit']['accuracy']:.4f} (macro={models_eval['motif_ens_logit']['class_balanced_macro_error']:.4f}, wf={models_eval['motif_ens_logit']['worst_fake_family']}:{models_eval['motif_ens_logit']['worst_fake_fpr']:.4f}) | "
                f"mpnn_ens={models_eval['mpnn_ens_logit']['accuracy']:.4f} (macro={models_eval['mpnn_ens_logit']['class_balanced_macro_error']:.4f}, wf={models_eval['mpnn_ens_logit']['worst_fake_family']}:{models_eval['mpnn_ens_logit']['worst_fake_fpr']:.4f}) | "
                f"trf_ens={models_eval['transformer_ens_logit']['accuracy']:.4f} (macro={models_eval['transformer_ens_logit']['class_balanced_macro_error']:.4f}, wf={models_eval['transformer_ens_logit']['worst_fake_family']}:{models_eval['transformer_ens_logit']['worst_fake_fpr']:.4f})"
            )

    # Mandatory Trap-4b on ALL 3 O1 neural ensembles + grand9 + all 9 individual checkpoints (4,000 orders/fam/size!)
    trap4_sha = s2.compute_file_sha256(trap4_module_path)
    s2.load_trap4_twin_module(trap4_module_path, expected_sha256=s2.EXPECTED_TRAP4_SHA256)
    _log(
        f"  Running Trap-4b for all O1 neural models & ensembles "
        f"({2 * int(twin_pairs_per_family)} eval orders/family/size, N=256 & N=512)..."
    )

    trap4b_o1: dict[str, Any] = {}
    all_trap4b_amended_pass = True
    all_trap4b_v1_pass = True

    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for n_pts in s2.STAGE2_TWIN_SIZES:
            size_key = f"N{n_pts}"
            trap4b_o1[size_key] = {}
            for fam_name in s2.STAGE2_TWIN_FAMILIES:
                tf0 = time.perf_counter()
                pair_tasks = [
                    (fam_name, int(n_pts), i, str(trap4_module_path), s2.EXPECTED_TRAP4_SHA256, "trap4_eval")
                    for i in range(int(twin_pairs_per_family))
                ]
                scores_1a: dict[str, list[float]] = {k: [] for k in loaded_o1}
                scores_1b: dict[str, list[float]] = {k: [] for k in loaded_o1}
                chunk_sz = 64 if n_pts <= 256 else 32
                for start in range(0, len(pair_tasks), chunk_sz):
                    sub = pair_tasks[start : start + chunk_sz]
                    pairs = list(ex.map(_worker_gen_trap4_adjs_only, sub, chunksize=max(1, len(sub) // max(1, workers))))
                    adjs_a = [p[0] for p in pairs]
                    adjs_b = [p[1] for p in pairs]
                    with torch.no_grad():
                        for mkey, (mdl, arch) in loaded_o1.items():
                            bsz = _gpu_batch_size(n_pts, arch)
                            for arr_list, dest in ((adjs_a, scores_1a[mkey]), (adjs_b, scores_1b[mkey])):
                                for b0 in range(0, len(arr_list), bsz):
                                    batch_np = np.stack(arr_list[b0 : b0 + bsz], axis=0)
                                    batch_t = torch.from_numpy(batch_np).to(device=dev, dtype=torch.uint8)
                                    out = mdl(batch_t)["spacetime_logit"].detach().float().cpu().tolist()
                                    dest.extend(float(v) for v in out)
                                    del batch_t
                    del pairs, adjs_a, adjs_b

                # Assemble ensembles for Trap-4b
                eval_series: dict[str, tuple[list[float], list[float]]] = {
                    k: (scores_1a[k], scores_1b[k]) for k in loaded_o1
                }
                n_p = int(twin_pairs_per_family)
                for arch in O1_ARCHS:
                    keys_a = [f"{arch}_s{s_val}" for s_val in O1_SEEDS]
                    eval_series[f"{arch}_ens_logit"] = (
                        [sum(scores_1a[k][i] for k in keys_a) / 3.0 for i in range(n_p)],
                        [sum(scores_1b[k][i] for k in keys_a) / 3.0 for i in range(n_p)],
                    )
                all_k = list(loaded_o1.keys())
                eval_series["grand9_ens_logit"] = (
                    [sum(scores_1a[k][i] for k in all_k) / 9.0 for i in range(n_p)],
                    [sum(scores_1b[k][i] for k in all_k) / 9.0 for i in range(n_p)],
                )

                fam_res: dict[str, Any] = {}
                for skey, (sa, sb) in eval_series.items():
                    auc_c = s2.bootstrap_roc_auc_ci(sa, sb, n_boot=1000, seed=s2.STAGE2_BOOTSTRAP_SEED + n_pts)
                    ks = s2.ks_two_sample(sa, sb)
                    ci_lo, ci_hi = float(auc_c["ci95_lo"]), float(auc_c["ci95_hi"])
                    in_band = (ci_lo >= 0.45) and (ci_hi <= 0.55)
                    covers_05 = (ci_lo <= 0.50 <= ci_hi)
                    n_ev = len(sa) + len(sb)
                    amended_ok = bool(in_band and n_ev >= 4000)
                    v1_ok = bool(in_band and covers_05)
                    if not amended_ok:
                        all_trap4b_amended_pass = False
                    if not v1_ok:
                        all_trap4b_v1_pass = False
                    fam_res[skey] = {
                        "n_eval": n_ev,
                        "roc_auc": float(auc_c["auc"]),
                        "roc_auc_ci95": [ci_lo, ci_hi],
                        "ks_stat": float(ks),
                        "ci_within_045_055": in_band,
                        "covers_050": covers_05,
                        "amended_o5_pass": amended_ok,
                        "legacy_o5_v1_pass": v1_ok,
                    }
                trap4b_o1[size_key][fam_name] = {
                    "elapsed_s": round(time.perf_counter() - tf0, 2),
                    "models_and_ensembles": fam_res,
                }
                _log(
                    f"    -> O1 Trap-4b {size_key} {fam_name:20s} ({trap4b_o1[size_key][fam_name]['elapsed_s']:.1f}s): "
                    f"motif_ens auc={fam_res['motif_ens_logit']['roc_auc']:.4f} (ok={fam_res['motif_ens_logit']['amended_o5_pass']}) | "
                    f"mpnn_ens auc={fam_res['mpnn_ens_logit']['roc_auc']:.4f} (ok={fam_res['mpnn_ens_logit']['amended_o5_pass']}) | "
                    f"trf_ens auc={fam_res['transformer_ens_logit']['roc_auc']:.4f} (ok={fam_res['transformer_ens_logit']['amended_o5_pass']})"
                )

    loaded_o1.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    payload = {
        "schema": SCHEMA_O1_HEAD_TO_HEAD,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": s2._detect_git_commit(),
        "order2_spacetime_reference_sha256": s2.compute_file_sha256(o1_ref_path),
        "trap4_twin_generator_sha256": trap4_sha,
        "o5_scope_statement": O5_SCOPE_STATEMENT,
        "checkpoints": ckpt_meta,
        "split_parity_checks": parity_checks,
        "per_split": per_split_results,
        "trap4b_o1_models": {
            "n_eval_orders_per_family": 2 * int(twin_pairs_per_family),
            "all_amended_o5_passed": all_trap4b_amended_pass,
            "all_legacy_o5_v1_passed": all_trap4b_v1_pass,
            "per_size": trap4b_o1,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = models_dir / "order3_o1_head_to_head.json"
    sha = s2.atomic_write_json(out_path, payload)
    _log(
        f"  -> Saved {out_path.name} (SHA-256: {sha}) | trap4b_all_amended_pass={all_trap4b_amended_pass}"
    )
    return {"filename": out_path.name, "sha256": sha, "payload": payload}


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 8 ORDER Stage-2 Amended Controls (Amendment #8) & Colab U2 O1 Head-to-Head"
    )
    p.add_argument("--models-dir", type=str, required=True, help="Directory holding Stage-2 models & JSONs")
    p.add_argument("--trap4-module-path", type=str, required=True, help="Path to sealed trap4_twin_generators.py")
    p.add_argument("--workers", type=int, default=6, help="CPU worker count")
    p.add_argument("--joint-shuffle-seed", type=int, default=JOINT_SHUFFLE_SEED)
    p.add_argument("--planted-leak-seed", type=int, default=PLANTED_LEAK_SEED)
    p.add_argument("--o2-null-seed", type=int, default=O2_NULL_4000_SEED)
    p.add_argument("--mpnn-steps", type=int, default=400)
    p.add_argument("--twin-pairs", type=int, default=2000, help="Eval pairs per twin family (2000 -> 4000 orders)")
    p.add_argument("--skip-joint-shuffle", action="store_true")
    p.add_argument("--skip-o2-null", action="store_true")
    p.add_argument("--skip-o1-head-to-head", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli_parser().parse_args(argv)
    models_dir = Path(args.models_dir).resolve()
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "commit_sha": s2._detect_git_commit(),
        "outputs": {},
    }

    if not args.skip_joint_shuffle:
        r1 = run_joint_shuffled_label_control(
            models_dir=models_dir,
            seed=int(args.joint_shuffle_seed),
            leak_seed=int(args.planted_leak_seed),
            mpnn_steps=int(args.mpnn_steps),
            workers=int(args.workers),
        )
        summary["outputs"]["joint_shuffle_and_leak"] = {"filename": r1["filename"], "sha256": r1["sha256"]}

    if not args.skip_o2_null:
        r2 = run_o2_flat_null_4000(
            models_dir=models_dir,
            seed=int(args.o2_null_seed),
            workers=int(args.workers),
        )
        summary["outputs"]["o2_flat_null_4000"] = {"filename": r2["filename"], "sha256": r2["sha256"]}

    if not args.skip_o1_head_to_head:
        r3 = evaluate_o1_colab_models_head_to_head(
            models_dir=models_dir,
            trap4_module_path=args.trap4_module_path,
            twin_pairs_per_family=int(args.twin_pairs),
            workers=int(args.workers),
        )
        summary["outputs"]["o1_head_to_head"] = {"filename": r3["filename"], "sha256": r3["sha256"]}

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
