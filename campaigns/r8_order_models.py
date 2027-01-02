#!/usr/bin/env python3
"""Round 8 ORDER-3: Permutation-Invariant Neural Architectures, Bayes Calibration & GPU Trainer.

Implements three distinct, strictly permutation-invariant, batch-leak-free neural architectures
for finite strict partial orders (causal sets) presented solely as unlabeled binary adjacency
matrices ``A`` of shape ``[B, N, N]`` (zero vertex-index positional encodings, zero BatchNorm,
strictly ``<= 10,000,000`` trainable parameters each):

  1. ``CausalDualMPNN`` (pure-adjacency): Bidirectional message passing over full causal
     relation ``(A, A^T)`` AND exact Hasse links ``(L, L^T)`` where ``L = A & ((A @ A) == 0)``,
     with LayerNorm, residual GELU blocks, and multi-stat symmetric readout (<= 3M params).
  2. ``CausalRelationTransformer`` (pure-adjacency): Relation-biased multi-head graph attention
     over pairwise causal-relation & Alexandrov interval-size buckets derived strictly from
     ``(A, A^T, L, L^T, A @ A)``, with chunked attention for ``N <= 2560``, exact bucket-wise
     edge-conditioned value aggregation, Pre-LayerNorm, and Set-Attention (PMA) readout (<= 4M params).
  3. ``MotifDeepSetNet`` (pattern-count / local subgraph profile): GPU-native per-node local
     interval-size histograms + exact 3-, 4-, and 5-element poset motif statistics fed into a
     LayerNorm DeepSets + residual MLP (<= 2M params).

Also provides:
  - Mandatory fail-closed guards (``assert_no_batchnorm``, ``assert_param_budget``,
    ``assert_permutation_and_batch_invariance``, ``compute_model_artifact_sha256``), working on
    both PyTorch modules and pure-Python duck-typed models.
  - Resumable on-the-fly GPU/CPU training CLI (``train``, ``bayes-cal``, ``eval-o2``) with
    atomic checkpointing, ``SIGTERM``/``--max-minutes`` graceful pause-and-resume, and
    pre-exam Bayes calibration verification against exact Bayes accuracy (<= 2.0 pp gap).

Pure Python >= 3.10 standard library at module top level (``pyproject.toml`` ``dependencies = []``);
``torch`` and ``numpy`` are strictly lazy-imported inside functions.

Every numerical result is strictly ``computed, not proved`` (``KERNEL_AUTHORITY == 0``).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
from statistics import NormalDist
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

from campaigns import r8_order_worlds_train as worlds


# ---------------------------------------------------------------------------
# Constants & Epistemic Metadata
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
EPISTEMIC_BANNER: str = "computed, not proved"
EPISTEMIC_CODE: str = "computed_not_proved"

SCHEMA_R8_ORDER_CKPT: str = "physproof-r8-order-model-ckpt/v1"
SCHEMA_R8_ORDER_RUN: str = "physproof-r8-order-train-run/v1"
SCHEMA_R8_ORDER_BAYES_CAL: str = "physproof-r8-order-bayes-cal/v1"
SCHEMA_R8_ORDER_EVAL_O2: str = "physproof-r8-order-eval-o2/v1"

MAX_PARAM_BUDGET: int = 10_000_000
DEFAULT_INVARIANCE_TOL: float = 1e-5
MIN_INVARIANCE_PERMS: int = 10
MAX_BAYES_GAP_PP: float = 2.0
WILSON_Z95: float = 1.959963984540054

MODEL_SEEDS: tuple[int, ...] = (20270101, 20270102, 20270103)
BOOTSTRAP_SEED: int = 20270199
O2_SIZE_GRID: tuple[int, ...] = (128, 256, 512, 1024, 1280, 1500, 1650, 2048, 2560)

SUPPORTED_ARCHS: tuple[str, ...] = ("mpnn", "transformer", "motif")
SUPPORTED_TASKS: tuple[str, ...] = ("spacetime", "dim", "curvature_o2", "bayes_density", "bayes_hetero")
ARCH_CLASS_NAMES: dict[str, str] = {
    "mpnn": "CausalDualMPNN",
    "transformer": "CausalRelationTransformer",
    "motif": "MotifDeepSetNet",
}
ARCH_GROUPS: dict[str, str] = {
    "mpnn": "pure_adjacency",
    "transformer": "pure_adjacency",
    "motif": "motif_profile",
}
DEFAULT_OUTPUT_KEYS: tuple[str, ...] = ("spacetime_logit", "dim_pred", "curv_logit")

# Per-architecture parameter ceilings for sanity assertions (all strictly <= 10M)
ARCH_TARGET_CAPS: dict[str, int] = {
    "mpnn": 3_000_000,
    "transformer": 4_000_000,
    "motif": 2_000_000,
}

# Number of pairwise relation + interval buckets in CausalRelationTransformer
NUM_RELATION_BUCKETS: int = 16


class OrderModelGuardError(ValueError):
    """Fail-closed guard violation for ORDER-3 model constraints (BatchNorm, params, invariance)."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Helpers (Hashing, Stats, Git Commit, Duck-Typing)
# ---------------------------------------------------------------------------
def compute_model_artifact_sha256(path: str | Path) -> str:
    """Stream-compute the lowercase SHA-256 hex digest of a frozen model checkpoint/artifact."""
    p = Path(path)
    if not p.is_file():
        raise OrderModelGuardError(f"Model artifact does not exist: {p}")
    size = p.stat().st_size
    if size <= 0:
        raise OrderModelGuardError(f"Model artifact is empty (0 bytes): {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_git_commit_sha() -> str:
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
            sha = proc.stdout.strip()
            if len(sha) >= 7:
                return sha
    except Exception:
        pass
    return "unknown"


def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.split(".")[0] == "torch" and hasattr(obj, "ndim") and hasattr(obj, "shape")


def _is_torch_module(obj: Any) -> bool:
    for cls in type(obj).__mro__:
        if cls.__module__.startswith("torch.nn") and cls.__name__ == "Module":
            return True
    return False


def _wilson_ci95(k: int, n: int) -> tuple[float, float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k / n."""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = float(k) / float(n)
    z = WILSON_Z95
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return p, max(0.0, center - half), min(1.0, center + half)


def _roc_auc_tie_aware(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC in pure Python stdlib."""
    n0 = len(neg_scores)
    n1 = len(pos_scores)
    if n0 == 0 or n1 == 0:
        return 0.5
    tagged = [(float(v), 0) for v in neg_scores] + [(float(v), 1) for v in pos_scores]
    tagged.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    total = n0 + n1
    while i < total:
        j = i + 1
        while j < total and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if tagged[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u_stat = rank_sum_pos - 0.5 * n1 * (n1 + 1)
    return u_stat / float(n0 * n1)


def _probit_interpolate_n95(
    ns: Sequence[int],
    accs: Sequence[float],
    target_acc: float = 0.95,
) -> float | None:
    """Log-N probit interpolation of N_95 crossing accuracy = target_acc."""
    if len(ns) < 2 or len(ns) != len(accs):
        return None
    nd = NormalDist()
    eps = 1e-6
    z_target = nd.inv_cdf(target_acc)
    pairs = sorted(zip(ns, accs), key=lambda p: p[0])
    for (n0, a0), (n1, a1) in zip(pairs[:-1], pairs[1:]):
        if a0 <= target_acc <= a1 and a1 > a0:
            z0 = nd.inv_cdf(max(eps, min(1.0 - eps, float(a0))))
            z1 = nd.inv_cdf(max(eps, min(1.0 - eps, float(a1))))
            if z1 <= z0:
                continue
            frac = (z_target - z0) / (z1 - z0)
            log_n = math.log(float(n0)) + frac * (math.log(float(n1)) - math.log(float(n0)))
            return math.exp(log_n)
    return None


def _bootstrap_n95_ci(
    ns: Sequence[int],
    correct_flags_by_n: dict[int, list[int]],
    *,
    target_acc: float = 0.95,
    n_boot: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | None]:
    """Nonparametric bootstrap 95% CI for probit-interpolated N_95."""
    point_accs = [
        sum(correct_flags_by_n[n]) / float(max(1, len(correct_flags_by_n[n])))
        for n in ns
    ]
    point = _probit_interpolate_n95(ns, point_accs, target_acc=target_acc)
    rng = random.Random(int(seed))
    boot_vals: list[float] = []
    counts_by_n = {n: (sum(correct_flags_by_n[n]), len(correct_flags_by_n[n])) for n in ns}
    for _ in range(int(n_boot)):
        b_accs: list[float] = []
        for n in ns:
            k_tot, m_tot = counts_by_n[n]
            p_hat = k_tot / float(max(1, m_tot))
            # Exact binomial resample via Bernoulli sum (fast & pure stdlib)
            if m_tot <= 0:
                b_accs.append(0.5)
            else:
                # Normal approximation only if huge; exact for m_tot <= 2000
                k_draw = sum(1 for _i in range(m_tot) if rng.random() < p_hat)
                b_accs.append(k_draw / float(m_tot))
        est = _probit_interpolate_n95(ns, b_accs, target_acc=target_acc)
        if est is not None and math.isfinite(est):
            boot_vals.append(est)
    if len(boot_vals) < max(10, n_boot // 10):
        return {"point": point, "ci95_lo": None, "ci95_hi": None, "n_valid_boot": float(len(boot_vals))}
    boot_vals.sort()
    lo_idx = max(0, int(math.floor(0.025 * (len(boot_vals) - 1))))
    hi_idx = min(len(boot_vals) - 1, int(math.ceil(0.975 * (len(boot_vals) - 1))))
    return {
        "point": point,
        "ci95_lo": boot_vals[lo_idx],
        "ci95_hi": boot_vals[hi_idx],
        "n_valid_boot": float(len(boot_vals)),
    }


def _calibrate_binary_threshold(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """Calibrate scalar logit threshold maximizing balanced accuracy strictly on calibration split."""
    if len(scores) != len(labels) or not scores:
        raise OrderModelGuardError("Calibration requires non-empty equal-length scores and labels")
    n0 = sum(1 for y in labels if y == 0)
    n1 = sum(1 for y in labels if y == 1)
    if n0 == 0 or n1 == 0:
        return 0.0, 0.5
    order = sorted(zip(scores, labels), key=lambda p: p[0])
    # Evaluate midpoints between distinct consecutive scores plus extremes
    best_tau = 0.0
    best_bacc = -1.0
    tp = n1
    tn = 0
    # At tau < min(scores), all predicted 1: tp=n1, tn=0 -> bacc=0.5
    bacc0 = 0.5 * (tn / float(n0) + tp / float(n1))
    best_bacc = bacc0
    best_tau = order[0][0] - 1.0
    m = len(order)
    i = 0
    while i < m:
        j = i + 1
        while j < m and order[j][0] == order[i][0]:
            j += 1
        for k in range(i, j):
            if order[k][1] == 1:
                tp -= 1
            else:
                tn += 1
        if j < m:
            tau = 0.5 * (order[j - 1][0] + order[j][0])
        else:
            tau = order[j - 1][0] + 1.0
        bacc = 0.5 * (tn / float(n0) + tp / float(n1))
        if bacc > best_bacc or (bacc == best_bacc and abs(tau) < abs(best_tau)):
            best_bacc = bacc
            best_tau = tau
        i = j
    return float(best_tau), float(best_bacc)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Mandatory Fail-Closed Guards (Work on BOTH PyTorch AND Pure-Python Models!)
# ---------------------------------------------------------------------------
def _is_batchnorm_module(mod: Any) -> bool:
    """Detect any BatchNorm / SyncBatchNorm / LazyBatchNorm layer (PyTorch or duck-typed)."""
    for cls in type(mod).__mro__:
        name = cls.__name__
        if "BatchNorm" in name or "_BatchNorm" in name:
            return True
    return False


def assert_no_batchnorm(model: Any) -> dict[str, Any]:
    """Walk ``model.modules()`` and fail closed if ANY BatchNorm / SyncBatchNorm layer exists."""
    offending_batchnorm_layers: list[str] = []
    if hasattr(model, "named_modules") and callable(model.named_modules):
        iterator = list(model.named_modules())
    elif hasattr(model, "modules") and callable(model.modules):
        iterator = [(f"mod_{idx}", m) for idx, m in enumerate(model.modules())]
    else:
        raise OrderModelGuardError(
            f"assert_no_batchnorm expects an object with modules()/named_modules(), got {type(model).__name__}"
        )

    module_count = 0
    for name, mod in iterator:
        module_count += 1
        if _is_batchnorm_module(mod):
            offending_batchnorm_layers.append(f"{name or '<root>'}:{type(mod).__name__}")

    if offending_batchnorm_layers:
        raise OrderModelGuardError(
            "C10 BatchNorm ban violated: found forbidden BatchNorm layer(s): "
            f"{offending_batchnorm_layers}"
        )
    return {
        "passed": True,
        "modules_inspected": module_count,
        "batchnorm_count": 0,
    }


def count_model_parameters(model: Any) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for PyTorch or duck-typed models."""
    if not hasattr(model, "parameters") or not callable(model.parameters):
        raise OrderModelGuardError(
            f"count_model_parameters expects an object with parameters(), got {type(model).__name__}"
        )
    total = 0
    trainable = 0
    for p in model.parameters():
        if hasattr(p, "numel") and callable(p.numel):
            n = int(p.numel())
        elif isinstance(p, int):
            n = int(p)
        else:
            raise OrderModelGuardError(f"Unsupported parameter object {type(p).__name__} without numel()")
        if n < 0:
            raise OrderModelGuardError(f"Negative parameter count {n}")
        total += n
        req_grad = getattr(p, "requires_grad", True)
        if bool(req_grad):
            trainable += n
    return total, trainable


def assert_param_budget(
    model: Any,
    max_params: int = MAX_PARAM_BUDGET,
) -> dict[str, Any]:
    """Fail closed if total parameter count exceeds ``max_params`` (default 10,000,000)."""
    if int(max_params) <= 0:
        raise OrderModelGuardError(f"max_params must be > 0, got {max_params}")
    total_params, trainable_params = count_model_parameters(model)
    if total_params > int(max_params):
        raise OrderModelGuardError(
            f"Parameter budget exceeded: total_params={total_params:,} > max_params={int(max_params):,}"
        )
    return {
        "passed": True,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "max_params": int(max_params),
    }


def _extract_numeric_outputs_pure(
    out: Any,
    batch_size: int,
    check_keys: Sequence[str],
) -> dict[str, list[float]]:
    """Normalize pure-Python model output (dict/sequence/scalar) into ``{key: [float]*B}``."""
    if isinstance(out, dict):
        keys = [k for k in check_keys if k in out]
        if not keys:
            keys = sorted(str(k) for k in out.keys())
        result: dict[str, list[float]] = {}
        for k in keys:
            val = out[k]
            if isinstance(val, (int, float)):
                vals = [float(val)]
            else:
                vals = [float(x) for x in val]
            if len(vals) != batch_size:
                raise OrderModelGuardError(
                    f"Output key {k!r} length {len(vals)} != batch_size {batch_size}"
                )
            for v in vals:
                if not math.isfinite(v):
                    raise OrderModelGuardError(f"Non-finite output in key {k!r}: {v}")
            result[k] = vals
        return result
    if isinstance(out, (int, float)):
        vals = [float(out)]
    else:
        vals = [float(x) for x in out]
    if len(vals) != batch_size:
        raise OrderModelGuardError(f"Output length {len(vals)} != batch_size {batch_size}")
    for v in vals:
        if not math.isfinite(v):
            raise OrderModelGuardError(f"Non-finite model output: {v}")
    return {"output": vals}


def _permute_adj_matrix_pure(mat: Sequence[Sequence[int]], perm: Sequence[int]) -> list[list[int]]:
    """Compute ``P A P^T`` where ``old_i -> perm[old_i]`` in pure Python."""
    n = len(mat)
    inv_perm = [0] * n
    for old_i, new_i in enumerate(perm):
        inv_perm[new_i] = old_i
    return [[int(mat[inv_perm[i]][inv_perm[j]]) for j in range(n)] for i in range(n)]


def _extract_torch_outputs(
    out: Any,
    batch_size: int,
    check_keys: Sequence[str],
) -> dict[str, Any]:
    import torch

    if isinstance(out, dict):
        keys = [k for k in check_keys if k in out]
        if not keys:
            keys = sorted(str(k) for k in out.keys())
        parsed: dict[str, Any] = {}
        for k in keys:
            t = out[k].detach().to(dtype=torch.float64).reshape(-1)
            if int(t.shape[0]) != batch_size:
                raise OrderModelGuardError(
                    f"Output key {k!r} shape {tuple(out[k].shape)} != batch_size {batch_size}"
                )
            if not bool(torch.isfinite(t).all().item()):
                raise OrderModelGuardError(f"Non-finite tensor output in key {k!r}")
            parsed[k] = t
        return parsed
    t = out.detach().to(dtype=torch.float64).reshape(-1)
    if int(t.shape[0]) != batch_size:
        raise OrderModelGuardError(f"Output shape {tuple(out.shape)} != batch_size {batch_size}")
    if not bool(torch.isfinite(t).all().item()):
        raise OrderModelGuardError("Non-finite tensor output")
    return {"output": t}


def assert_permutation_and_batch_invariance(
    model: Any,
    adj_batch: Any,
    *,
    seed: int = MODEL_SEEDS[0],
    n_perms: int = MIN_INVARIANCE_PERMS,
    tol: float = DEFAULT_INVARIANCE_TOL,
    check_keys: Sequence[str] = DEFAULT_OUTPUT_KEYS,
) -> dict[str, Any]:
    """Fail-closed check for BOTH permutation invariance and C10 single-vs-batched parity.

    Enforces:
      1. Permutation invariance: ``max |f(P A P^T) - f(A)| <= tol`` across ``n_perms >= 10``
         independent random vertex shuffles on every order in ``adj_batch``.
      2. Single-vs-batched parity (C10): ``max_i |f(batch)_i - f([x_i])| <= tol``.

    Supports both PyTorch ``nn.Module`` + ``torch.Tensor`` (``[B, N, N]``) and pure-Python
    callable models + nested adjacency lists (``list[list[list[int]]]``).
    """
    if int(n_perms) < MIN_INVARIANCE_PERMS:
        raise OrderModelGuardError(
            f"n_perms must be >= {MIN_INVARIANCE_PERMS} per pre-registered plan, got {n_perms}"
        )
    if float(tol) <= 0.0:
        raise OrderModelGuardError(f"tol must be > 0, got {tol}")

    rng = random.Random(int(seed))
    max_perm_diff = 0.0
    max_batch_diff = 0.0
    checked_keys: list[str] = []

    if _is_torch_tensor(adj_batch) or _is_torch_module(model):
        import torch

        if not _is_torch_tensor(adj_batch):
            adj_t = torch.as_tensor(adj_batch, dtype=torch.float32)
        else:
            adj_t = adj_batch
        if adj_t.ndim == 2:
            adj_t = adj_t.unsqueeze(0)
        if adj_t.ndim != 3 or adj_t.shape[1] != adj_t.shape[2]:
            raise OrderModelGuardError(
                f"Expected [B, N, N] adjacency batch, got shape {tuple(adj_t.shape)}"
            )
        bsz, n_pts = int(adj_t.shape[0]), int(adj_t.shape[1])
        if bsz < 1 or n_pts < 2:
            raise OrderModelGuardError(f"Invalid batch shape [B={bsz}, N={n_pts}]")

        # Put model on matching device in eval mode, restoring previous mode in finally
        was_training = bool(getattr(model, "training", False))
        if hasattr(model, "eval") and callable(model.eval):
            model.eval()
        try:
            # Align input tensor device with model parameters if present
            params_iter = list(model.parameters()) if hasattr(model, "parameters") else []
            if params_iter:
                dev = params_iter[0].device
                adj_t = adj_t.to(device=dev)
            else:
                dev = adj_t.device

            with torch.no_grad():
                base_out = _extract_torch_outputs(model(adj_t), bsz, check_keys)
                checked_keys = sorted(base_out.keys())

                # 1. C10 Single-vs-batched parity: max_i |f(batch)_i - f([x_i])|
                for i in range(bsz):
                    single_out = _extract_torch_outputs(model(adj_t[i : i + 1]), 1, check_keys)
                    for k in checked_keys:
                        diff = float(torch.abs(base_out[k][i] - single_out[k][0]).item())
                        if diff > max_batch_diff:
                            max_batch_diff = diff

                # 2. Permutation invariance across n_perms random shuffles
                for _p_idx in range(int(n_perms)):
                    perm_list = list(range(n_pts))
                    rng.shuffle(perm_list)
                    idx = torch.tensor(perm_list, dtype=torch.long, device=dev)
                    perm_adj = adj_t.index_select(1, idx).index_select(2, idx).contiguous()
                    perm_out = _extract_torch_outputs(model(perm_adj), bsz, check_keys)
                    for k in checked_keys:
                        diff = float(torch.max(torch.abs(perm_out[k] - base_out[k])).item())
                        if diff > max_perm_diff:
                            max_perm_diff = diff
        finally:
            if was_training and hasattr(model, "train") and callable(model.train):
                model.train(True)
    else:
        # Pure-Python path (for stdlib CI and mutation verification)
        batch_list = list(adj_batch)
        if not batch_list:
            raise OrderModelGuardError("Empty adj_batch passed to invariance check")
        # Normalize single 2D matrix to [1, N, N]
        if isinstance(batch_list[0], (list, tuple)) and batch_list[0] and isinstance(batch_list[0][0], (int, float, bool)):
            batch_list = [batch_list]
        bsz = len(batch_list)
        n_pts = len(batch_list[0])
        if n_pts < 2:
            raise OrderModelGuardError(f"Expected N >= 2, got N={n_pts}")
        for m in batch_list:
            if len(m) != n_pts or any(len(row) != n_pts for row in m):
                raise OrderModelGuardError("All matrices in adj_batch must be square with identical N")

        base_out_py = _extract_numeric_outputs_pure(model(batch_list), bsz, check_keys)
        checked_keys = sorted(base_out_py.keys())

        # 1. C10 Single-vs-batched parity
        for i in range(bsz):
            single_out_py = _extract_numeric_outputs_pure(model([batch_list[i]]), 1, check_keys)
            for k in checked_keys:
                diff = abs(base_out_py[k][i] - single_out_py[k][0])
                if diff > max_batch_diff:
                    max_batch_diff = diff

        # 2. Permutation invariance across n_perms random shuffles
        for _p_idx in range(int(n_perms)):
            perm_list = list(range(n_pts))
            rng.shuffle(perm_list)
            perm_batch = [_permute_adj_matrix_pure(mat, perm_list) for mat in batch_list]
            perm_out_py = _extract_numeric_outputs_pure(model(perm_batch), bsz, check_keys)
            for k in checked_keys:
                for i in range(bsz):
                    diff = abs(perm_out_py[k][i] - base_out_py[k][i])
                    if diff > max_perm_diff:
                        max_perm_diff = diff

    if max_perm_diff > float(tol):
        raise OrderModelGuardError(
            f"Permutation invariance violation: max |f(P A P^T) - f(A)| = {max_perm_diff:.3e} > {tol:.3e} "
            f"(n_perms={n_perms}, B={bsz}, N={n_pts})"
        )
    if max_batch_diff > float(tol):
        raise OrderModelGuardError(
            f"C10 single-vs-batch parity violation: max |f(batch)_i - f([x_i])| = {max_batch_diff:.3e} > {tol:.3e} "
            f"(B={bsz}, N={n_pts})"
        )

    return {
        "passed": True,
        "batch_size": bsz,
        "n_elements": n_pts,
        "n_perms": int(n_perms),
        "tol": float(tol),
        "max_perm_diff": max_perm_diff,
        "max_batch_diff": max_batch_diff,
        "checked_keys": checked_keys,
    }


def run_all_model_guards(
    model: Any,
    adj_batch: Any,
    *,
    max_params: int = MAX_PARAM_BUDGET,
    seed: int = MODEL_SEEDS[0],
    n_perms: int = MIN_INVARIANCE_PERMS,
    tol: float = DEFAULT_INVARIANCE_TOL,
) -> dict[str, Any]:
    """Run all three mandatory fail-closed model guards in sequence."""
    bn = assert_no_batchnorm(model)
    pb = assert_param_budget(model, max_params=max_params)
    inv = assert_permutation_and_batch_invariance(
        model, adj_batch, seed=seed, n_perms=n_perms, tol=tol
    )
    return {
        "passed": True,
        "no_batchnorm": bn,
        "param_budget": pb,
        "invariance": inv,
    }


# ---------------------------------------------------------------------------
# Lazy-Defined PyTorch Architectures (Strictly Zero Top-Level Torch Import!)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_model_classes() -> tuple[type[Any], type[Any], type[Any]]:
    """Lazy-define and return ``(CausalDualMPNN, CausalRelationTransformer, MotifDeepSetNet)``."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _normalize_adj_input(adj: Any) -> Any:
        if adj.ndim == 2:
            adj = adj.unsqueeze(0)
        if adj.ndim != 3 or adj.shape[1] != adj.shape[2]:
            raise OrderModelGuardError(f"Expected [B, N, N] adjacency tensor, got {tuple(adj.shape)}")
        return (adj > 0.5).to(dtype=torch.float32)

    def _compute_base_poset_features(A: Any) -> dict[str, Any]:
        """Compute strictly equivariant base poset operators & 26-dim node features from A."""
        bsz, n_pts, _ = A.shape
        denom = float(max(n_pts - 1, 1))
        denom2 = float(max((n_pts - 1) * max(n_pts - 2, 1), 1))
        log_denom = math.log1p(denom)
        sqrt_n = math.sqrt(float(n_pts))

        # Exact integer 2-hop / Alexandrov interval counts: I_ij = (A @ A)_ij
        A2 = torch.bmm(A, A)
        A_bool = A > 0.5
        L_bool = A_bool & (A2 < 0.5)
        L = L_bool.to(dtype=torch.float32)
        AT = A.transpose(1, 2)
        LT = L.transpose(1, 2)

        out_deg = A.sum(dim=2)          # [B, N]
        in_deg = A.sum(dim=1)           # [B, N]
        link_out = L.sum(dim=2)         # [B, N]
        link_in = L.sum(dim=1)          # [B, N]

        # Exact 3-chain incidences (by transitivity A_ij * A_jk => A_ik)
        two_hop_out = (A2 * A).sum(dim=2)  # c3_bottom(i)
        two_hop_in = (A2 * A).sum(dim=1)   # c3_top(i)
        mid_chains = in_deg * out_deg      # c3_mid(i)

        # Exact small k-element Alexandrov interval incidences (k = 1, 2, 3)
        i1 = (A_bool & (A2 > 0.5) & (A2 < 1.5)).to(dtype=torch.float32)
        i2 = (A_bool & (A2 > 1.5) & (A2 < 2.5)).to(dtype=torch.float32)
        i3 = (A_bool & (A2 > 2.5) & (A2 < 3.5)).to(dtype=torch.float32)
        i1_out = i1.sum(dim=2)
        i1_in = i1.sum(dim=1)
        i2_out = i2.sum(dim=2)
        i2_in = i2.sum(dim=1)
        i3_out = i3.sum(dim=2)
        i3_in = i3.sum(dim=1)

        out_f = out_deg / denom
        in_f = in_deg / denom
        tot_f = (out_deg + in_deg) / denom
        bal_f = (in_deg - out_deg) / denom
        l_out_f = link_out / denom
        l_in_f = link_in / denom

        l_out_log = torch.log1p(link_out) / log_denom
        l_in_log = torch.log1p(link_in) / log_denom
        is_min = (in_deg < 0.5).to(dtype=torch.float32)
        is_max = (out_deg < 0.5).to(dtype=torch.float32)

        # Per-graph centered degree fluctuations scaled by sqrt(N) -> O(1) across N
        out_mu = out_f.mean(dim=1, keepdim=True, dtype=torch.float64).to(dtype=torch.float32)
        in_mu = in_f.mean(dim=1, keepdim=True, dtype=torch.float64).to(dtype=torch.float32)
        lo_mu = l_out_f.mean(dim=1, keepdim=True, dtype=torch.float64).to(dtype=torch.float32)
        li_mu = l_in_f.mean(dim=1, keepdim=True, dtype=torch.float64).to(dtype=torch.float32)

        # asinh() stays strictly linear for O(1) degree fluctuations (e.g. bayes_2layer_hetero)
        # while smoothly compressing sqrt(N) macroscopic cone spread across N=128..2560.
        out_z = torch.asinh((out_f - out_mu) * sqrt_n)
        in_z = torch.asinh((in_f - in_mu) * sqrt_n)
        lo_z = torch.asinh((l_out_f - lo_mu) * sqrt_n)
        li_z = torch.asinh((l_in_f - li_mu) * sqrt_n)

        # Non-maximal / non-minimal centered degree fluctuations (isolates bulk & 2-layer dispersion)
        has_out = (out_deg > 0.5).to(dtype=torch.float32)
        has_in = (in_deg > 0.5).to(dtype=torch.float32)
        n_has_out = has_out.sum(dim=1, keepdim=True, dtype=torch.float64).clamp(min=1.0)
        n_has_in = has_in.sum(dim=1, keepdim=True, dtype=torch.float64).clamp(min=1.0)
        out_pos_mu = ((out_f * has_out).sum(dim=1, keepdim=True, dtype=torch.float64) / n_has_out).to(dtype=torch.float32)
        in_pos_mu = ((in_f * has_in).sum(dim=1, keepdim=True, dtype=torch.float64) / n_has_in).to(dtype=torch.float32)
        out_pos_z_raw = has_out * (out_f - out_pos_mu) * sqrt_n
        in_pos_z_raw = has_in * (in_f - in_pos_mu) * sqrt_n
        out_pos_z = torch.asinh(out_pos_z_raw)
        in_pos_z = torch.asinh(in_pos_z_raw)

        two_out_f = two_hop_out / denom2
        two_in_f = two_hop_in / denom2
        mid_f = mid_chains / denom2

        i1_out_log = torch.log1p(i1_out) / log_denom
        i1_in_log = torch.log1p(i1_in) / log_denom
        i2_out_log = torch.log1p(i2_out) / log_denom
        i2_in_log = torch.log1p(i2_in) / log_denom
        i3_out_log = torch.log1p(i3_out) / log_denom
        i3_in_log = torch.log1p(i3_in) / log_denom

        log_n_val = math.log(float(n_pts)) / math.log(2048.0)
        log_n_node = torch.full((bsz, n_pts), log_n_val, dtype=torch.float32, device=A.device)

        node_x = torch.stack(
            (
                out_f,
                in_f,
                tot_f,
                bal_f,
                l_out_f,
                l_in_f,
                l_out_log,
                l_in_log,
                is_min,
                is_max,
                out_z,
                in_z,
                lo_z,
                li_z,
                out_pos_z,
                in_pos_z,
                two_out_f,
                two_in_f,
                mid_f,
                i1_out_log,
                i1_in_log,
                i2_out_log,
                i2_in_log,
                i3_out_log,
                i3_in_log,
                log_n_node,
            ),
            dim=-1,
        )  # [B, N, 26]

        # Strictly N-invariant intensive observables (f2, f3) for PeriodicScalarEncoder [B, 2];
        # N-dependent observables (f_link, dispersion, Fano, log N) stay strictly smooth (ZERO Fourier harmonics!).
        f2 = (2.0 * out_deg.sum(dim=1, dtype=torch.float64) / float(max(n_pts * (n_pts - 1), 1)))
        f_link = (2.0 * link_out.sum(dim=1, dtype=torch.float64) / float(max(n_pts * (n_pts - 1), 1)))
        f3 = (6.0 * mid_chains.sum(dim=1, dtype=torch.float64) / float(max(n_pts * (n_pts - 1) * max(n_pts - 2, 1), 1)))
        # Exact Fano/dispersion moments on non-maximal out-degrees & non-minimal in-degrees
        out_pos_var = ((out_pos_z_raw.to(torch.float64) ** 2) * has_out.to(torch.float64)).sum(dim=1) / n_has_out.squeeze(1)
        in_pos_var = ((in_pos_z_raw.to(torch.float64) ** 2) * has_in.to(torch.float64)).sum(dim=1) / n_has_in.squeeze(1)
        out_pos_std = torch.log1p(torch.sqrt(out_pos_var + 1e-12))
        in_pos_std = torch.log1p(torch.sqrt(in_pos_var + 1e-12))
        # Expected binomial reference variance for f2-matched dispersion excess (log1p-stabilized across N)
        out_pos_p = out_pos_mu.squeeze(1).to(torch.float64).clamp(1e-6, 1.0 - 1e-6)
        in_pos_p = in_pos_mu.squeeze(1).to(torch.float64).clamp(1e-6, 1.0 - 1e-6)
        out_fano = torch.log1p(out_pos_var / (out_pos_p * (1.0 - out_pos_p) + 1e-6))
        in_fano = torch.log1p(in_pos_var / (in_pos_p * (1.0 - in_pos_p) + 1e-6))
        log_n_g = torch.full((bsz,), log_n_val, dtype=torch.float64, device=A.device)

        intensive_moments = torch.stack((f2, f3), dim=-1).to(dtype=torch.float32)  # [B, 2]
        smooth_moments = torch.stack(
            (f_link, out_pos_std, in_pos_std, out_fano, in_fano),
            dim=-1,
        ).to(dtype=torch.float32)  # [B, 5]
        smooth_with_size = torch.cat(
            (smooth_moments, log_n_g.unsqueeze(-1).to(dtype=torch.float32)),
            dim=-1,
        )  # [B, 6]
        raw_moments = torch.cat((intensive_moments, smooth_moments), dim=-1)  # [B, 7]

        return {
            "A": A,
            "AT": AT,
            "A2": A2,
            "A_bool": A_bool,
            "L": L,
            "LT": LT,
            "L_bool": L_bool,
            "out_deg": out_deg,
            "in_deg": in_deg,
            "link_out": link_out,
            "link_in": link_in,
            "two_hop_out": two_hop_out,
            "two_hop_in": two_hop_in,
            "mid_chains": mid_chains,
            "has_out": has_out,
            "has_in": has_in,
            "out_pos_z": out_pos_z,
            "in_pos_z": in_pos_z,
            "node_x": node_x,
            "intensive_moments": intensive_moments,
            "smooth_moments": smooth_moments,
            "smooth_with_size": smooth_with_size,
            "raw_moments": raw_moments,
        }

    class SymmetricMultiStatReadout(nn.Module):
        """Permutation-invariant readout combining attention pooling, mean, std, and quantiles."""

        def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_heads = int(num_heads)
            self.norm = nn.LayerNorm(hidden_dim)
            self.att_logits = nn.Linear(hidden_dim, num_heads)
            self.out_dim = (5 + num_heads) * hidden_dim  # mean, std, q25, q50, q75, + K attn heads

        def forward(self, h: Any) -> Any:
            h_n = self.norm(h)
            n_pts = int(h_n.shape[1])
            # High-precision FP64 reductions over dim=1 guarantee <= 1e-12 permutation drift
            h64 = h_n.to(dtype=torch.float64)
            h_mean = h64.mean(dim=1)
            h_var = ((h64 - h_mean.unsqueeze(1)) ** 2).mean(dim=1)
            h_std = torch.sqrt(h_var + 1e-8)

            # Exact sorted quantiles (strictly permutation-invariant!)
            h_sorted, _ = torch.sort(h_n, dim=1)
            q25_i = int(round(0.25 * (n_pts - 1)))
            q50_i = int(round(0.50 * (n_pts - 1)))
            q75_i = int(round(0.75 * (n_pts - 1)))
            h_q25 = h_sorted[:, q25_i, :]
            h_q50 = h_sorted[:, q50_i, :]
            h_q75 = h_sorted[:, q75_i, :]

            # Multi-head symmetric attention pooling in FP64
            att_scores = self.att_logits(h_n).to(dtype=torch.float64)  # [B, N, K]
            att_w = torch.softmax(att_scores, dim=1)
            h_att = torch.einsum("bnk,bnd->bkd", att_w, h64).reshape(h_n.shape[0], -1)

            return torch.cat(
                (
                    h_mean.to(dtype=h.dtype),
                    h_std.to(dtype=h.dtype),
                    h_q25,
                    h_q50,
                    h_q75,
                    h_att.to(dtype=h.dtype),
                ),
                dim=-1,
            )

    class PeriodicScalarEncoder(nn.Module):
        """Multi-scale shift-equivariant Fourier features for continuous permutation-invariant scalars.

        Eliminates MLP spectral bias on fine ~1e-3 shifts in exact FP64 graph observables
        (such as f2 in bayes_2layer_density or O2 curvature) without hardcoding any threshold.
        """

        def __init__(self, in_dim: int, num_freqs: int = 6) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.num_freqs = int(num_freqs)
            freqs = [2.0 * math.pi * (2.0 ** k) for k in range(num_freqs)]
            self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
            self.out_dim = in_dim * (1 + 2 * num_freqs)

        def forward(self, x: Any) -> Any:
            # Compute phase in FP64 so high frequencies retain <= 1e-12 permutation invariance
            x64 = x.to(dtype=torch.float64)
            f64 = self.freqs.to(dtype=torch.float64)
            angles = x64.unsqueeze(-1) * f64.view(1, 1, -1)  # [B, M, K]
            s = torch.sin(angles).reshape(x.shape[0], -1).to(dtype=x.dtype)
            c = torch.cos(angles).reshape(x.shape[0], -1).to(dtype=x.dtype)
            return torch.cat((x, s, c), dim=-1)

    class MultiTaskOrderHead(nn.Module):
        """Multi-task prediction head with strictly continuous dim_pred and intensive moment skip.

        Only strictly scale-intensive observables (``periodic_dim``) pass through
        ``PeriodicScalarEncoder``; optional ``smooth_scalars`` (such as smooth unencoded
        ``log(N)/log(2048)`` or global motif vectors) bypass Fourier harmonics completely so
        extrapolation to unseen sizes ``N`` never suffers periodic bias aliasing.
        """

        def __init__(
            self,
            in_dim: int,
            moment_dim: int,
            *,
            smooth_dim: int = 0,
            num_freqs: int = 4,
            hidden_dim: int = 256,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.moment_dim = int(moment_dim)
            self.smooth_dim = int(smooth_dim)
            self.moment_enc = PeriodicScalarEncoder(moment_dim, num_freqs=num_freqs)
            m_enc_dim = self.moment_enc.out_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim + m_enc_dim + self.smooth_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
            )
            mid = hidden_dim // 2
            self.spacetime_head = nn.Linear(mid, 1)
            self.dim_head = nn.Linear(mid, 1)
            self.curv_head = nn.Linear(mid, 1)
            # Clean un-LayerNormed linear skip strictly on N-invariant intensive periodic moments (f2, f3)
            self.moment_skip = nn.Linear(m_enc_dim, 3)
            # Initialize continuous dim_pred near midpoint 3.5 of {2, 3, 4, 5}
            nn.init.constant_(self.dim_head.bias, 3.5)
            nn.init.zeros_(self.moment_skip.bias)
            nn.init.normal_(self.moment_skip.weight, mean=0.0, std=0.02)

        def forward(self, pooled: Any, moments: Any, smooth_scalars: Any | None = None) -> dict[str, Any]:
            m_feat = self.moment_enc(moments)
            parts = [pooled, m_feat]
            if self.smooth_dim > 0:
                if smooth_scalars is None:
                    raise OrderModelGuardError("MultiTaskOrderHead expected smooth_scalars when smooth_dim > 0")
                parts.append(smooth_scalars)
            z = self.mlp(torch.cat(parts, dim=-1))
            skip = self.moment_skip(m_feat)
            spacetime_logit = self.spacetime_head(z).squeeze(-1) + skip[:, 0]
            dim_pred = self.dim_head(z).squeeze(-1) + skip[:, 1]
            curv_logit = self.curv_head(z).squeeze(-1) + skip[:, 2]
            return {
                "spacetime_logit": spacetime_logit,
                "dim_pred": dim_pred,
                "curv_logit": curv_logit,
            }

    # -----------------------------------------------------------------------
    # Architecture 1: CausalDualMPNN (Pure-Adjacency Dual-Graph MPNN)
    # -----------------------------------------------------------------------
    class DualCausalMPNNLayer(nn.Module):
        def __init__(self, hidden_dim: int, num_layers: int, dropout: float = 0.05) -> None:
            super().__init__()
            msg_dim = hidden_dim // 2
            self.msg_dim = msg_dim
            self.norm = nn.LayerNorm(hidden_dim)
            self.msg_proj = nn.Linear(hidden_dim, 4 * msg_dim)
            # Concat [self (D), agg_af (D/2), agg_ap (D/2), agg_lf (D/2), agg_lp (D/2), global_mean (D)] = 4*D
            self.upd_fc1 = nn.Linear(4 * hidden_dim, 2 * hidden_dim)
            self.upd_drop = nn.Dropout(dropout)
            self.upd_fc2 = nn.Linear(2 * hidden_dim, hidden_dim)
            nn.init.normal_(self.upd_fc2.weight, mean=0.0, std=0.02 / math.sqrt(max(1, 2 * num_layers)))
            nn.init.zeros_(self.upd_fc2.bias)

        def forward(self, h: Any, A_fut: Any, A_past: Any, L_fut: Any, L_past: Any) -> Any:
            h_n = self.norm(h)
            m_af, m_ap, m_lf, m_lp = self.msg_proj(h_n).chunk(4, dim=-1)
            agg_af = torch.bmm(A_fut, m_af)
            agg_ap = torch.bmm(A_past, m_ap)
            agg_lf = torch.bmm(L_fut, m_lf)
            agg_lp = torch.bmm(L_past, m_lp)
            g_mean = h_n.mean(dim=1, keepdim=True, dtype=torch.float64).to(dtype=h_n.dtype).expand_as(h_n)
            cat = torch.cat((h_n, agg_af, agg_ap, agg_lf, agg_lp, g_mean), dim=-1)
            delta = self.upd_fc2(self.upd_drop(F.gelu(self.upd_fc1(cat))))
            return h + delta

    class CausalDualMPNN(nn.Module):
        """Arch 1: Pure-Adjacency Bidirectional MPNN on Full Causal (A, A^T) and Hasse Links (L, L^T)."""

        arch_name: str = "mpnn"
        arch_group: str = "pure_adjacency"

        def __init__(
            self,
            hidden_dim: int = 192,
            num_layers: int = 4,
            readout_heads: int = 4,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_layers = int(num_layers)
            self.readout_heads = int(readout_heads)
            self.dropout_p = float(dropout)

            self.input_enc = nn.Sequential(
                nn.Linear(26, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.layers = nn.ModuleList(
                [DualCausalMPNNLayer(hidden_dim, num_layers, dropout=dropout) for _ in range(num_layers)]
            )
            self.readout = SymmetricMultiStatReadout(hidden_dim, num_heads=readout_heads)
            self.head = MultiTaskOrderHead(
                self.readout.out_dim, moment_dim=2, smooth_dim=6, hidden_dim=256, dropout=dropout
            )

        def forward(self, adj: Any) -> dict[str, Any]:
            A = _normalize_adj_input(adj)
            base = _compute_base_poset_features(A)

            # Row-normalized message operators keep magnitudes O(1) and FP32 drift minimal
            A_fut = base["A"] / (base["out_deg"].unsqueeze(-1) + 1.0)
            A_past = base["AT"] / (base["in_deg"].unsqueeze(-1) + 1.0)
            L_fut = base["L"] / (base["link_out"].unsqueeze(-1) + 1.0)
            L_past = base["LT"] / (base["link_in"].unsqueeze(-1) + 1.0)

            h = self.input_enc(base["node_x"])
            for layer in self.layers:
                h = layer(h, A_fut, A_past, L_fut, L_past)

            pooled = self.readout(h)
            return self.head(pooled, base["intensive_moments"], base["smooth_with_size"])

    # -----------------------------------------------------------------------
    # Architecture 2: CausalRelationTransformer (Relation-Biased Attention)
    # -----------------------------------------------------------------------
    def _interval_bucket_offset(A2_mat: Any) -> Any:
        """Pure on-device uint8 mapping of interval size I >= 1 to {0..5} (zero H2D copies)."""
        return (
            (A2_mat >= 1.5).to(torch.uint8)
            + (A2_mat >= 2.5).to(torch.uint8)
            + (A2_mat >= 3.5).to(torch.uint8)
            + (A2_mat >= 7.5).to(torch.uint8)
            + (A2_mat >= 31.5).to(torch.uint8)
        )

    def _compute_relation_buckets(A_bool: Any, L_bool: Any, A2: Any) -> Any:
        """Compute strictly equivariant 16-way causal relation & interval-size bucket matrix [B, N, N] uint8.

        Bucket encoding (refining the 6-way causal relation type):
          0: self (i == j)
          1: spacelike (i != j, incomparable)
          2: future_link (L_ij = 1, I_ij = 0)
          3: past_link (L_ji = 1, I_ji = 0)
          4..9: future_nonlink by interval size I_ij in {1, 2, 3, 4..7, 8..31, >=32}
          10..15: past_nonlink by interval size I_ji in {1, 2, 3, 4..7, 8..31, >=32}
        """
        bsz, n_pts, _ = A_bool.shape
        dev = A_bool.device
        rel = torch.ones((bsz, n_pts, n_pts), dtype=torch.uint8, device=dev)  # default 1 = spacelike

        A2_t = A2.transpose(1, 2)
        AT_bool = A_bool.transpose(1, 2)
        LT_bool = L_bool.transpose(1, 2)

        fnl = A_bool & ~L_bool
        pnl = AT_bool & ~LT_bool
        rel = torch.where(fnl, (4 + _interval_bucket_offset(A2)).to(torch.uint8), rel)
        rel = torch.where(pnl, (10 + _interval_bucket_offset(A2_t)).to(torch.uint8), rel)
        rel.masked_fill_(L_bool, 2)
        rel.masked_fill_(LT_bool, 3)
        rel.diagonal(dim1=1, dim2=2).zero_()
        return rel

    class _ZeroAtomicBucketMassReduce(torch.autograd.Function):
        """2-stage split-column bucket-mass reduction + coalesced gather backward (zero hot atomics).

        Splits the key axis ``N`` into disjoint blocks of width ``<= 32`` before scattering into
        per-block histograms ``[B, H, Qc, G, 16]`` and summing over ``G`` in FP64 — cutting CUDA
        atomic contention on the dominant spacelike bucket by ``> 32x`` with zero ``one_hot``
        expansion and zero non-contiguous transpose copies. Saves ONLY the 1-byte ``uint8``
        ``rel_c`` tensor; backward is a single coalesced ``torch.gather``.
        """

        @staticmethod
        def forward(ctx: Any, attn_d: Any, rel_c: Any) -> Any:
            ctx.save_for_backward(rel_c)
            bsz, num_heads, qc_len, n_pts = attn_d.shape
            col_blk = 32
            n_grp = (n_pts + col_blk - 1) // col_blk
            pad = n_grp * col_blk - n_pts
            # Sub-chunk along Q inside forward so ephemeral [B, H, q_sub, G, 16] stays <= 16 MB
            q_step = 256 if qc_len > 256 else qc_len
            parts: list[Any] = []
            for qs in range(0, qc_len, q_step):
                qe = min(qc_len, qs + q_step)
                a_sub = attn_d[:, :, qs:qe, :].contiguous()
                r_sub = rel_c[:, qs:qe, :].to(dtype=torch.long)
                if pad > 0:
                    a_sub = F.pad(a_sub, (0, pad))
                    r_sub = F.pad(r_sub, (0, pad))
                sub_q = qe - qs
                a_g = a_sub.view(bsz, num_heads, sub_q, n_grp, col_blk)
                r_g = r_sub.view(bsz, 1, sub_q, n_grp, col_blk).expand(bsz, num_heads, sub_q, n_grp, col_blk)
                tmp = torch.zeros(
                    (bsz, num_heads, sub_q, n_grp, NUM_RELATION_BUCKETS),
                    dtype=attn_d.dtype,
                    device=attn_d.device,
                )
                tmp.scatter_add_(-1, r_g, a_g)
                parts.append(tmp.sum(dim=-2, dtype=torch.float64).to(dtype=attn_d.dtype))
            return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None]:
            (rel_c,) = ctx.saved_tensors
            bsz, num_heads, qc_len, _ = grad_out.shape
            n_pts = int(rel_c.shape[-1])
            idx = rel_c.to(dtype=torch.long).unsqueeze(1).expand(bsz, num_heads, qc_len, n_pts)
            grad_attn = torch.gather(grad_out.contiguous(), -1, idx)
            return grad_attn, None

    class _ZeroAtomicRelBiasLookup(torch.autograd.Function):
        """Read-only relation bias lookup in forward + 2-stage split-block reduction in backward.

        Eliminates 1M-thread CUDA ``index_put_`` atomic contention on ``rel_bias[1, h]``
        (spacelike pairs) during backward by reducing in disjoint 64-element blocks (<= 8 MB
        ephemeral scratch) and summing blocks in FP64.
        """

        @staticmethod
        def forward(ctx: Any, rel_bias: Any, rel_c: Any) -> Any:
            ctx.save_for_backward(rel_c)
            return rel_bias[rel_c.to(dtype=torch.long)].permute(0, 3, 1, 2).contiguous()

        @staticmethod
        def backward(ctx: Any, grad_bias: Any) -> tuple[Any, None]:
            (rel_c,) = ctx.saved_tensors
            bsz, num_heads, qc_len, n_pts = grad_bias.shape
            total_el = qc_len * n_pts
            blk = 64
            n_blk = (total_el + blk - 1) // blk
            pad = n_blk * blk - total_el
            g_flat = grad_bias.reshape(bsz, num_heads, total_el)
            r_flat = rel_c.reshape(bsz, total_el).to(dtype=torch.long)
            if pad > 0:
                g_flat = F.pad(g_flat, (0, pad))
                r_flat = F.pad(r_flat, (0, pad))
            g_blk = g_flat.view(bsz, num_heads, n_blk, blk)
            r_blk = r_flat.view(bsz, 1, n_blk, blk).expand(bsz, num_heads, n_blk, blk)

            acc = torch.zeros((num_heads, NUM_RELATION_BUCKETS), dtype=torch.float64, device=grad_bias.device)
            s_step = 4096
            for ss in range(0, n_blk, s_step):
                se = min(n_blk, ss + s_step)
                tmp = torch.zeros(
                    (bsz, num_heads, se - ss, NUM_RELATION_BUCKETS),
                    dtype=grad_bias.dtype,
                    device=grad_bias.device,
                )
                tmp.scatter_add_(-1, r_blk[:, :, ss:se, :], g_blk[:, :, ss:se, :])
                acc = acc + tmp.sum(dim=(0, 2), dtype=torch.float64)
            return acc.transpose(0, 1).to(dtype=grad_bias.dtype).contiguous(), None

    class RelationBiasedAttentionLayer(nn.Module):
        """Pre-LN relation-biased MHA with dense-up-to-1024 / chunked-512 execution and split-block reduction."""

        def __init__(
            self,
            hidden_dim: int,
            num_heads: int,
            num_layers: int,
            chunk_size: int = 512,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            if hidden_dim % num_heads != 0:
                raise OrderModelGuardError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
            self.hidden_dim = int(hidden_dim)
            self.num_heads = int(num_heads)
            self.head_dim = hidden_dim // num_heads
            self.scale = 1.0 / math.sqrt(float(self.head_dim))
            self.chunk_size = int(chunk_size)

            self.norm1 = nn.LayerNorm(hidden_dim)
            self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
            self.rel_bias = nn.Parameter(torch.zeros(NUM_RELATION_BUCKETS, num_heads))
            self.rel_val = nn.Parameter(torch.zeros(NUM_RELATION_BUCKETS, num_heads, self.head_dim))
            nn.init.normal_(self.rel_bias, mean=0.0, std=0.1)
            nn.init.normal_(self.rel_val, mean=0.0, std=0.02)

            self.out_proj = nn.Linear(hidden_dim, hidden_dim)
            self.attn_drop = nn.Dropout(dropout)

            self.norm2 = nn.LayerNorm(hidden_dim)
            self.ffn_fc1 = nn.Linear(hidden_dim, 4 * hidden_dim)
            self.ffn_drop = nn.Dropout(dropout)
            self.ffn_fc2 = nn.Linear(4 * hidden_dim, hidden_dim)

            res_std = 0.02 / math.sqrt(max(1, 2 * num_layers))
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(self.out_proj.bias)
            nn.init.normal_(self.ffn_fc2.weight, mean=0.0, std=res_std)
            nn.init.zeros_(self.ffn_fc2.bias)

        def forward(self, h: Any, rel_buckets: Any) -> Any:
            bsz, n_pts, dim = h.shape
            h_n = self.norm1(h)
            qkv = self.qkv(h_n).view(bsz, n_pts, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].permute(0, 2, 1, 3).contiguous()  # [B, H, N, d_h]
            k = qkv[:, :, 1].permute(0, 2, 1, 3).contiguous()
            v = qkv[:, :, 2].permute(0, 2, 1, 3).contiguous()
            k_t = k.transpose(-2, -1)  # [B, H, d_h, N]

            # Transpose edge value table once: [H, 16, d_h]
            e_val = self.rel_val.permute(1, 0, 2).contiguous()
            # Unchunked single-pass up to N=1024; 512-row chunks for N > 1024 (bounds VRAM cleanly at N=2560)
            step = n_pts if n_pts <= 1024 else max(256, min(self.chunk_size, 512))
            chunks_out: list[Any] = []
            for start in range(0, n_pts, step):
                end = min(n_pts, start + step)
                q_c = q[:, :, start:end, :]  # [B, H, Qc, d_h]
                rel_c = rel_buckets[:, start:end, :].contiguous()  # [B, Qc, N] uint8
                # Pairwise attention logits + split-block relation/interval structural bias
                logits = torch.matmul(q_c, k_t) * self.scale  # [B, H, Qc, N]
                bias_c = _ZeroAtomicRelBiasLookup.apply(self.rel_bias, rel_c)  # [B, H, Qc, N]
                attn = torch.softmax(logits + bias_c, dim=-1)
                attn_d = self.attn_drop(attn)

                # Standard node value aggregation
                out_c = torch.matmul(attn_d, v)  # [B, H, Qc, d_h]

                # Exact split-block edge-conditioned value aggregation (zero hot atomics)
                bucket_mass = _ZeroAtomicBucketMassReduce.apply(attn_d, rel_c)  # [B, H, Qc, 16]
                edge_out_c = torch.matmul(bucket_mass, e_val.unsqueeze(0))  # [B, H, Qc, d_h]
                chunks_out.append(out_c + edge_out_c)

            attn_out = torch.cat(chunks_out, dim=2) if len(chunks_out) > 1 else chunks_out[0]
            attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(bsz, n_pts, dim)
            h = h + self.out_proj(attn_out)
            h = h + self.ffn_fc2(self.ffn_drop(F.gelu(self.ffn_fc1(self.norm2(h)))))
            return h

    class SetAttentionReadout(nn.Module):
        """Permutation-invariant Pooling by Multihead Attention (PMA) + mean/std/median readout."""

        def __init__(self, hidden_dim: int, num_heads: int = 8, num_seeds: int = 4) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_heads = int(num_heads)
            self.head_dim = hidden_dim // num_heads
            self.num_seeds = int(num_seeds)
            self.scale = 1.0 / math.sqrt(float(self.head_dim))

            self.norm_h = nn.LayerNorm(hidden_dim)
            self.seed_queries = nn.Parameter(torch.randn(1, num_seeds, hidden_dim) * 0.02)
            self.q_proj = nn.Linear(hidden_dim, hidden_dim)
            self.kv_proj = nn.Linear(hidden_dim, 2 * hidden_dim)
            self.o_proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm_s = nn.LayerNorm(hidden_dim)
            self.s_ffn = nn.Sequential(
                nn.Linear(hidden_dim, 2 * hidden_dim),
                nn.GELU(),
                nn.Linear(2 * hidden_dim, hidden_dim),
            )
            self.out_dim = (num_seeds + 3) * hidden_dim  # K PMA seeds + mean + std + median

        def forward(self, h: Any) -> Any:
            bsz, n_pts, dim = h.shape
            h_n = self.norm_h(h)

            # Multi-head cross-attention from K learned seed queries to N unordered vertices (FP64 reduction)
            seeds = self.seed_queries.expand(bsz, -1, -1)
            q = self.q_proj(seeds).view(bsz, self.num_seeds, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = self.kv_proj(h_n).view(bsz, n_pts, 2, self.num_heads, self.head_dim)
            k = kv[:, :, 0].permute(0, 2, 1, 3)
            v = kv[:, :, 1].permute(0, 2, 1, 3)

            logits = torch.matmul(q.to(torch.float64), k.to(torch.float64).transpose(-2, -1)) * self.scale
            attn = torch.softmax(logits, dim=-1)
            pma = torch.matmul(attn, v.to(torch.float64)).to(dtype=h.dtype)
            pma = pma.permute(0, 2, 1, 3).contiguous().view(bsz, self.num_seeds, dim)
            pma = seeds + self.o_proj(pma)
            pma = pma + self.s_ffn(self.norm_s(pma))

            h64 = h_n.to(dtype=torch.float64)
            h_mean = h64.mean(dim=1)
            h_std = torch.sqrt(((h64 - h_mean.unsqueeze(1)) ** 2).mean(dim=1) + 1e-8)
            h_sorted, _ = torch.sort(h_n, dim=1)
            h_med = h_sorted[:, n_pts // 2, :]

            return torch.cat(
                (pma.reshape(bsz, -1), h_mean.to(dtype=h.dtype), h_std.to(dtype=h.dtype), h_med),
                dim=-1,
            )

    class CausalRelationTransformer(nn.Module):
        """Arch 2: Pure-Adjacency Relation-Biased Graph Attention Transformer (zero pos encoding)."""

        arch_name: str = "transformer"
        arch_group: str = "pure_adjacency"

        def __init__(
            self,
            hidden_dim: int = 192,
            num_heads: int = 8,
            num_layers: int = 4,
            pma_seeds: int = 4,
            chunk_size: int = 512,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_heads = int(num_heads)
            self.num_layers = int(num_layers)
            self.pma_seeds = int(pma_seeds)
            self.chunk_size = int(chunk_size)
            self.dropout_p = float(dropout)

            self.input_enc = nn.Sequential(
                nn.Linear(26, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.layers = nn.ModuleList(
                [
                    RelationBiasedAttentionLayer(
                        hidden_dim,
                        num_heads,
                        num_layers,
                        chunk_size=chunk_size,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.readout = SetAttentionReadout(hidden_dim, num_heads=num_heads, num_seeds=pma_seeds)
            self.head = MultiTaskOrderHead(
                self.readout.out_dim, moment_dim=2, smooth_dim=6, hidden_dim=256, dropout=dropout
            )

        def forward(self, adj: Any) -> dict[str, Any]:
            A = _normalize_adj_input(adj)
            base = _compute_base_poset_features(A)
            rel_buckets = _compute_relation_buckets(base["A_bool"], base["L_bool"], base["A2"])

            h = self.input_enc(base["node_x"])
            for layer in self.layers:
                h = layer(h, rel_buckets)

            pooled = self.readout(h)
            return self.head(pooled, base["intensive_moments"], base["smooth_with_size"])

    # -----------------------------------------------------------------------
    # Architecture 3: MotifDeepSetNet (Pattern-Count & Local Subgraph Profile)
    # -----------------------------------------------------------------------
    def _compute_gpu_motif_and_interval_profiles(base: dict[str, Any]) -> tuple[Any, Any]:
        """Extract exact per-node interval histograms + global 3-/4-/5-element motifs on GPU."""
        A = base["A"]
        AT = base["AT"]
        A2 = base["A2"]
        A_bool = base["A_bool"]
        L = base["L"]
        bsz, n_pts, _ = A.shape
        dev = A.device
        denom = float(max(n_pts - 1, 1))
        log_denom = math.log1p(denom)
        nf = float(n_pts)

        # 8 Alexandrov interval-size buckets for A_ij == 1:
        # k=0 (link), 1, 2, 3, 4, 5..8, 9..20, >=21
        b0 = base["L_bool"]
        b1 = A_bool & (A2 > 0.5) & (A2 < 1.5)
        b2 = A_bool & (A2 >= 1.5) & (A2 < 2.5)
        b3 = A_bool & (A2 >= 2.5) & (A2 < 3.5)
        b4 = A_bool & (A2 >= 3.5) & (A2 < 4.5)
        b5 = A_bool & (A2 >= 4.5) & (A2 < 8.5)
        b6 = A_bool & (A2 >= 8.5) & (A2 < 20.5)
        b7 = A_bool & (A2 >= 20.5)
        buckets = (b0, b1, b2, b3, b4, b5, b6, b7)

        node_hist_feats: list[Any] = []
        glob_int_counts: list[Any] = []
        for bm in buckets:
            bf = bm.to(dtype=torch.float32)
            out_b = bf.sum(dim=2)
            in_b = bf.sum(dim=1)
            node_hist_feats.append(torch.log1p(out_b) / log_denom)
            node_hist_feats.append(torch.log1p(in_b) / log_denom)
            glob_int_counts.append(bf.sum(dim=(1, 2), dtype=torch.float64))  # [B]

        # Exact per-node 3-element & 4-element local motif incidences (strictly transitive poset identities)
        out_deg = base["out_deg"].to(dtype=torch.float64)
        in_deg = base["in_deg"].to(dtype=torch.float64)
        link_out = base["link_out"].to(dtype=torch.float64)
        link_in = base["link_in"].to(dtype=torch.float64)
        c3_bot = base["two_hop_out"].to(dtype=torch.float64)  # 3-chains starting at i
        c3_top = base["two_hop_in"].to(dtype=torch.float64)   # 3-chains ending at i
        c3_mid = base["mid_chains"].to(dtype=torch.float64)   # 3-chains centered at i

        # Exact V-forks (i < j, i < k, j || k) and inverted-V Lambda-forks (j < i, k < i, j || k)
        v_out = (0.5 * out_deg * (out_deg - 1.0) - c3_bot).clamp(min=0.0)
        lam_in = (0.5 * in_deg * (in_deg - 1.0) - c3_top).clamp(min=0.0)
        lv_out = (0.5 * link_out * (link_out - 1.0)).clamp(min=0.0)
        lv_in = (0.5 * link_in * (link_in - 1.0)).clamp(min=0.0)

        # Exact 4-chain & 5-chain per-node incidences
        # c4_pos2(i) = in(i) * c3_bot(i); c4_pos3(i) = out(i) * c3_top(i); c5_mid(i) = c3_top(i) * c3_bot(i)
        c4_pos2 = in_deg * c3_bot
        c4_pos3 = out_deg * c3_top
        c5_mid = c3_top * c3_bot

        d2 = float(max((n_pts - 1) * max(n_pts - 2, 1), 1))
        d3 = float(max((n_pts - 1) * max(n_pts - 2, 1) * max(n_pts - 3, 1), 1))
        d4 = float(max((n_pts - 1) * max(n_pts - 2, 1) * max(n_pts - 3, 1) * max(n_pts - 4, 1), 1))

        extra_node = torch.stack(
            (
                *node_hist_feats,  # 16
                (v_out / d2).to(dtype=torch.float32),
                (lam_in / d2).to(dtype=torch.float32),
                (torch.log1p(lv_out) / (2.0 * log_denom)).to(dtype=torch.float32),
                (torch.log1p(lv_in) / (2.0 * log_denom)).to(dtype=torch.float32),
                (c4_pos2 / d3).to(dtype=torch.float32),
                (c4_pos3 / d3).to(dtype=torch.float32),
                (c5_mid / d4).to(dtype=torch.float32),
            ),
            dim=-1,
        )  # [B, N, 23]
        node_motif_x = torch.cat((base["node_x"], extra_node), dim=-1)  # [B, N, 49]

        # Global exact 3-element poset counts (all 5 non-isomorphic 3-posets!)
        comb2 = max(1.0, 0.5 * nf * (nf - 1.0))
        comb3 = max(1.0, nf * (nf - 1.0) * (nf - 2.0) / 6.0)
        comb4 = max(1.0, nf * (nf - 1.0) * (nf - 2.0) * (nf - 3.0) / 24.0)
        comb5 = max(1.0, nf * (nf - 1.0) * (nf - 2.0) * (nf - 3.0) * (nf - 4.0) / 120.0)

        c2_tot = out_deg.sum(dim=1)
        c3_tot = c3_mid.sum(dim=1)
        v3_tot = v_out.sum(dim=1)
        l3_tot = lam_in.sum(dim=1)
        e3_iso = (c2_tot * max(0.0, nf - 2.0) - 3.0 * c3_tot - 2.0 * v3_tot - 2.0 * l3_tot).clamp(min=0.0)
        a3_tot = (comb3 - c3_tot - v3_tot - l3_tot - e3_iso).clamp(min=0.0)

        # Global exact 4-element & 5-element motifs via fast batched GPU matmuls
        c4_tot = c4_pos2.sum(dim=1)
        c5_tot = c5_mid.sum(dim=1)

        # Common future C_fut = A @ A^T and common past C_past = A^T @ A
        C_fut = torch.bmm(A, AT)
        C_past = torch.bmm(AT, A)
        eye = torch.eye(n_pts, dtype=torch.float32, device=dev).unsqueeze(0)
        S = (1.0 - A - AT - eye).clamp(min=0.0)  # symmetric spacelike incomparability matrix

        # Scale by 1/N before multiplying to avoid FP32 overflow at N=2560, reduce in FP64
        cf_s = C_fut / nf
        cp_s = C_past / nf
        diamond4 = 0.5 * (S * cf_s * cp_s).sum(dim=(1, 2), dtype=torch.float64) * (nf * nf) / comb4
        crown_y_fut = (
            0.25 * (S * cf_s * ((C_fut - 1.0).clamp(min=0.0) / nf)).sum(dim=(1, 2), dtype=torch.float64) * (nf * nf) / comb4
        )
        crown_y_past = (
            0.25 * (S * cp_s * ((C_past - 1.0).clamp(min=0.0) / nf)).sum(dim=(1, 2), dtype=torch.float64) * (nf * nf) / comb4
        )
        claw_out = (link_out * (link_out - 1.0) * (link_out - 2.0) / 6.0).clamp(min=0.0).sum(dim=1) / comb4
        claw_in = (link_in * (link_in - 1.0) * (link_in - 2.0) / 6.0).clamp(min=0.0).sum(dim=1) / comb4
        # Hasse-link 4-element zigzag (N-fence + link K_{2,2}) density
        lo_m1 = (base["link_out"] - 1.0).clamp(min=0.0) / nf
        li_m1 = (base["link_in"] - 1.0).clamp(min=0.0) / nf
        link_zigzag = (L * lo_m1.unsqueeze(2) * li_m1.unsqueeze(1)).sum(dim=(1, 2), dtype=torch.float64) * (nf * nf) / comb4

        # Interval abundances normalized both by comb(N, 2) and as fraction of comparable pairs C2
        c2_safe = c2_tot.clamp(min=1.0)
        int_pair_fracs = [cnt / comb2 for cnt in glob_int_counts]          # 8
        int_rel_fracs = [cnt / c2_safe for cnt in glob_int_counts]         # 8

        # Signed Benincasa-Dowker discrete action densities (2D & 4D linear combinations of N_0..N_3)
        n0, n1, n2, n3 = glob_int_counts[0], glob_int_counts[1], glob_int_counts[2], glob_int_counts[3]
        bd2_density = (nf - 2.0 * n0 + 4.0 * n1 - 2.0 * n2) / nf
        bd4_density = (nf - n0 + 9.0 * n1 - 16.0 * n2 + 8.0 * n3) / nf
        # Signed log compression keeps BD action well-scaled across all N
        bd2_slog = torch.sign(bd2_density) * torch.log1p(torch.abs(bd2_density))
        bd4_slog = torch.sign(bd4_density) * torch.log1p(torch.abs(bd4_density))

        # Higher degree moments (mean, std, skew, excess-kurtosis) for out_deg, in_deg, link_out, link_in
        def _deg_moments(d_vec: Any) -> tuple[Any, Any, Any, Any]:
            x = d_vec / max(1.0, nf - 1.0)
            mu = x.mean(dim=1)
            xc = x - mu.unsqueeze(1)
            var = (xc * xc).mean(dim=1)
            sd = torch.sqrt(var + 1e-12)
            skew = ((xc ** 3).mean(dim=1)) / (sd ** 3 + 1e-9)
            kurt = ((xc ** 4).mean(dim=1)) / (var * var + 1e-12) - 3.0
            return mu, sd, skew.clamp(-10.0, 10.0), kurt.clamp(-10.0, 20.0)

        out_m = _deg_moments(out_deg)
        in_m = _deg_moments(in_deg)
        lo_m = _deg_moments(link_out)
        li_m = _deg_moments(link_in)

        min_frac = (in_deg < 0.5).to(dtype=torch.float64).mean(dim=1)
        max_frac = (out_deg < 0.5).to(dtype=torch.float64).mean(dim=1)

        glob_core = torch.stack(
            (
                c2_tot / comb2,
                c3_tot / comb3,
                v3_tot / comb3,
                l3_tot / comb3,
                e3_iso / comb3,
                a3_tot / comb3,
                c4_tot / comb4,
                c5_tot / comb5,
                diamond4,
                crown_y_fut,
                crown_y_past,
                claw_out,
                claw_in,
                link_zigzag,
                *int_pair_fracs,
                *int_rel_fracs,
                bd2_slog,
                bd4_slog,
                *out_m,
                *in_m,
                *lo_m,
                *li_m,
                min_frac,
                max_frac,
            ),
            dim=-1,
        ).to(dtype=torch.float32)  # [B, 50]
        global_motif_x = torch.cat((glob_core, base["raw_moments"]), dim=-1)  # [B, 57] (zero raw size!)
        return node_motif_x, global_motif_x, glob_core

    class ResidualLNBlock(nn.Module):
        def __init__(self, dim: int, hidden_mult: int = 2, num_blocks: int = 3, dropout: float = 0.05) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * hidden_mult)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(dim * hidden_mult, dim)
            nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02 / math.sqrt(max(1, 2 * num_blocks)))
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: Any) -> Any:
            return x + self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))

    class MotifDeepSetNet(nn.Module):
        """Arch 3: GPU Pattern-Count & Local Subgraph-Profile DeepSets + Residual MLP (<= 2M params)."""

        arch_name: str = "motif"
        arch_group: str = "motif_profile"

        def __init__(
            self,
            hidden_dim: int = 192,
            num_node_layers: int = 3,
            num_global_layers: int = 3,
            readout_heads: int = 4,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_node_layers = int(num_node_layers)
            self.num_global_layers = int(num_global_layers)
            self.readout_heads = int(readout_heads)
            self.dropout_p = float(dropout)

            self.node_in = nn.Sequential(
                nn.Linear(49, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.node_blocks = nn.ModuleList(
                [ResidualLNBlock(hidden_dim, hidden_mult=2, num_blocks=num_node_layers, dropout=dropout) for _ in range(num_node_layers)]
            )
            self.readout = SymmetricMultiStatReadout(hidden_dim, num_heads=readout_heads)
            self.readout_proj = nn.Sequential(
                nn.Linear(self.readout.out_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.global_enc = nn.Sequential(
                nn.Linear(57, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            fused_dim = 2 * hidden_dim
            self.fused_proj = nn.Sequential(
                nn.Linear(fused_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
            self.global_blocks = nn.ModuleList(
                [ResidualLNBlock(256, hidden_mult=2, num_blocks=num_global_layers, dropout=dropout) for _ in range(num_global_layers)]
            )
            # Only the 2 strictly N-invariant observables (f2, f3) enter PeriodicScalarEncoder;
            # the 55 smooth motif + dispersion features bypass Fourier harmonics and raw size bias!
            self.head = MultiTaskOrderHead(256, moment_dim=2, smooth_dim=55, hidden_dim=192, dropout=dropout)

        def forward(self, adj: Any) -> dict[str, Any]:
            A = _normalize_adj_input(adj)
            base = _compute_base_poset_features(A)
            node_x, global_x, glob_core = _compute_gpu_motif_and_interval_profiles(base)

            h = self.node_in(node_x)
            for blk in self.node_blocks:
                h = blk(h)

            pooled = self.readout_proj(self.readout(h))
            g_emb = self.global_enc(global_x)
            fused = self.fused_proj(torch.cat((pooled, g_emb), dim=-1))
            for blk in self.global_blocks:
                fused = blk(fused)

            smooth_x = torch.cat((glob_core, base["smooth_moments"]), dim=-1)  # [B, 55]
            return self.head(fused, base["intensive_moments"], smooth_x)

    return CausalDualMPNN, CausalRelationTransformer, MotifDeepSetNet


def build_order_model(
    arch: str,
    *,
    max_params: int = MAX_PARAM_BUDGET,
    **kwargs: Any,
) -> Any:
    """Instantiate one of the three ORDER-3 neural architectures and enforce BatchNorm + param guards."""
    key = str(arch).strip().lower()
    CausalDualMPNN, CausalRelationTransformer, MotifDeepSetNet = get_model_classes()
    if key in ("mpnn", "causal_dual_mpnn", "causaldualmpnn"):
        model = CausalDualMPNN(**kwargs)
    elif key in ("transformer", "causal_relation_transformer", "causalrelationtransformer"):
        model = CausalRelationTransformer(**kwargs)
    elif key in ("motif", "motif_deepset_net", "motifdeepsetnet"):
        model = MotifDeepSetNet(**kwargs)
    else:
        raise OrderModelGuardError(f"Unknown architecture {arch!r}; expected one of {SUPPORTED_ARCHS}")

    assert_no_batchnorm(model)
    assert_param_budget(model, max_params=max_params)
    return model


# ---------------------------------------------------------------------------
# On-The-Fly Task Batch Generators (Strict Trap-2 Shuffling via order-1a)
# ---------------------------------------------------------------------------
def _resolve_device(device: str | None = None) -> Any:
    import torch

    if device is not None and str(device).strip():
        return torch.device(str(device).strip())
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _generate_task_batch(
    task: str,
    n_pts: int,
    batch_size: int,
    split: str,
    step_seed: int,
    device: Any,
    *,
    verify_poset: bool = False,
    bayes_p0: float = 0.40,
    bayes_p1: float | None = None,
    bayes_target_z: float = 2.0,
    bayes_p_bar: float = 0.40,
    bayes_delta: float | None = None,
    bayes_snr_scale: float = 16.0,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Generate a single on-the-fly balanced batch of uniformly vertex-permuted strict posets."""
    import torch

    t_key = str(task).strip().lower()
    bsz = max(2, int(batch_size))
    if bsz % 2 != 0 and t_key in ("spacetime", "curvature_o2", "bayes_density", "bayes_hetero"):
        bsz += 1
    half = bsz // 2
    adjs: list[Any] = []
    targets: list[float] = []
    metas: list[dict[str, Any]] = []

    if t_key == "spacetime":
        for inp, info in worlds.iter_balanced_training_batch(
            n_pts,
            half,
            split,
            step_seed,
            matched=True,
            backend="torch",
            verify_poset=verify_poset,
        ):
            adjs.append(inp.adj.to(device=device, dtype=torch.uint8))
            targets.append(float(info["label"]))
            metas.append(info)
    elif t_key == "dim":
        sched_rng = random.Random(int(step_seed))
        sp_fams = ("flat", "ds", "ads")
        for idx in range(bsz):
            sp_fam = sp_fams[sched_rng.randrange(len(sp_fams))]
            dim = worlds.TRAIN_DIMS[idx % len(worlds.TRAIN_DIMS)]
            region = worlds.TRAIN_REGIONS[sched_rng.randrange(len(worlds.TRAIN_REGIONS))]
            aspect = (
                worlds.SLAB_ASPECT_CHOICES[sched_rng.randrange(len(worlds.SLAB_ASPECT_CHOICES))]
                if region == "slab"
                else worlds.DEFAULT_SLAB_ASPECT
            )
            curv = 0.0
            if sp_fam == "ds":
                curv = worlds.DS_H_TAU_GRID[sched_rng.randrange(len(worlds.DS_H_TAU_GRID))]
            elif sp_fam == "ads":
                curv = worlds.ADS_CHI_GRID[sched_rng.randrange(len(worlds.ADS_CHI_GRID))]
            s_seed = worlds.derive_world_seed(
                sp_fam, n_pts, split, idx, dim=dim, region=region, extra=f"dim_s{step_seed}_c{curv}_a{aspect}"
            )
            sample = worlds.generate_spacetime_order(
                sp_fam,
                n_pts,
                dim,
                region,
                s_seed,
                curvature=curv,
                aspect=aspect,
                backend="torch",
                verify_poset=verify_poset,
            )
            p_seed = worlds.derive_world_seed("perm_dim", n_pts, split, idx, extra=f"s{step_seed}")
            inp = worlds.to_model_input(sample, p_seed, output_backend="torch", verify_poset=False)
            adjs.append(inp.adj.to(device=device, dtype=torch.uint8))
            targets.append(float(sample.dim))
            metas.append(
                {
                    "family": sample.family,
                    "dim": int(sample.dim),
                    "region": sample.region,
                    "curvature": sample.curvature,
                    "f2": float(sample.f2),
                    "d_mm": float(worlds.invert_myrheim_meyer_dim(sample.f2)),
                }
            )
    elif t_key == "curvature_o2":
        for idx in range(half):
            # Class 0: equal-volume flat 4D diamond matched to H*tau = 1.00
            fl_seed = worlds.derive_world_seed("o2_flat", n_pts, split, idx, dim=4, region="double_cone", extra=f"s{step_seed}")
            s_fl = worlds.generate_spacetime_order(
                "flat",
                n_pts,
                4,
                "double_cone",
                fl_seed,
                curvature=0.0,
                matched_flat_to_ds_h_tau=1.0,
                backend="torch",
                verify_poset=verify_poset,
            )
            fl_perm = worlds.derive_world_seed("perm_o2_flat", n_pts, split, idx, extra=f"s{step_seed}")
            inp_fl = worlds.to_model_input(s_fl, fl_perm, output_backend="torch", verify_poset=False)
            adjs.append(inp_fl.adj.to(device=device, dtype=torch.uint8))
            targets.append(0.0)
            metas.append({"label": 0, "family": "flat", "h_tau": 0.0, "f2": float(s_fl.f2)})

            # Class 1: curved 4D de Sitter diamond at H*tau = 1.00
            ds_seed = worlds.derive_world_seed("o2_ds", n_pts, split, idx, dim=4, region="double_cone", extra=f"s{step_seed}")
            s_ds = worlds.generate_spacetime_order(
                "ds",
                n_pts,
                4,
                "double_cone",
                ds_seed,
                curvature=1.0,
                backend="torch",
                verify_poset=verify_poset,
            )
            ds_perm = worlds.derive_world_seed("perm_o2_ds", n_pts, split, idx, extra=f"s{step_seed}")
            inp_ds = worlds.to_model_input(s_ds, ds_perm, output_backend="torch", verify_poset=False)
            adjs.append(inp_ds.adj.to(device=device, dtype=torch.uint8))
            targets.append(1.0)
            metas.append({"label": 1, "family": "ds", "h_tau": 1.0, "f2": float(s_ds.f2)})
    elif t_key == "bayes_density":
        for idx in range(bsz):
            y = idx % 2
            s_seed = worlds.derive_world_seed("bayes_density", n_pts, split, idx, extra=f"s{step_seed}_y{y}")
            p_seed = worlds.derive_world_seed("perm_bd", n_pts, split, idx, extra=f"s{step_seed}_y{y}")
            inp, metrics = worlds.generate_bayes_2layer_density_sample(
                n_pts,
                y,
                s_seed,
                p0=bayes_p0,
                p1=bayes_p1,
                target_z=bayes_target_z,
                shuffle_rng=p_seed,
                backend="torch",
            )
            adjs.append(inp.adj.to(device=device, dtype=torch.uint8))
            targets.append(float(y))
            metas.append({"task_label": int(y), **metrics})
    elif t_key == "bayes_hetero":
        for idx in range(bsz):
            y = idx % 2
            s_seed = worlds.derive_world_seed("bayes_hetero", n_pts, split, idx, extra=f"s{step_seed}_y{y}")
            p_seed = worlds.derive_world_seed("perm_bh", n_pts, split, idx, extra=f"s{step_seed}_y{y}")
            inp, info = worlds.generate_bayes_2layer_hetero_sample(
                n_pts,
                y,
                s_seed,
                p_bar=bayes_p_bar,
                delta=bayes_delta,
                snr_scale=bayes_snr_scale,
                shuffle_rng=p_seed,
                backend="torch",
            )
            # Mandatory: read supervised binary label from int(info["task_label"])!
            task_y = int(info["task_label"])
            adjs.append(inp.adj.to(device=device, dtype=torch.uint8))
            targets.append(float(task_y))
            metas.append(info)
    else:
        raise OrderModelGuardError(f"Unsupported task {task!r}; expected one of {SUPPORTED_TASKS}")

    adj_batch = torch.stack(adjs, dim=0)
    y_batch = torch.tensor(targets, dtype=torch.float32, device=device)
    return adj_batch, y_batch, metas


def _task_output_key(task: str) -> str:
    t_key = str(task).strip().lower()
    if t_key == "dim":
        return "dim_pred"
    if t_key == "curvature_o2":
        return "curv_logit"
    return "spacetime_logit"


def _compute_task_loss(task: str, outputs: dict[str, Any], targets: Any) -> Any:
    import torch.nn.functional as F

    t_key = str(task).strip().lower()
    if t_key == "dim":
        # Strictly continuous regression (Smooth L1 / Huber loss; zero discrete rounding)
        return F.smooth_l1_loss(outputs["dim_pred"], targets, beta=0.25)
    key = _task_output_key(t_key)
    return F.binary_cross_entropy_with_logits(outputs[key], targets)


# ---------------------------------------------------------------------------
# Checkpoint Save / Load & Resumable Training Loop
# ---------------------------------------------------------------------------
def _set_all_seeds(seed: int) -> None:
    import torch

    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def save_order_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    step: int,
    total_steps: int,
    arch: str,
    task: str,
    sizes: Sequence[int],
    batch_size: int,
    seed: int,
    model_kwargs: dict[str, Any],
    train_loss_hist: Sequence[dict[str, Any]],
    val_metrics: Sequence[dict[str, Any]],
    best_val_metric: float | None,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    """Atomically save a resumable training checkpoint and return its SHA-256 hex digest."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    total_params, trainable_params = count_model_parameters(model)
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    payload: dict[str, Any] = {
        "schema": SCHEMA_R8_ORDER_CKPT,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "arch": str(arch),
        "arch_class": ARCH_CLASS_NAMES.get(str(arch), type(model).__name__),
        "arch_group": ARCH_GROUPS.get(str(arch), "unknown"),
        "task": str(task),
        "model_kwargs": dict(model_kwargs),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "step": int(step),
        "total_steps": int(total_steps),
        "sizes": [int(s) for s in sizes],
        "batch_size": int(batch_size),
        "seed": int(seed),
        "param_count": int(total_params),
        "trainable_param_count": int(trainable_params),
        "commit_sha": _detect_git_commit_sha(),
        "rng_state": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": cuda_rng,
        },
        "train_loss_hist": list(train_loss_hist),
        "val_metrics": list(val_metrics),
        "best_val_metric": best_val_metric,
        "saved_at_utc": _utc_now_iso(),
    }
    if extra_meta:
        payload["extra_meta"] = dict(extra_meta)

    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return compute_model_artifact_sha256(p)


def load_order_checkpoint(
    path: str | Path,
    *,
    device: str | None = None,
    restore_rng: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load a checkpoint, rebuild the architecture, enforce BatchNorm & param guards, and return ``(model, ckpt)``."""
    import torch

    p = Path(path)
    if not p.is_file():
        raise OrderModelGuardError(f"Checkpoint file not found: {p}")
    dev = _resolve_device(device)
    # Checkpoints contain Python RNG tuples and state dicts written by save_order_checkpoint
    ckpt = torch.load(str(p), map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt or "arch" not in ckpt:
        raise OrderModelGuardError(f"Malformed checkpoint at {p}")

    model_kwargs = dict(ckpt.get("model_kwargs") or {})
    model = build_order_model(str(ckpt["arch"]), **model_kwargs).to(device=dev)
    model.load_state_dict(ckpt["model_state"])
    assert_no_batchnorm(model)
    assert_param_budget(model, max_params=MAX_PARAM_BUDGET)

    if restore_rng and isinstance(ckpt.get("rng_state"), dict):
        rs = ckpt["rng_state"]
        if rs.get("python") is not None:
            random.setstate(rs["python"])
        if rs.get("torch_cpu") is not None:
            cpu_state = rs["torch_cpu"]
            if hasattr(cpu_state, "cpu"):
                cpu_state = cpu_state.cpu().to(dtype=torch.uint8)
            torch.set_rng_state(cpu_state)
        if rs.get("torch_cuda") is not None and torch.cuda.is_available():
            try:
                cuda_states = [s.cpu().to(dtype=torch.uint8) for s in rs["torch_cuda"]]
                if len(cuda_states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass
    return model, ckpt


def evaluate_model_on_task(
    model: Any,
    task: str,
    n_pts: int,
    n_samples: int,
    *,
    split: str = "val",
    base_seed: int = 200001,
    batch_size: int = 16,
    device: Any = None,
    cached_batches: Sequence[tuple[Any, Any, list[dict[str, Any]]]] | None = None,
    bayes_p0: float = 0.40,
    bayes_p1: float | None = None,
    bayes_target_z: float = 2.0,
    bayes_p_bar: float = 0.40,
    bayes_delta: float | None = None,
    bayes_snr_scale: float = 16.0,
) -> dict[str, Any]:
    """Evaluate a model on a held-out split without gradient tracking (zero batch leakage)."""
    import torch

    dev = device if device is not None else _resolve_device()
    t_key = str(task).strip().lower()
    out_key = _task_output_key(t_key)
    was_training = bool(model.training)
    model.eval()

    preds_raw: list[float] = []
    targets_raw: list[float] = []
    metas_all: list[dict[str, Any]] = []
    losses: list[float] = []

    try:
        with torch.no_grad():
            if cached_batches is not None:
                batch_iter: Iterator[tuple[Any, Any, list[dict[str, Any]]]] = iter(cached_batches)
            else:
                def _gen() -> Iterator[tuple[Any, Any, list[dict[str, Any]]]]:
                    remaining = int(n_samples)
                    b_idx = 0
                    while remaining > 0:
                        cur_b = min(int(batch_size), remaining)
                        if cur_b == 1 and t_key in ("spacetime", "curvature_o2", "bayes_density", "bayes_hetero"):
                            cur_b = 2
                        adj_b, y_b, meta_b = _generate_task_batch(
                            t_key,
                            n_pts,
                            cur_b,
                            split,
                            int(base_seed) + b_idx,
                            dev,
                            verify_poset=False,
                            bayes_p0=bayes_p0,
                            bayes_p1=bayes_p1,
                            bayes_target_z=bayes_target_z,
                            bayes_p_bar=bayes_p_bar,
                            bayes_delta=bayes_delta,
                            bayes_snr_scale=bayes_snr_scale,
                        )
                        yield adj_b, y_b, meta_b
                        remaining -= int(y_b.shape[0])
                        b_idx += 1

                batch_iter = _gen()

            for adj_b, y_b, meta_b in batch_iter:
                adj_b = adj_b.to(device=dev)
                y_b = y_b.to(device=dev)
                out = model(adj_b)
                loss = _compute_task_loss(t_key, out, y_b)
                losses.append(float(loss.item()))
                preds_raw.extend(float(v) for v in out[out_key].detach().cpu().tolist())
                targets_raw.extend(float(v) for v in y_b.detach().cpu().tolist())
                metas_all.extend(meta_b)
    finally:
        if was_training:
            model.train(True)

    mean_loss = sum(losses) / float(max(1, len(losses)))
    n_eval = len(targets_raw)
    if t_key == "dim":
        abs_errs = [abs(p - y) for p, y in zip(preds_raw, targets_raw)]
        mae = sum(abs_errs) / float(max(1, n_eval))
        mm_raw_errs = [abs(float(m.get("d_mm", 3.5)) - y) for m, y in zip(metas_all, targets_raw)]
        mm_clamp_errs = [
            abs(max(2.0, min(5.0, float(m.get("d_mm", 3.5)))) - y) for m, y in zip(metas_all, targets_raw)
        ]
        mae_mm_raw = sum(mm_raw_errs) / float(max(1, n_eval))
        mae_mm_clamped = sum(mm_clamp_errs) / float(max(1, n_eval))
        return {
            "task": t_key,
            "n_elements": int(n_pts),
            "n_eval": n_eval,
            "loss": mean_loss,
            "mae": mae,
            "mae_mm_raw": mae_mm_raw,
            "mae_mm_clamped": mae_mm_clamped,
            "primary_metric": mae,
            "higher_is_better": False,
        }

    # Binary classification metrics
    labels_int = [1 if y >= 0.5 else 0 for y in targets_raw]
    correct = sum(1 for p, y in zip(preds_raw, labels_int) if (1 if p > 0.0 else 0) == y)
    acc, ci_lo, ci_hi = _wilson_ci95(correct, n_eval)
    neg_s = [p for p, y in zip(preds_raw, labels_int) if y == 0]
    pos_s = [p for p, y in zip(preds_raw, labels_int) if y == 1]
    auc = _roc_auc_tie_aware(neg_s, pos_s)
    # Also compute optimal thresholded accuracy (diagnostic only; primary uses logit > 0.0)
    return {
        "task": t_key,
        "n_elements": int(n_pts),
        "n_eval": n_eval,
        "loss": mean_loss,
        "accuracy": acc,
        "error_rate": 1.0 - acc,
        "wilson_ci95": [ci_lo, ci_hi],
        "roc_auc": auc,
        "primary_metric": acc,
        "higher_is_better": True,
    }


@contextmanager
def _graceful_sigterm_flag() -> Iterator[list[bool]]:
    """Install a SIGTERM/SIGINT handler setting ``flag[0] = True`` for clean checkpoint save."""
    stop_flag = [False]
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _handler(_signum: int, _frame: Any) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    try:
        yield stop_flag
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def resolve_default_eval_sizes(
    task: str,
    train_sizes: Sequence[int],
    *,
    eval_sizes: Sequence[int] | None = None,
    val_n: int | None = None,
) -> tuple[int, ...]:
    """Resolve validation/checkpoint-selection sizes so ``ckpt_best.pt`` tracks the target size.

    Precedence:
      1. Explicit ``eval_sizes`` if provided (last entry is the primary selection target).
      2. Explicit ``val_n`` (single-size backward-compatible override).
      3. Task-aware pre-registered defaults:
         - ``spacetime`` with ``max(train_sizes) >= 512``: ensures ``1024`` is included as target.
         - ``curvature_o2`` with ``max(train_sizes) >= 512``: targets ``1650`` (MAP-4b O2 pass size).
         - ``dim`` with ``256 in train_sizes``: targets ``256`` (O3 target size).
         - Otherwise (small smoke runs / Bayes calibration): ``(train_sizes[-1],)``.
    """
    sizes_t = tuple(int(s) for s in train_sizes)
    if not sizes_t:
        raise OrderModelGuardError("train_sizes must be non-empty")
    if eval_sizes is not None:
        ev = tuple(int(s) for s in eval_sizes)
        if not ev or any(s < 2 for s in ev):
            raise OrderModelGuardError(f"Invalid eval_sizes: {eval_sizes!r}")
        return ev
    if val_n is not None:
        if int(val_n) < 2:
            raise OrderModelGuardError(f"Invalid val_n: {val_n!r}")
        return (int(val_n),)

    t_key = str(task).strip().lower()
    max_s = max(sizes_t)
    if t_key == "spacetime" and max_s >= 512:
        if 1024 in sizes_t:
            return (1024,)
        return (sizes_t[-1], 1024)
    if t_key == "curvature_o2" and max_s >= 512:
        if 1650 in sizes_t:
            return (1650,)
        return (sizes_t[-1], 1650) if sizes_t[-1] != 1650 else (1650,)
    if t_key == "dim" and 256 in sizes_t:
        return (256,)
    return (sizes_t[-1],)


def train_order_model(
    *,
    arch: str,
    task: str,
    sizes: Sequence[int] = (128, 256, 512, 1024),
    steps: int = 200,
    batch_size: int = 16,
    seed: int = MODEL_SEEDS[0],
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    out_dir: str | Path = "out/r8_order3",
    ckpt_every: int = 50,
    val_count: int = 64,
    val_n: int | None = None,
    eval_sizes: Sequence[int] | None = None,
    log_every: int = 10,
    resume: str | Path | None = None,
    max_minutes: float | None = None,
    device: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
    bayes_p0: float = 0.40,
    bayes_p1: float | None = None,
    bayes_target_z: float = 2.0,
    bayes_p_bar: float = 0.40,
    bayes_delta: float | None = None,
    bayes_snr_scale: float = 16.0,
    invariance_probe_n: int | None = None,
) -> dict[str, Any]:
    """Resumable on-the-fly GPU/CPU training loop with pre/post invariance & BatchNorm enforcement."""
    import torch

    t_start = time.perf_counter()
    dev = _resolve_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sizes_t = tuple(int(s) for s in sizes)
    if not sizes_t:
        raise OrderModelGuardError("sizes must be non-empty")
    t_key = str(task).strip().lower()
    if t_key not in SUPPORTED_TASKS:
        raise OrderModelGuardError(f"Unsupported task {task!r}; expected one of {SUPPORTED_TASKS}")

    mkw = dict(model_kwargs or {})
    start_step = 0
    train_loss_hist: list[dict[str, Any]] = []
    val_metrics: list[dict[str, Any]] = []
    best_val_metric: float | None = None

    if resume is not None:
        model, ckpt = load_order_checkpoint(resume, device=str(dev), restore_rng=False)
        arch = str(ckpt["arch"])
        mkw = dict(ckpt.get("model_kwargs") or mkw)
        start_step = int(ckpt["step"])
        train_loss_hist = list(ckpt.get("train_loss_hist") or [])
        val_metrics = list(ckpt.get("val_metrics") or [])
        best_val_metric = ckpt.get("best_val_metric")
        seed = int(ckpt.get("seed", seed))
    else:
        ckpt = None
        _set_all_seeds(seed)
        model = build_order_model(arch, **mkw).to(device=dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    warmup_steps = min(max(5, int(steps) // 20), max(1, int(steps) // 4))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        prog = float(cur_step - warmup_steps) / float(max(1, int(steps) - warmup_steps))
        prog = max(0.0, min(1.0, prog))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    if resume is not None:
        if ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])

    # Mandatory PRE-training fail-closed checks (BatchNorm, param budget, permutation & C10 parity)
    probe_n = int(invariance_probe_n) if invariance_probe_n is not None else min(max(sizes_t), 256)
    probe_adj, _, _ = _generate_task_batch(
        t_key,
        probe_n,
        4,
        "val",
        209901 + int(seed) % 1000,
        dev,
        verify_poset=True,
        bayes_p0=bayes_p0,
        bayes_p1=bayes_p1,
        bayes_target_z=bayes_target_z,
        bayes_p_bar=bayes_p_bar,
        bayes_delta=bayes_delta,
        bayes_snr_scale=bayes_snr_scale,
    )
    pre_guards = run_all_model_guards(model, probe_adj, max_params=MAX_PARAM_BUDGET, seed=seed, n_perms=10)

    # Cache compact validation batches (<= 128 MB per eval size) for fast repeated validation
    eff_eval_sizes = resolve_default_eval_sizes(t_key, sizes_t, eval_sizes=eval_sizes, val_n=val_n)
    target_eval_n = int(eff_eval_sizes[-1])
    cached_val_by_n: dict[int, list[tuple[Any, Any, list[dict[str, Any]]]] | None] = {}
    for ev_n in eff_eval_sizes:
        ev_bsz = 1 if ev_n >= 2048 else (2 if ev_n >= 1280 else (4 if ev_n >= 1024 else min(int(batch_size), 16)))
        if ev_bsz == 1 and t_key in ("spacetime", "curvature_o2", "bayes_density", "bayes_hetero") and ev_n < 2048:
            ev_bsz = 2
        if val_count > 0 and (val_count * ev_n * ev_n) <= 128 * 1024 * 1024:
            batches_n: list[tuple[Any, Any, list[dict[str, Any]]]] = []
            rem = int(val_count)
            vb_idx = 0
            while rem > 0:
                cur_b = min(ev_bsz, rem)
                if cur_b == 1 and t_key in ("spacetime", "curvature_o2", "bayes_density", "bayes_hetero"):
                    cur_b = 2
                adj_v, y_v, meta_v = _generate_task_batch(
                    t_key,
                    ev_n,
                    cur_b,
                    "val",
                    200001 + vb_idx,
                    torch.device("cpu"),
                    verify_poset=(vb_idx == 0),
                    bayes_p0=bayes_p0,
                    bayes_p1=bayes_p1,
                    bayes_target_z=bayes_target_z,
                    bayes_p_bar=bayes_p_bar,
                    bayes_delta=bayes_delta,
                    bayes_snr_scale=bayes_snr_scale,
                )
                batches_n.append((adj_v, y_v, meta_v))
                rem -= int(y_v.shape[0])
                vb_idx += 1
            cached_val_by_n[ev_n] = batches_n
        else:
            cached_val_by_n[ev_n] = None

    status = "completed"
    latest_ckpt_path = out_path / "ckpt_latest.pt"
    best_ckpt_path = out_path / "ckpt_best.pt"
    latest_sha = ""
    best_sha = ""

    max_seconds: float | None = None
    if max_minutes is not None and float(max_minutes) > 0.0:
        mm = float(max_minutes)
        margin = 30.0 if mm >= 3.0 else (5.0 if mm >= 0.5 else 0.0)
        max_seconds = max(0.0, mm * 60.0 - margin)

    # Restore saved RNG states RIGHT BEFORE entering the training loop for bit-exact --resume continuation
    if resume is not None and isinstance(ckpt, dict) and isinstance(ckpt.get("rng_state"), dict):
        rs = ckpt["rng_state"]
        if rs.get("python") is not None:
            random.setstate(rs["python"])
        if rs.get("torch_cpu") is not None:
            cpu_state = rs["torch_cpu"]
            if hasattr(cpu_state, "cpu"):
                cpu_state = cpu_state.cpu().to(dtype=torch.uint8)
            torch.set_rng_state(cpu_state)
        if rs.get("torch_cuda") is not None and torch.cuda.is_available():
            try:
                cuda_states = [s.cpu().to(dtype=torch.uint8) for s in rs["torch_cuda"]]
                if len(cuda_states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass

    cur_step = start_step
    with _graceful_sigterm_flag() as stop_flag:
        while cur_step < int(steps):
            if stop_flag[0]:
                status = "sigterm_checkpointed"
                break
            if max_seconds is not None and (time.perf_counter() - t_start) >= max_seconds:
                status = "time_limit_checkpointed"
                break

            n_step = sizes_t[cur_step % len(sizes_t)]
            # Adaptive sub-batch for N >= 1024 to respect 12 GB memory ceiling cleanly
            eff_bsz = int(batch_size)
            if n_step >= 2048:
                eff_bsz = min(eff_bsz, 2)
            elif n_step >= 1024:
                eff_bsz = min(eff_bsz, 4)
            if eff_bsz < 2:
                eff_bsz = 2

            step_batch_seed = 100001 + (int(seed) % 10000) * 1000 + cur_step
            adj_b, y_b, _ = _generate_task_batch(
                t_key,
                n_step,
                eff_bsz,
                "train",
                step_batch_seed,
                dev,
                verify_poset=(cur_step == start_step),
                bayes_p0=bayes_p0,
                bayes_p1=bayes_p1,
                bayes_target_z=bayes_target_z,
                bayes_p_bar=bayes_p_bar,
                bayes_delta=bayes_delta,
                bayes_snr_scale=bayes_snr_scale,
            )

            model.train(True)
            optimizer.zero_grad(set_to_none=True)
            out = model(adj_b)
            loss = _compute_task_loss(t_key, out, y_b)
            if not bool(torch.isfinite(loss).item()):
                raise OrderModelGuardError(f"Non-finite training loss at step {cur_step}: {loss.item()}")
            loss.backward()
            if float(grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()

            cur_step += 1
            loss_val = float(loss.item())
            train_loss_hist.append(
                {
                    "step": cur_step,
                    "n_elements": n_step,
                    "batch_size": int(y_b.shape[0]),
                    "loss": loss_val,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
            )

            is_ckpt_step = (int(ckpt_every) > 0 and (cur_step % int(ckpt_every) == 0)) or (cur_step == int(steps))
            if int(log_every) > 0 and ((cur_step % int(log_every) == 0) or is_ckpt_step or cur_step == start_step + 1):
                elapsed_now = time.perf_counter() - t_start
                print(
                    f"[r8-order3] arch={arch} task={t_key} step={cur_step}/{steps} N={n_step} "
                    f"loss={loss_val:.4f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed={elapsed_now:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            if is_ckpt_step:
                if val_count > 0:
                    per_size_vm: dict[str, dict[str, Any]] = {}
                    for ev_n in eff_eval_sizes:
                        ev_bsz = 1 if ev_n >= 2048 else (2 if ev_n >= 1280 else (4 if ev_n >= 1024 else min(int(batch_size), 16)))
                        vm_n = evaluate_model_on_task(
                            model,
                            t_key,
                            ev_n,
                            val_count,
                            split="val",
                            base_seed=200001,
                            batch_size=ev_bsz,
                            device=dev,
                            cached_batches=cached_val_by_n.get(ev_n),
                            bayes_p0=bayes_p0,
                            bayes_p1=bayes_p1,
                            bayes_target_z=bayes_target_z,
                            bayes_p_bar=bayes_p_bar,
                            bayes_delta=bayes_delta,
                            bayes_snr_scale=bayes_snr_scale,
                        )
                        per_size_vm[str(ev_n)] = vm_n

                    vm = dict(per_size_vm[str(target_eval_n)])
                    vm["step"] = cur_step
                    vm["target_eval_n"] = target_eval_n
                    vm["per_size"] = per_size_vm
                    val_metrics.append(vm)
                    pm = float(vm["primary_metric"])
                    higher = bool(vm["higher_is_better"])
                    improved = (
                        best_val_metric is None
                        or (higher and pm > best_val_metric)
                        or ((not higher) and pm < best_val_metric)
                    )
                    metric_lbl = "val_mae" if t_key == "dim" else "val_acc"
                    parts_log = [
                        f"N={ev_n} {metric_lbl}={per_size_vm[str(ev_n)]['primary_metric']:.4f}"
                        for ev_n in eff_eval_sizes
                    ]
                    print(
                        f"[r8-order3] VAL step={cur_step}/{steps} {' | '.join(parts_log)} "
                        f"(target_N={target_eval_n}, val_loss={vm['loss']:.4f}, improved={improved})",
                        file=sys.stderr,
                        flush=True,
                    )
                    if improved:
                        best_val_metric = pm
                        best_sha = save_order_checkpoint(
                            best_ckpt_path,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=cur_step,
                            total_steps=int(steps),
                            arch=arch,
                            task=t_key,
                            sizes=sizes_t,
                            batch_size=int(batch_size),
                            seed=int(seed),
                            model_kwargs=mkw,
                            train_loss_hist=train_loss_hist,
                            val_metrics=val_metrics,
                            best_val_metric=best_val_metric,
                            extra_meta={"eval_sizes": list(eff_eval_sizes), "target_eval_n": target_eval_n},
                        )
                latest_sha = save_order_checkpoint(
                    latest_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=cur_step,
                    total_steps=int(steps),
                    arch=arch,
                    task=t_key,
                    sizes=sizes_t,
                    batch_size=int(batch_size),
                    seed=int(seed),
                    model_kwargs=mkw,
                    train_loss_hist=train_loss_hist,
                    val_metrics=val_metrics,
                    best_val_metric=best_val_metric,
                )

    # Always save a clean resumable checkpoint if stopped mid-epoch via SIGTERM or max_minutes
    if not latest_ckpt_path.is_file() or status != "completed":
        latest_sha = save_order_checkpoint(
            latest_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=cur_step,
            total_steps=int(steps),
            arch=arch,
            task=t_key,
            sizes=sizes_t,
            batch_size=int(batch_size),
            seed=int(seed),
            model_kwargs=mkw,
            train_loss_hist=train_loss_hist,
            val_metrics=val_metrics,
            best_val_metric=best_val_metric,
        )

    # Mandatory POST-training fail-closed checks (BatchNorm, param budget, permutation & C10 parity)
    post_guards = run_all_model_guards(model, probe_adj, max_params=MAX_PARAM_BUDGET, seed=seed + 1, n_perms=10)
    total_params, trainable_params = count_model_parameters(model)

    summary: dict[str, Any] = {
        "schema": SCHEMA_R8_ORDER_RUN,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "status": status,
        "arch": arch,
        "arch_class": ARCH_CLASS_NAMES.get(arch, type(model).__name__),
        "arch_group": ARCH_GROUPS.get(arch, "unknown"),
        "task": t_key,
        "sizes": list(sizes_t),
        "eval_sizes": list(eff_eval_sizes),
        "target_eval_n": target_eval_n,
        "start_step": start_step,
        "final_step": cur_step,
        "total_steps": int(steps),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "device": str(dev),
        "param_count": total_params,
        "trainable_param_count": trainable_params,
        "commit_sha": _detect_git_commit_sha(),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "latest_ckpt": str(latest_ckpt_path),
        "latest_ckpt_sha256": latest_sha or (compute_model_artifact_sha256(latest_ckpt_path) if latest_ckpt_path.is_file() else None),
        "best_ckpt": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "best_ckpt_sha256": best_sha or (compute_model_artifact_sha256(best_ckpt_path) if best_ckpt_path.is_file() else None),
        "best_val_metric": best_val_metric,
        "final_train_loss": train_loss_hist[-1]["loss"] if train_loss_hist else None,
        "last_val_metrics": val_metrics[-1] if val_metrics else None,
        "pre_guards": pre_guards,
        "post_guards": post_guards,
    }
    _atomic_write_json(out_path / "train_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Pre-Exam Bayes Calibration Verification (bayes-cal)
# ---------------------------------------------------------------------------
def run_bayes_calibration(
    *,
    arch: str = "mpnn",
    tasks: Sequence[str] = ("bayes_density", "bayes_hetero"),
    n_pts: int = 128,
    steps: int = 240,
    batch_size: int = 16,
    val_count: int = 400,
    seed: int = MODEL_SEEDS[0],
    lr: float = 4e-4,
    max_gap_pp: float = MAX_BAYES_GAP_PP,
    out_dir: str | Path = "out/r8_order3_bayes_cal",
    device: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and verify candidate ORDER-3 architecture(s) against exact Bayes accuracy (<= 2.0 pp gap)."""
    import torch

    t0 = time.perf_counter()
    dev = _resolve_device(device)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    archs = list(SUPPORTED_ARCHS) if str(arch).strip().lower() == "all" else [str(arch).strip().lower()]

    results: dict[str, Any] = {}
    all_passed = True

    for a_name in archs:
        results[a_name] = {}
        for t_name in tasks:
            t_key = str(t_name).strip().lower()
            if t_key not in ("bayes_density", "bayes_hetero"):
                raise OrderModelGuardError(f"bayes-cal supports only bayes_density/bayes_hetero, got {t_name!r}")

            sub_dir = out_root / f"{a_name}_{t_key}_n{n_pts}"
            p0 = 0.40
            m_half = n_pts // 2
            p1 = min(0.95, p0 + 2.0 * math.sqrt(p0 * (1.0 - p0) / float(m_half * m_half)))
            p_bar = 0.40
            delta = worlds.default_bayes_hetero_delta(n_pts, p_bar=p_bar, snr_scale=16.0)

            train_rep = train_order_model(
                arch=a_name,
                task=t_key,
                sizes=(int(n_pts),),
                steps=int(steps),
                batch_size=int(batch_size),
                seed=int(seed),
                lr=float(lr),
                weight_decay=1e-4,
                out_dir=sub_dir,
                ckpt_every=max(20, int(steps) // 6),
                val_count=min(200, int(val_count)),
                device=str(dev),
                model_kwargs=model_kwargs,
                bayes_p0=p0,
                bayes_p1=p1,
                bayes_p_bar=p_bar,
                bayes_delta=delta,
                invariance_probe_n=int(n_pts),
            )

            # Evaluate best checkpoint (fallback to latest) on strictly disjoint held-out test split (400001..)
            ckpt_to_eval = train_rep["best_ckpt"] or train_rep["latest_ckpt"]
            model, _ = load_order_checkpoint(ckpt_to_eval, device=str(dev))
            model.eval()

            n_test = int(val_count)
            model_correct = 0
            bayes_correct = 0
            f2_scores: list[float] = []
            test_labels: list[int] = []
            model_logits: list[float] = []

            with torch.no_grad():
                rem = n_test
                b_idx = 0
                while rem > 0:
                    cur_b = min(int(batch_size), rem)
                    if cur_b % 2 != 0:
                        cur_b += 1
                    adj_b, y_b, meta_b = _generate_task_batch(
                        t_key,
                        int(n_pts),
                        cur_b,
                        "test",
                        400001 + b_idx,
                        dev,
                        verify_poset=(b_idx == 0),
                        bayes_p0=p0,
                        bayes_p1=p1,
                        bayes_p_bar=p_bar,
                        bayes_delta=delta,
                    )
                    logits = model(adj_b)["spacetime_logit"].detach().cpu().tolist()
                    ys = [int(round(v)) for v in y_b.detach().cpu().tolist()]
                    adj_cpu = adj_b.detach().cpu()

                    for i in range(len(ys)):
                        y_true = int(meta_b[i]["task_label"]) if "task_label" in meta_b[i] else ys[i]
                        if y_true != ys[i]:
                            raise OrderModelGuardError("Internal task_label mismatch in bayes-cal evaluation")
                        pred_m = 1 if logits[i] > 0.0 else 0
                        if pred_m == y_true:
                            model_correct += 1
                        model_logits.append(float(logits[i]))
                        test_labels.append(y_true)

                        # Compute exact Bayes LLR & f2 on the EXACT same held-out order
                        adj_i = adj_cpu[i]
                        c2_i = float(adj_i.sum().item())
                        f2_i = (2.0 * c2_i) / float(n_pts * (n_pts - 1))
                        f2_scores.append(f2_i)
                        if t_key == "bayes_density":
                            pred_b, _ = worlds.bayes_2layer_density_predict(adj_i, p0, p1)
                        else:
                            pred_b, _ = worlds.bayes_2layer_hetero_llr(adj_i, p_bar, delta)
                        if pred_b == y_true:
                            bayes_correct += 1
                    rem -= len(ys)
                    b_idx += 1

            n_eval_actual = len(test_labels)
            model_acc, m_lo, m_hi = _wilson_ci95(model_correct, n_eval_actual)
            paired_bayes_acc, b_lo, b_hi = _wilson_ci95(bayes_correct, n_eval_actual)
            if t_key == "bayes_density":
                theo_bayes_acc = worlds.bayes_2layer_density_exact_metrics(int(n_pts), p0, p1)["exact_bayes_accuracy"]
            else:
                theo_bayes_acc = worlds.estimate_bayes_2layer_hetero_optimal_acc(
                    int(n_pts), p_bar=p_bar, delta=delta, n_mc=2000, seed=int(seed)
                )["bayes_accuracy_est"]

            # Paired gap on identical orders eliminates finite-sample Monte Carlo mismatch;
            # report both paired gap and gap vs analytical/MC theoretical Bayes limit.
            gap_paired_pp = (paired_bayes_acc - model_acc) * 100.0
            gap_theo_pp = (theo_bayes_acc - model_acc) * 100.0
            neg_f2 = [f for f, y in zip(f2_scores, test_labels) if y == 0]
            pos_f2 = [f for f, y in zip(f2_scores, test_labels) if y == 1]
            f2_auc = _roc_auc_tie_aware(neg_f2, pos_f2)
            neg_l = [s for s, y in zip(model_logits, test_labels) if y == 0]
            pos_l = [s for s, y in zip(model_logits, test_labels) if y == 1]
            model_auc = _roc_auc_tie_aware(neg_l, pos_l)

            passed_gap = gap_paired_pp <= float(max_gap_pp)
            passed_beats_f2 = True if t_key == "bayes_density" else (model_acc > 0.65 and model_auc > max(f2_auc, 1.0 - f2_auc) + 0.15)
            task_passed = bool(passed_gap and passed_beats_f2)
            if not task_passed:
                all_passed = False

            results[a_name][t_key] = {
                "passed": task_passed,
                "n_elements": int(n_pts),
                "n_eval": n_eval_actual,
                "model_accuracy": model_acc,
                "model_wilson_ci95": [m_lo, m_hi],
                "model_roc_auc": model_auc,
                "paired_exact_bayes_accuracy": paired_bayes_acc,
                "paired_exact_bayes_ci95": [b_lo, b_hi],
                "theoretical_bayes_accuracy": theo_bayes_acc,
                "gap_vs_paired_bayes_pp": gap_paired_pp,
                "gap_vs_theoretical_bayes_pp": gap_theo_pp,
                "max_gap_pp": float(max_gap_pp),
                "f2_only_roc_auc": f2_auc,
                "ckpt_path": ckpt_to_eval,
                "ckpt_sha256": compute_model_artifact_sha256(ckpt_to_eval),
                "param_count": train_rep["param_count"],
                "post_guards_passed": train_rep["post_guards"]["passed"],
            }

    report = {
        "schema": SCHEMA_R8_ORDER_BAYES_CAL,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "passed": all_passed,
        "n_elements": int(n_pts),
        "max_gap_pp": float(max_gap_pp),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "results": results,
    }
    _atomic_write_json(out_root / "bayes_cal_report.json", report)
    return report


# ---------------------------------------------------------------------------
# O2 Evaluation Harness (Exact MAP-4b Equal-Volume 4D dS vs Flat Protocol)
# ---------------------------------------------------------------------------
def evaluate_o2_protocol(
    *,
    ckpt_path: str | Path,
    sizes: Sequence[int] = O2_SIZE_GRID,
    m_cal: int = 200,
    m_test: int = 500,
    h_tau: float = 1.0,
    batch_size: int = 4,
    null_n: int | None = 1650,
    n_boot: int = 2000,
    out_path: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen curvature_o2 checkpoint under the exact MAP-4b O2 protocol."""
    import torch

    t0 = time.perf_counter()
    dev = _resolve_device(device)
    ckpt_sha = compute_model_artifact_sha256(ckpt_path)
    model, ckpt = load_order_checkpoint(ckpt_path, device=str(dev))
    model.eval()

    # Enforce guards before evaluation
    probe_adj, _, _ = _generate_task_batch("curvature_o2", min(int(sizes[0]), 256), 4, "cal", 309901, dev, verify_poset=True)
    guards_rep = run_all_model_guards(model, probe_adj, max_params=MAX_PARAM_BUDGET, seed=MODEL_SEEDS[0], n_perms=10)

    def _score_pair_split(n_pts: int, m_per_class: int, split_name: str, curv_class1: float) -> tuple[list[float], list[int]]:
        scores: list[float] = []
        labels: list[int] = []
        eff_b = 1 if n_pts >= 2048 else (2 if n_pts >= 1280 else max(2, min(int(batch_size), 8)))
        with torch.no_grad():
            for cls_y in (0, 1):
                buf: list[Any] = []
                for idx in range(int(m_per_class)):
                    if cls_y == 0 or curv_class1 == 0.0:
                        fam = "flat"
                        s_seed = worlds.derive_world_seed(
                            f"o2_eval_c{cls_y}", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{curv_class1}"
                        )
                        sample = worlds.generate_spacetime_order(
                            fam,
                            n_pts,
                            4,
                            "double_cone",
                            s_seed,
                            curvature=0.0,
                            matched_flat_to_ds_h_tau=(h_tau if curv_class1 > 0.0 else None),
                            backend="torch",
                            verify_poset=False,
                        )
                    else:
                        s_seed = worlds.derive_world_seed(
                            "o2_eval_ds", n_pts, split_name, idx, dim=4, region="double_cone", extra=f"h{curv_class1}"
                        )
                        sample = worlds.generate_spacetime_order(
                            "ds",
                            n_pts,
                            4,
                            "double_cone",
                            s_seed,
                            curvature=curv_class1,
                            backend="torch",
                            verify_poset=False,
                        )
                    p_seed = worlds.derive_world_seed(f"perm_o2_c{cls_y}", n_pts, split_name, idx, extra=f"h{curv_class1}")
                    inp = worlds.to_model_input(sample, p_seed, output_backend="torch", verify_poset=False)
                    buf.append(inp.adj.to(device=dev, dtype=torch.uint8))
                    if len(buf) >= eff_b or idx == int(m_per_class) - 1:
                        batch_t = torch.stack(buf, dim=0)
                        logits = model(batch_t)["curv_logit"].detach().cpu().tolist()
                        scores.extend(float(v) for v in logits)
                        labels.extend([cls_y] * len(logits))
                        buf.clear()
        return scores, labels

    per_size: dict[str, Any] = {}
    correct_flags_by_n: dict[int, list[int]] = {}
    tau_by_n: dict[int, float] = {}

    for n_pts in [int(s) for s in sizes]:
        cal_scores, cal_labels = _score_pair_split(n_pts, int(m_cal), "cal", float(h_tau))
        tau, cal_bacc = _calibrate_binary_threshold(cal_scores, cal_labels)
        tau_by_n[n_pts] = tau

        test_scores, test_labels = _score_pair_split(n_pts, int(m_test), "test", float(h_tau))
        flags = [1 if ((1 if s > tau else 0) == y) else 0 for s, y in zip(test_scores, test_labels)]
        correct_flags_by_n[n_pts] = flags
        acc, ci_lo, ci_hi = _wilson_ci95(sum(flags), len(flags))
        neg_s = [s for s, y in zip(test_scores, test_labels) if y == 0]
        pos_s = [s for s, y in zip(test_scores, test_labels) if y == 1]
        auc = _roc_auc_tie_aware(neg_s, pos_s)
        per_size[str(n_pts)] = {
            "n_elements": n_pts,
            "m_cal_per_class": int(m_cal),
            "m_test_per_class": int(m_test),
            "cal_threshold": tau,
            "cal_balanced_acc": cal_bacc,
            "test_accuracy": acc,
            "test_wilson_ci95": [ci_lo, ci_hi],
            "test_roc_auc": auc,
        }

    ns_sorted = sorted(int(s) for s in sizes)
    n95_ci = _bootstrap_n95_ci(ns_sorted, correct_flags_by_n, target_acc=0.95, n_boot=int(n_boot), seed=BOOTSTRAP_SEED)

    null_control: dict[str, Any] | None = None
    if null_n is not None and int(null_n) > 0:
        nn_pts = int(null_n)
        tau_null = tau_by_n.get(nn_pts, 0.0)
        n_scores, n_labels = _score_pair_split(nn_pts, int(m_test), "test_null", 0.0)
        n_flags = [1 if ((1 if s > tau_null else 0) == y) else 0 for s, y in zip(n_scores, n_labels)]
        n_acc, n_lo, n_hi = _wilson_ci95(sum(n_flags), len(n_flags))
        n_auc = _roc_auc_tie_aware(
            [s for s, y in zip(n_scores, n_labels) if y == 0],
            [s for s, y in zip(n_scores, n_labels) if y == 1],
        )
        null_passed = (n_lo <= 0.50 <= n_hi) and (0.45 <= n_acc <= 0.55) and (0.45 <= n_auc <= 0.55)
        null_control = {
            "n_elements": nn_pts,
            "h_tau": 0.0,
            "threshold_used": tau_null,
            "accuracy": n_acc,
            "wilson_ci95": [n_lo, n_hi],
            "roc_auc": n_auc,
            "passed": null_passed,
        }

    report: dict[str, Any] = {
        "schema": SCHEMA_R8_ORDER_EVAL_O2,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "arch": str(ckpt["arch"]),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "h_tau": float(h_tau),
        "guards": guards_rep,
        "per_size": per_size,
        "n95_probit_bootstrap": n95_ci,
        "flat_vs_flat_null_control": null_control,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if out_path is not None:
        _atomic_write_json(Path(out_path), report)
    return report


# ---------------------------------------------------------------------------
# Command-Line Interface (train | bayes-cal | eval-o2)
# ---------------------------------------------------------------------------
def _parse_int_csv(spec: str) -> tuple[int, ...]:
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("Expected non-empty comma-separated integer list")
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 8 ORDER-3 permutation-invariant neural architectures & resumable GPU trainer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. train
    p_tr = sub.add_parser("train", help="Resumable on-the-fly GPU/CPU training")
    p_tr.add_argument("--arch", choices=SUPPORTED_ARCHS, required=True)
    p_tr.add_argument("--task", choices=SUPPORTED_TASKS, required=True)
    p_tr.add_argument("--sizes", type=_parse_int_csv, default=(128, 256, 512, 1024))
    p_tr.add_argument("--steps", type=int, default=500)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=MODEL_SEEDS[0])
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--weight-decay", type=float, default=1e-4)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--out-dir", type=str, default="out/r8_order3")
    p_tr.add_argument("--ckpt-every", type=int, default=50)
    p_tr.add_argument("--val-count", type=int, default=64)
    p_tr.add_argument("--val-n", type=int, default=None)
    p_tr.add_argument("--eval-sizes", type=_parse_int_csv, default=None)
    p_tr.add_argument("--log-every", type=int, default=10)
    p_tr.add_argument("--resume", type=str, default=None)
    p_tr.add_argument("--max-minutes", type=float, default=None)
    p_tr.add_argument("--device", type=str, default=None)

    # 2. bayes-cal
    p_bc = sub.add_parser("bayes-cal", help="Pre-exam Bayes calibration verification (<= 2.0 pp gap)")
    p_bc.add_argument("--arch", choices=(*SUPPORTED_ARCHS, "all"), default="mpnn")
    p_bc.add_argument(
        "--tasks",
        type=lambda s: tuple(t.strip() for t in s.split(",") if t.strip()),
        default=("bayes_density", "bayes_hetero"),
    )
    p_bc.add_argument("--n-pts", type=int, default=128)
    p_bc.add_argument("--steps", type=int, default=240)
    p_bc.add_argument("--batch-size", type=int, default=16)
    p_bc.add_argument("--val-count", type=int, default=400)
    p_bc.add_argument("--seed", type=int, default=MODEL_SEEDS[0])
    p_bc.add_argument("--lr", type=float, default=4e-4)
    p_bc.add_argument("--max-gap-pp", type=float, default=MAX_BAYES_GAP_PP)
    p_bc.add_argument("--out-dir", type=str, default="out/r8_order3_bayes_cal")
    p_bc.add_argument("--device", type=str, default=None)

    # 3. eval-o2
    p_o2 = sub.add_parser("eval-o2", help="Exact MAP-4b equal-volume 4D curvature O2 evaluation")
    p_o2.add_argument("--ckpt", type=str, required=True)
    p_o2.add_argument("--sizes", type=_parse_int_csv, default=O2_SIZE_GRID)
    p_o2.add_argument("--m-cal", type=int, default=200)
    p_o2.add_argument("--m-test", type=int, default=500)
    p_o2.add_argument("--h-tau", type=float, default=1.0)
    p_o2.add_argument("--batch-size", type=int, default=4)
    p_o2.add_argument("--null-n", type=int, default=1650)
    p_o2.add_argument("--n-boot", type=int, default=2000)
    p_o2.add_argument("--out", type=str, default=None)
    p_o2.add_argument("--device", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        rep = train_order_model(
            arch=args.arch,
            task=args.task,
            sizes=args.sizes,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            out_dir=args.out_dir,
            ckpt_every=args.ckpt_every,
            val_count=args.val_count,
            val_n=args.val_n,
            eval_sizes=args.eval_sizes,
            log_every=args.log_every,
            resume=args.resume,
            max_minutes=args.max_minutes,
            device=args.device,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0

    if args.command == "bayes-cal":
        rep = run_bayes_calibration(
            arch=args.arch,
            tasks=args.tasks,
            n_pts=args.n_pts,
            steps=args.steps,
            batch_size=args.batch_size,
            val_count=args.val_count,
            seed=args.seed,
            lr=args.lr,
            max_gap_pp=args.max_gap_pp,
            out_dir=args.out_dir,
            device=args.device,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["passed"] else 1

    if args.command == "eval-o2":
        rep = evaluate_o2_protocol(
            ckpt_path=args.ckpt,
            sizes=args.sizes,
            m_cal=args.m_cal,
            m_test=args.m_test,
            h_tau=args.h_tau,
            batch_size=args.batch_size,
            null_n=args.null_n if args.null_n > 0 else None,
            n_boot=args.n_boot,
            out_path=args.out,
            device=args.device,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0

    raise OrderModelGuardError(f"Unhandled command {args.command!r}")


__all__ = [
    "ARCH_CLASS_NAMES",
    "ARCH_GROUPS",
    "ARCH_TARGET_CAPS",
    "BOOTSTRAP_SEED",
    "DEFAULT_INVARIANCE_TOL",
    "DEFAULT_OUTPUT_KEYS",
    "EPISTEMIC_BANNER",
    "EPISTEMIC_CODE",
    "KERNEL_AUTHORITY",
    "MAX_BAYES_GAP_PP",
    "MAX_PARAM_BUDGET",
    "MIN_INVARIANCE_PERMS",
    "MODEL_SEEDS",
    "NUM_RELATION_BUCKETS",
    "O2_SIZE_GRID",
    "OrderModelGuardError",
    "SCHEMA_R8_ORDER_BAYES_CAL",
    "SCHEMA_R8_ORDER_CKPT",
    "SCHEMA_R8_ORDER_EVAL_O2",
    "SCHEMA_R8_ORDER_RUN",
    "SUPPORTED_ARCHS",
    "SUPPORTED_TASKS",
    "assert_no_batchnorm",
    "assert_param_budget",
    "assert_permutation_and_batch_invariance",
    "build_cli_parser",
    "build_order_model",
    "compute_model_artifact_sha256",
    "count_model_parameters",
    "evaluate_model_on_task",
    "evaluate_o2_protocol",
    "get_model_classes",
    "load_order_checkpoint",
    "main",
    "resolve_default_eval_sizes",
    "run_all_model_guards",
    "run_bayes_calibration",
    "save_order_checkpoint",
    "train_order_model",
]


if __name__ == "__main__":
    raise SystemExit(main())
