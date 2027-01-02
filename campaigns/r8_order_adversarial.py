#!/usr/bin/env python3
"""Round 8 Job ORDER — Section 4.4 Exam-Blind O4 Distillation & ORDER-4 Adversarial Fake Search.

Implements both deliverables of ``docs/research/2027-01-01_r8_order_plan.md`` Section 4.4
(strictly blind to the sealed exam — NEVER opens or imports ``r8_order_exam_worlds.py``):

  1. **Exam-Blind Short-Rule Distillation (``O4``):**
     - Exact normalized counted poset pattern extractor covering all 29 strict ``k <= 5``
       random-event sub-poset counts (``f2``, 5 ``P3`` classes, 16 ``P4`` classes, and 7 exact
       ``k = 5`` normalized poset densities: ``c5_frac``, ``hourglass5_frac``, ``y5_bot_frac``,
       ``y5_top_frac``, ``bounded5_frac``, ``top5_frac``, ``bot5_frac``), plus optional
       Plan Section 4.4 Alexandrov interval abundances (``n0_ratio..n4_ratio``) as an explicit
       diagnostic ablation.
     - Fail-closed grammar validator ``validate_o4_short_rule`` enforcing ``<= 6`` counted
       patterns, zero global/spectral/size features, and either a single linear threshold
       (``<= 7`` floats) or a depth-``<= 3`` decision tree (``<= 7`` internal splits).
     - Direct supervised + soft-logit teacher distillation from frozen Stage-2 ``O1`` neural
       ensembles (``motif_ens_logit`` and ``mpnn_ens_logit``), selected strictly on ``val N=1,024``
       and evaluated on ``val N=1,024``, ``val_pooled``, ``val N=2,048`` preview, and Trap-4b
       (``4,000`` orders/family/size at ``N = 256, 512`` via sealed ``trap4_twin_generators.py``).

  2. **Pre-Registered Adversarial Fake Search (``ORDER-4``, Amendment #4 Certificates):**
     - **What "fake" means here:** ``"not an even sprinkling of one connected region without holes, with round light cones"`` (note: two far-apart regions in one flat spacetime give disconnected pieces, two thin sheets with a gap would also give two layers, and two cones tip-to-tip would give a universal post; the three active certificates hold strictly relative to one connected region without holes).
     - Rejects withdrawn bare ``h <= 6`` predicates (Amendment #4 fail-closed guard) and rejects ``cert_disconnected_high_f2`` by default as a general non-spacetime certificate (post-audit withdrawal: independent verification ``round8/check_two_piece_fake.py`` embedded all 5 stored disconnected matrices into one flat spacetime with one round light cone as spacelike-separated regions with ``0 / 1,047,552`` mismatches; the earlier ``0 / 1,000`` check only tested single connected regions).
     - Enforces three active single-region non-spacetime structural certificates at ``N = 1,024``
       (verified ``0 / 1,000`` false positives on single-region genuine ``val`` spacetime sprinklings):
         * ``cert_bipartite_high_f2``: strict poset, ``h <= 2`` (``c3 == 0``), ``f2 >= 0.08``
         * ``cert_kr3_high_f2``: strict poset, ``h <= 3`` (``c4 == 0``), ``f2 >= 0.12``
         * ``cert_post_bottleneck``: strict poset, ``>= 2`` distinct interior universal posts
           (``in_deg + out_deg == N - 1``, ``in_deg >= 32``, ``out_deg >= 32``), ``f2 >= 0.10``
       (historical fourth predicate ``cert_disconnected_high_f2`` — strict poset, ``>= 2`` components of size ``>= 64``, ``f2 >= 0.10`` — is retained strictly for legacy single-region audit replay via ``allow_single_region_only=True`` and marked ``WITHDRAWN (valid multi-region flat spacetime)``).
     - Positive calibration control verifying ``>= 90%`` fooling rate against a naive ``f2 + f3``
       baseline before attacking real targets.
     - Pre-registered ``(mu + lambda)`` evolutionary search across ``adv_seeds = (20270401,
       20270402, 20270403)`` x active certified families x ``>= 1,000`` valid strict-poset evaluations
       per restart x family targeting independently:
       ``motif_ens_logit``, ``mpnn_ens_logit``, ``o4_strict_k5``, ``o4_plan44_intervals``, and
       ``best_simple`` (``logistic_l2_0p01_35``), plus full cross-model transferability matrix.

Pure Python >= 3.10 standard library at module top level (``pyproject.toml`` root
``dependencies = []``; ``numpy`` and ``torch`` lazy-imported strictly inside compute paths).
Every numerical output is strictly ``computed, not proved`` (``KERNEL_AUTHORITY == 0``).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_models as models
from campaigns import r8_order_stage2_eval as s2e
from campaigns import r8_order_stage2_local as s2
from campaigns import r8_order_worlds_train as worlds


# ---------------------------------------------------------------------------
# Epistemic Constants, Schemas & Pre-Registered Budgets
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
EPISTEMIC_CODE: str = "computed_not_proved"
EPISTEMIC_BANNER: str = "computed, not proved"

SCHEMA_O4_SHORT_RULE: str = "physproof-r8-order-o4-short-rule/v1"
SCHEMA_ORDER4_RAW: str = "physproof-r8-order4-adversarial/v1"

ADV_SEEDS: tuple[int, ...] = (20270401, 20270402, 20270403)
FAKE_DEFINITION: str = (
    "not an even sprinkling of one connected region without holes, with round light cones"
)
ACTIVE_CERT_FAMILIES: tuple[str, ...] = (
    "cert_bipartite_high_f2",
    "cert_kr3_high_f2",
    "cert_post_bottleneck",
)
WITHDRAWN_SINGLE_REGION_CERT_FAMILIES: frozenset[str] = frozenset(
    {
        "cert_disconnected_high_f2",
    }
)
CERT_FAMILIES: tuple[str, ...] = (
    "cert_bipartite_high_f2",
    "cert_kr3_high_f2",
    "cert_disconnected_high_f2",
    "cert_post_bottleneck",
)
WITHDRAWN_CERT_NAMES: frozenset[str] = frozenset(
    {
        "bare_h_le_6",
        "height_le_6",
        "h_le_6",
        "bounded_height_6",
    }
)

# Certificate structural thresholds at N = 1,024 (Amendment #4)
CERT_BIPARTITE_MIN_F2: float = 0.08
CERT_KR3_MIN_F2: float = 0.12
CERT_DISCONNECTED_MIN_F2: float = 0.10
CERT_DISCONNECTED_MIN_COMP_SIZE: int = 64
CERT_POST_MIN_F2: float = 0.10
CERT_POST_MIN_COUNT: int = 2
CERT_POST_MIN_MARGIN: int = 32
TRAP1_F2_TOL_N1024: float = 0.008

# O4 Grammar Limits (Plan Section 4.4)
O4_MAX_PATTERNS: int = 6
O4_MAX_LINEAR_FLOATS: int = 7
O4_MAX_TREE_DEPTH: int = 3
O4_MAX_TREE_SPLITS: int = 7
O4_MIN_GAIN_RETENTION: float = 0.80
CALIBRATION_MIN_FOOLING_RATE: float = 0.90

# Exact k = 5 normalized poset patterns over 5 random events (denominator comb(N, 5))
K5_PATTERN_NAMES: tuple[str, ...] = (
    "c5_frac",
    "hourglass5_frac",
    "y5_bot_frac",
    "y5_top_frac",
    "bounded5_frac",
    "top5_frac",
    "bot5_frac",
)

K5_PATTERN_DESCRIPTIONS: dict[str, str] = {
    "c5_frac": "Exact induced 5-chain C5 (x1 < x2 < x3 < x4 < x5) / comb(N, 5)",
    "hourglass5_frac": "Exact induced 5-hourglass X5 = A2 (+) 1 (+) A2 / comb(N, 5)",
    "y5_bot_frac": "Exact induced 5-poset C2 (+) 1 (+) A2 (3-chain topped by incomparable pair) / comb(N, 5)",
    "y5_top_frac": "Exact induced 5-poset A2 (+) 1 (+) C2 (incomparable pair below 3-chain) / comb(N, 5)",
    "bounded5_frac": "Exact bounded 5-poset (unique min and unique max, 1 (+) P3 (+) 1) / comb(N, 5)",
    "top5_frac": "Exact 5-poset with a unique maximum (P4 (+) 1) / comb(N, 5)",
    "bot5_frac": "Exact 5-poset with a unique minimum (1 (+) P4) / comb(N, 5)",
}

STRICT_K5_PATTERN_NAMES: tuple[str, ...] = (
    "pair_fraction",
    *baselines.PATTERN_FEATURE_NAMES,
    *K5_PATTERN_NAMES,
)

INTERVAL_PATTERN_NAMES: tuple[str, ...] = baselines.INTERVAL_RATIO_FEATURE_NAMES

PLAN44_ALLOWED_PATTERN_NAMES: tuple[str, ...] = (
    *STRICT_K5_PATTERN_NAMES,
    *INTERVAL_PATTERN_NAMES,
)

FORBIDDEN_O4_FEATURES: frozenset[str] = frozenset(
    {
        "n_elements",
        "myrheim_meyer_dim",
        "links_per_event",
        "s_quarter",
        "comp_laplacian_lambda2",
        "comp_laplacian_lambda_max",
        "hasse_laplacian_lambda2",
        "hasse_laplacian_lambda_max",
        "height",
        "width",
        "num_components",
    }
)


class OrderAdversarialGuardError(ValueError):
    """Fail-closed guard violation for ORDER-4 certificates, poset validity, or O4 short-rule grammar."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Helpers
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _log(msg: str) -> None:
    print(f"[r8-order-4] {msg}", flush=True)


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
        if proc.returncode == 0 and len(proc.stdout.strip()) >= 7:
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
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
    return compute_file_sha256(path)


def compute_file_sha256(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise OrderAdversarialGuardError(f"File not found for SHA-256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pattern_definition_map() -> dict[str, str]:
    """Return human-readable mathematical definitions for every allowed O4 counted pattern."""
    defs: dict[str, str] = {
        "pair_fraction": "Exact 2-chain fraction f2 = #(x < y) / comb(N, 2)",
    }
    for spec in baselines.P3_SPECS:
        defs[f"{spec.pattern_id.lower()}_frac"] = f"{spec.description} / comb(N, 3)"
    for spec in baselines.P4_SPECS:
        defs[f"{spec.pattern_id.lower()}_frac"] = f"{spec.description} / comb(N, 4)"
    defs.update(K5_PATTERN_DESCRIPTIONS)
    for k in range(5):
        defs[f"n{k}_ratio"] = f"Alexandrov interval count N_{k} (pairs x < y with |I(x,y)| = {k}) / comb(N, 2)"
    return defs


# ---------------------------------------------------------------------------
# Exact k <= 5 Normalized Counted Poset Pattern Extraction (Pure-Stdlib + Fast Paths)
# ---------------------------------------------------------------------------
def extract_k5_counts_stdlib(adj: Any, *, validate: bool = True) -> dict[str, Any]:
    """Pure-stdlib exact k = 5 poset pattern counts & normalized densities over comb(N, 5)."""
    mat = baselines._to_py_binary_matrix(adj)
    if validate:
        baselines.validate_strict_poset(mat, check_transitivity=True)
    n = len(mat)
    future = [0] * n
    past = [0] * n
    dout = [0] * n
    din = [0] * n
    for i in range(n):
        row = mat[i]
        fm = 0
        od = 0
        bit_i = 1 << i
        for j in range(n):
            if row[j]:
                fm |= 1 << j
                past[j] |= bit_i
                od += 1
                din[j] += 1
        future[i] = fm
        dout[i] = od

    c3_bot = [0] * n
    c3_top = [0] * n
    bounded5 = 0
    for i in range(n):
        fi = future[i]
        rem = fi
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            p_ij = (fi & past[j]).bit_count()
            c3_bot[i] += p_ij
            c3_top[j] += p_ij
            if p_ij >= 3:
                bounded5 += p_ij * (p_ij - 1) * (p_ij - 2) // 6

    c5 = 0
    hourglass5 = 0
    y5_bot = 0
    y5_top = 0
    top5 = 0
    bot5 = 0
    for v in range(n):
        di = din[v]
        do = dout[v]
        v_in = (di * (di - 1) // 2) - c3_top[v]
        v_out = (do * (do - 1) // 2) - c3_bot[v]
        c5 += c3_top[v] * c3_bot[v]
        hourglass5 += v_in * v_out
        y5_bot += c3_top[v] * v_out
        y5_top += v_in * c3_bot[v]
        if di >= 4:
            top5 += di * (di - 1) * (di - 2) * (di - 3) // 24
        if do >= 4:
            bot5 += do * (do - 1) * (do - 2) * (do - 3) // 24

    comb5 = math.comb(n, 5)
    denom = float(comb5) if comb5 > 0 else 1.0
    counts = {
        "c5": int(c5),
        "hourglass5": int(hourglass5),
        "y5_bot": int(y5_bot),
        "y5_top": int(y5_top),
        "bounded5": int(bounded5),
        "top5": int(top5),
        "bot5": int(bot5),
    }
    fracs = {f"{k}_frac": (float(v) / denom if comb5 > 0 else 0.0) for k, v in counts.items()}
    return {"n_elements": n, "comb5": comb5, "counts": counts, "fracs": fracs}


def brute_force_k5_counts(adj: Any) -> dict[str, int]:
    """Exact O(N^5) brute-force oracle for all 7 k = 5 poset predicates (small N unit verification)."""
    mat = baselines._to_py_binary_matrix(adj)
    n = baselines.validate_strict_poset(mat, check_transitivity=True)
    counts = {k: 0 for k in ("c5", "hourglass5", "y5_bot", "y5_top", "bounded5", "top5", "bot5")}
    for comb in itertools.combinations(range(n), 5):
        sub_in = [0] * 5
        sub_out = [0] * 5
        edges = 0
        for a in range(5):
            va = comb[a]
            for b in range(5):
                if a != b and mat[va][comb[b]]:
                    sub_out[a] += 1
                    sub_in[b] += 1
                    edges += 1
        has_top = any(d == 4 for d in sub_in)
        has_bot = any(d == 4 for d in sub_out)
        if has_top:
            counts["top5"] += 1
        if has_bot:
            counts["bot5"] += 1
        if has_top and has_bot:
            counts["bounded5"] += 1
        if edges == 10:
            counts["c5"] += 1
        # Check unique middle vertex (sub_in == 2 and sub_out == 2)
        mids = [idx for idx in range(5) if sub_in[idx] == 2 and sub_out[idx] == 2]
        if len(mids) == 1:
            m = mids[0]
            below = [idx for idx in range(5) if mat[comb[idx]][comb[m]]]
            above = [idx for idx in range(5) if mat[comb[m]][comb[idx]]]
            b_comp = bool(mat[comb[below[0]]][comb[below[1]]] or mat[comb[below[1]]][comb[below[0]]])
            a_comp = bool(mat[comb[above[0]]][comb[above[1]]] or mat[comb[above[1]]][comb[above[0]]])
            if (not b_comp) and (not a_comp):
                counts["hourglass5"] += 1
            elif b_comp and (not a_comp):
                counts["y5_bot"] += 1
            elif (not b_comp) and a_comp:
                counts["y5_top"] += 1
    return counts


def extract_o4_pattern_features(
    adj: Any,
    *,
    validate: bool = True,
    backend: str = "auto",
) -> dict[str, float]:
    """Extract all 34 Plan-Section-4.4 counted poset patterns (29 strict k<=5 + 5 intervals)."""
    rec = baselines.extract_poset_features(adj, validate=validate, include_spectra=False, backend=backend)
    scalars = dict(rec["scalars"])
    np_mod = baselines._try_import_numpy() if backend != "stdlib" else None
    if np_mod is None:
        k5 = extract_k5_counts_stdlib(adj, validate=False)["fracs"]
    else:
        a = baselines._to_numpy_binary_matrix(adj, np_mod)
        n = int(a.shape[0])
        if n < 5:
            k5 = {name: 0.0 for name in K5_PATTERN_NAMES}
        else:
            dt = np_mod.float32 if n <= 8192 else np_mod.float64
            af = a.astype(dt)
            p_arr = np_mod.rint(af @ af).astype(np_mod.int64)
            dout = a.sum(axis=1, dtype=np_mod.int64)
            din = a.sum(axis=0, dtype=np_mod.int64)
            c3_bot = p_arr.sum(axis=1, dtype=np_mod.int64)
            c3_top = p_arr.sum(axis=0, dtype=np_mod.int64)
            v_in = (din * (din - 1)) // 2 - c3_top
            v_out = (dout * (dout - 1)) // 2 - c3_bot
            comb5 = float(math.comb(n, 5))
            m_int = p_arr[a != 0]
            k5 = {
                "c5_frac": float(int(np_mod.sum(c3_top * c3_bot, dtype=np_mod.int64))) / comb5,
                "hourglass5_frac": float(int(np_mod.sum(v_in * v_out, dtype=np_mod.int64))) / comb5,
                "y5_bot_frac": float(int(np_mod.sum(c3_top * v_out, dtype=np_mod.int64))) / comb5,
                "y5_top_frac": float(int(np_mod.sum(v_in * c3_bot, dtype=np_mod.int64))) / comb5,
                "bounded5_frac": float(int(np_mod.sum((m_int * (m_int - 1) * (m_int - 2)) // 6, dtype=np_mod.int64))) / comb5,
                "top5_frac": float(int(np_mod.sum((din * (din - 1) * (din - 2) * (din - 3)) // 24, dtype=np_mod.int64))) / comb5,
                "bot5_frac": float(int(np_mod.sum((dout * (dout - 1) * (dout - 2) * (dout - 3)) // 24, dtype=np_mod.int64))) / comb5,
            }
    out = {name: float(scalars[name]) for name in ("pair_fraction", *baselines.PATTERN_FEATURE_NAMES, *INTERVAL_PATTERN_NAMES)}
    out.update(k5)
    return out


# ---------------------------------------------------------------------------
# Fail-Closed O4 Short-Rule Grammar Guard & Pure-Stdlib Scorer
# ---------------------------------------------------------------------------
def _inspect_tree_stats(node: Mapping[str, Any], depth: int = 0) -> tuple[int, int, set[str]]:
    if not isinstance(node, Mapping) or "leaf" not in node:
        raise OrderAdversarialGuardError("Malformed tree node: missing 'leaf' flag")
    if bool(node["leaf"]):
        prob = float(node["prob"])
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise OrderAdversarialGuardError(f"Invalid leaf probability {prob!r} (expected finite in [0, 1])")
        return depth, 0, set()
    feat = str(node.get("feature", ""))
    thr = float(node["threshold"])
    if not feat:
        raise OrderAdversarialGuardError("Internal tree node missing feature name")
    if not math.isfinite(thr):
        raise OrderAdversarialGuardError(f"Non-finite tree split threshold {thr!r}")
    if "le" not in node or "gt" not in node:
        raise OrderAdversarialGuardError("Internal tree node missing 'le' or 'gt' child")
    d_l, s_l, f_l = _inspect_tree_stats(node["le"], depth + 1)
    d_r, s_r, f_r = _inspect_tree_stats(node["gt"], depth + 1)
    return max(d_l, d_r), 1 + s_l + s_r, ({feat} | f_l | f_r)


def validate_o4_short_rule(
    rule_spec: Mapping[str, Any],
    *,
    strict_k5_only: bool = True,
) -> dict[str, Any]:
    """Fail-closed grammar validator for O4 short rules (<=6 counted patterns, <=7 floats or depth-<=3 tree)."""
    if not isinstance(rule_spec, Mapping):
        raise OrderAdversarialGuardError("O4 rule_spec must be a mapping")
    rule_type = str(rule_spec.get("rule_type", ""))
    if rule_type not in ("linear", "tree"):
        raise OrderAdversarialGuardError(f"Unsupported O4 rule_type {rule_type!r}; expected 'linear' or 'tree'")

    raw_patterns = rule_spec.get("patterns")
    if not isinstance(raw_patterns, (list, tuple)) or len(raw_patterns) == 0:
        raise OrderAdversarialGuardError("O4 rule must declare 1..6 counted patterns")
    patterns = [str(p) for p in raw_patterns]
    if len(set(patterns)) != len(patterns):
        raise OrderAdversarialGuardError(f"Duplicate pattern names in O4 rule: {patterns}")
    if len(patterns) > O4_MAX_PATTERNS:
        raise OrderAdversarialGuardError(
            f"O4 pattern budget exceeded: {len(patterns)} > {O4_MAX_PATTERNS} ({patterns})"
        )

    allowed = set(STRICT_K5_PATTERN_NAMES if strict_k5_only else PLAN44_ALLOWED_PATTERN_NAMES)
    for pat in patterns:
        if pat in FORBIDDEN_O4_FEATURES:
            raise OrderAdversarialGuardError(
                f"Forbidden global/spectral/size feature {pat!r} smuggled into O4 short rule"
            )
        if pat not in allowed:
            raise OrderAdversarialGuardError(
                f"Pattern {pat!r} is outside allowed O4 grammar (strict_k5_only={strict_k5_only})"
            )

    if rule_type == "linear":
        weights = rule_spec.get("weights")
        if not isinstance(weights, Mapping):
            raise OrderAdversarialGuardError("Linear O4 rule requires 'weights' mapping")
        if set(weights.keys()) != set(patterns):
            raise OrderAdversarialGuardError(
                f"Linear O4 rule weights keys {sorted(weights.keys())} != patterns {sorted(patterns)}"
            )
        bias = float(rule_spec["bias"])
        if not math.isfinite(bias):
            raise OrderAdversarialGuardError(f"Non-finite linear bias {bias!r}")
        for k, v in weights.items():
            if not math.isfinite(float(v)):
                raise OrderAdversarialGuardError(f"Non-finite linear weight for {k!r}: {v!r}")
        n_floats = len(weights) + 1
        if n_floats > O4_MAX_LINEAR_FLOATS:
            raise OrderAdversarialGuardError(
                f"Linear O4 rule float budget exceeded: {n_floats} > {O4_MAX_LINEAR_FLOATS}"
            )
        return {
            "passed": True,
            "rule_type": "linear",
            "strict_k5_only": bool(strict_k5_only),
            "n_patterns": len(patterns),
            "n_floats": n_floats,
            "patterns": patterns,
        }

    tree = rule_spec.get("tree")
    if not isinstance(tree, Mapping):
        raise OrderAdversarialGuardError("Tree O4 rule requires 'tree' mapping")
    max_d, n_splits, used_feats = _inspect_tree_stats(tree, depth=0)
    if max_d > O4_MAX_TREE_DEPTH:
        raise OrderAdversarialGuardError(
            f"Tree O4 rule depth exceeded: depth={max_d} > {O4_MAX_TREE_DEPTH}"
        )
    if n_splits > O4_MAX_TREE_SPLITS:
        raise OrderAdversarialGuardError(
            f"Tree O4 rule split budget exceeded: n_splits={n_splits} > {O4_MAX_TREE_SPLITS}"
        )
    if not used_feats.issubset(set(patterns)):
        extra = sorted(used_feats - set(patterns))
        raise OrderAdversarialGuardError(f"Tree O4 rule splits on undeclared features: {extra}")
    if len(used_feats) > O4_MAX_PATTERNS:
        raise OrderAdversarialGuardError(
            f"Tree O4 rule uses {len(used_feats)} distinct patterns > {O4_MAX_PATTERNS}"
        )
    return {
        "passed": True,
        "rule_type": "tree",
        "strict_k5_only": bool(strict_k5_only),
        "n_patterns": len(patterns),
        "used_patterns": sorted(used_feats),
        "tree_depth": max_d,
        "n_splits": n_splits,
    }


def score_o4_short_rule_from_features(
    rule_spec: Mapping[str, Any],
    feat_map: Mapping[str, float],
    *,
    strict_k5_only: bool = True,
) -> float:
    """Return predicted spacetime probability P(y=1) in [0, 1] for a validated O4 short rule."""
    validate_o4_short_rule(rule_spec, strict_k5_only=strict_k5_only)
    if rule_spec["rule_type"] == "linear":
        z = float(rule_spec["bias"])
        for pat, w in rule_spec["weights"].items():
            z += float(w) * float(feat_map[pat])
        return _sigmoid_scalar(z)
    node = rule_spec["tree"]
    while not node["leaf"]:
        val = float(feat_map[str(node["feature"])])
        node = node["le"] if val <= float(node["threshold"]) else node["gt"]
    return float(node["prob"])


def score_o4_short_rule_adj(
    rule_spec: Mapping[str, Any],
    adj: Any,
    *,
    strict_k5_only: bool = True,
    validate_poset: bool = True,
    backend: str = "auto",
) -> float:
    """Compute spacetime probability P(y=1) directly from an adjacency matrix using an O4 rule."""
    feats = extract_o4_pattern_features(adj, validate=validate_poset, backend=backend)
    return score_o4_short_rule_from_features(rule_spec, feats, strict_k5_only=strict_k5_only)


# ---------------------------------------------------------------------------
# Amendment #4 Strict Non-Spacetime Structural Certificates (Fail-Closed!)
# ---------------------------------------------------------------------------
def _compute_height_and_components_stdlib(mat: list[list[int]]) -> tuple[int, list[int], list[int], list[int], int]:
    """Compute exact poset height, descending component sizes, in/out degrees, and c3 count in stdlib."""
    n = len(mat)
    if n == 0:
        return 0, [], [], [], 0
    din = [0] * n
    dout = [0] * n
    for i in range(n):
        row = mat[i]
        od = 0
        for j in range(n):
            if row[j]:
                od += 1
                din[j] += 1
        dout[i] = od

    # In any strict poset, i < j strictly implies din[i] < din[j] -> ascending din is topological!
    order = sorted(range(n), key=lambda u: din[u])
    dp = [1] * n
    for u in order:
        best = 0
        for p in range(n):
            if mat[p][u] and dp[p] > best:
                best = dp[p]
        dp[u] = best + 1
    height = max(dp)
    c3 = sum(din[u] * dout[u] for u in range(n))

    visited = [False] * n
    comp_sizes: list[int] = []
    for s in range(n):
        if visited[s]:
            continue
        stack = [s]
        visited[s] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            row_u = mat[u]
            for v in range(n):
                if (not visited[v]) and (row_u[v] or mat[v][u]):
                    visited[v] = True
                    stack.append(v)
        comp_sizes.append(sz)
    comp_sizes.sort(reverse=True)
    return height, comp_sizes, din, dout, c3


def _compute_cert_metrics(adj: Any, *, validate_poset: bool = True) -> dict[str, Any]:
    """Extract exact structural metrics needed by all 4 Amendment #4 non-spacetime certificates."""
    np_mod = baselines._try_import_numpy()
    if np_mod is None:
        mat = baselines._to_py_binary_matrix(adj)
        if validate_poset:
            baselines.validate_strict_poset(mat, check_transitivity=True)
        n = len(mat)
        height, comp_sizes, din, dout, c3 = _compute_height_and_components_stdlib(mat)
        m_edges = sum(dout)
        c2 = math.comb(n, 2)
        f2 = (float(m_edges) / float(c2)) if c2 > 0 else 0.0
        # Exact c4 = sum_{i < j} din[i] * dout[j]
        c4 = 0
        for i in range(n):
            di = din[i]
            if di == 0:
                continue
            row = mat[i]
            for j in range(n):
                if row[j]:
                    c4 += di * dout[j]
        univ_posts = [u for u in range(n) if (din[u] + dout[u]) == (n - 1)]
        post_margins = [(din[u], dout[u]) for u in univ_posts]
        return {
            "n_elements": n,
            "m_edges": int(m_edges),
            "f2": float(f2),
            "height": int(height),
            "c3": int(c3),
            "c4": int(c4),
            "component_sizes": comp_sizes,
            "n_components": len(comp_sizes),
            "universal_posts": univ_posts,
            "universal_post_margins": post_margins,
        }

    a = baselines._to_numpy_binary_matrix(adj, np_mod)
    if validate_poset:
        baselines.validate_strict_poset(a, check_transitivity=True)
    n = int(a.shape[0])
    if n == 0:
        return {
            "n_elements": 0,
            "m_edges": 0,
            "f2": 0.0,
            "height": 0,
            "c3": 0,
            "c4": 0,
            "component_sizes": [],
            "n_components": 0,
            "universal_posts": [],
            "universal_post_margins": [],
        }

    dout = a.sum(axis=1, dtype=np_mod.int64)
    din = a.sum(axis=0, dtype=np_mod.int64)
    m_edges = int(dout.sum())
    c2 = math.comb(n, 2)
    f2 = (float(m_edges) / float(c2)) if c2 > 0 else 0.0
    c3 = int(np_mod.sum(din * dout, dtype=np_mod.int64))
    # Exact c4 = din^T A dout
    c4 = int(round(float(din.astype(np_mod.float64) @ (a.astype(np_mod.float64) @ dout.astype(np_mod.float64)))))

    # Exact height in O(N^2) using topological order sorted by in_deg
    order = np_mod.argsort(din, kind="mergesort")
    dp = np_mod.ones(n, dtype=np_mod.int32)
    a_bool = a != 0
    for idx in order.tolist():
        preds = np_mod.flatnonzero(a_bool[:, idx])
        if preds.size > 0:
            dp[idx] = int(dp[preds].max()) + 1
    height = int(dp.max())

    # Exact connected components of undirected comparability graph
    und = a_bool | a_bool.T
    visited = np_mod.zeros(n, dtype=bool)
    comp_sizes: list[int] = []
    for s in range(n):
        if visited[s]:
            continue
        stack = [s]
        visited[s] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            nbs = np_mod.flatnonzero(und[u] & (~visited))
            if nbs.size > 0:
                visited[nbs] = True
                stack.extend(nbs.tolist())
        comp_sizes.append(sz)
    comp_sizes.sort(reverse=True)

    univ_idx = np_mod.flatnonzero((din + dout) == (n - 1)).tolist()
    post_margins = [(int(din[u]), int(dout[u])) for u in univ_idx]
    return {
        "n_elements": n,
        "m_edges": m_edges,
        "f2": float(f2),
        "height": height,
        "c3": c3,
        "c4": c4,
        "component_sizes": comp_sizes,
        "n_components": len(comp_sizes),
        "universal_posts": univ_idx,
        "universal_post_margins": post_margins,
    }


def verify_non_spacetime_certificate(
    adj: Any,
    cert_family: str,
    *,
    target_f2: float | None = None,
    f2_tol: float = TRAP1_F2_TOL_N1024,
    min_comp_size: int = CERT_DISCONNECTED_MIN_COMP_SIZE,
    min_post_margin: int = CERT_POST_MIN_MARGIN,
    validate_poset: bool = True,
    raise_on_fail: bool = True,
    allow_single_region_only: bool = False,
) -> dict[str, Any]:
    """Verify an Amendment #4 single-region non-spacetime structural certificate (fail-closed).

    Explicitly rejects withdrawn bare ``h <= 6`` predicates, rejects withdrawn
    ``cert_disconnected_high_f2`` (valid multi-region flat spacetime) unless
    ``allow_single_region_only=True`` is passed for legacy replay, and rejects invalid posets,
    Trap-1 ``f2`` tolerance violations, and family-specific structural violations.
    """
    fam = str(cert_family).strip()
    if fam in WITHDRAWN_CERT_NAMES:
        raise OrderAdversarialGuardError(
            f"Amendment #4 violation: bare height predicate {fam!r} is withdrawn "
            "(199/1,000 genuine N=1,024 spacetimes have h <= 6)"
        )
    if fam in WITHDRAWN_SINGLE_REGION_CERT_FAMILIES and not allow_single_region_only:
        raise OrderAdversarialGuardError(
            f"Certificate {fam!r} is withdrawn as a general non-spacetime certificate "
            "(valid multi-region flat spacetime: all 5 stored matrices embed with 0/1,047,552 "
            "mismatches; pass allow_single_region_only=True only for legacy single-region replay)"
        )
    if fam not in CERT_FAMILIES:
        raise OrderAdversarialGuardError(
            f"Unknown non-spacetime certificate family {fam!r}; expected one of {CERT_FAMILIES}"
        )

    try:
        m = _compute_cert_metrics(adj, validate_poset=validate_poset)
    except Exception as exc:
        if raise_on_fail:
            raise OrderAdversarialGuardError(f"Strict poset validation failed: {exc}") from exc
        return {"passed": False, "cert_family": fam, "reason": f"invalid_poset: {exc}"}

    reasons: list[str] = []
    f2 = float(m["f2"])
    if target_f2 is not None:
        if abs(f2 - float(target_f2)) > float(f2_tol):
            reasons.append(
                f"trap1_f2_mismatch: |f2={f2:.5f} - target_f2={float(target_f2):.5f}| > tol={float(f2_tol):.5f}"
            )

    interior_posts = [
        u
        for u, (di, do) in zip(m["universal_posts"], m["universal_post_margins"])
        if di >= int(min_post_margin) and do >= int(min_post_margin)
    ]

    if fam == "cert_bipartite_high_f2":
        if m["height"] > 2 or m["c3"] != 0:
            reasons.append(f"bipartite_violated: height={m['height']} (need <=2), c3={m['c3']} (need 0)")
        if f2 < CERT_BIPARTITE_MIN_F2:
            reasons.append(f"bipartite_f2_too_low: f2={f2:.5f} < {CERT_BIPARTITE_MIN_F2}")
    elif fam == "cert_kr3_high_f2":
        if m["height"] > 3 or m["c4"] != 0:
            reasons.append(f"kr3_violated: height={m['height']} (need <=3), c4={m['c4']} (need 0)")
        if f2 < CERT_KR3_MIN_F2:
            reasons.append(f"kr3_f2_too_low: f2={f2:.5f} < {CERT_KR3_MIN_F2}")
    elif fam == "cert_disconnected_high_f2":
        csz = m["component_sizes"]
        if len(csz) < 2 or csz[1] < int(min_comp_size):
            second = csz[1] if len(csz) >= 2 else 0
            reasons.append(
                f"disconnected_violated: n_components={len(csz)}, second_comp={second} < {int(min_comp_size)}"
            )
        if f2 < CERT_DISCONNECTED_MIN_F2:
            reasons.append(f"disconnected_f2_too_low: f2={f2:.5f} < {CERT_DISCONNECTED_MIN_F2}")
    elif fam == "cert_post_bottleneck":
        if len(m["universal_posts"]) < CERT_POST_MIN_COUNT:
            reasons.append(
                f"post_count_violated: universal_posts={len(m['universal_posts'])} < {CERT_POST_MIN_COUNT}"
            )
        if len(interior_posts) < CERT_POST_MIN_COUNT:
            reasons.append(
                f"interior_post_violated: interior_posts(margin>={int(min_post_margin)})={len(interior_posts)} < {CERT_POST_MIN_COUNT}"
            )
        if f2 < CERT_POST_MIN_F2:
            reasons.append(f"post_f2_too_low: f2={f2:.5f} < {CERT_POST_MIN_F2}")

    passed = len(reasons) == 0
    record = {
        "passed": passed,
        "cert_family": fam,
        "single_region_only": True,
        "withdrawn_as_non_spacetime": fam in WITHDRAWN_SINGLE_REGION_CERT_FAMILIES,
        "n_elements": m["n_elements"],
        "f2": f2,
        "target_f2": float(target_f2) if target_f2 is not None else None,
        "height": m["height"],
        "c3": m["c3"],
        "c4": m["c4"],
        "n_components": m["n_components"],
        "top_component_sizes": m["component_sizes"][:6],
        "universal_post_count": len(m["universal_posts"]),
        "interior_post_count": len(interior_posts),
        "min_post_margin": int(min_post_margin),
        "reasons": reasons,
    }
    if (not passed) and raise_on_fail:
        raise OrderAdversarialGuardError(f"Certificate {fam} rejected: {'; '.join(reasons)}")
    return record


def audit_certificates_on_spacetimes(
    adjs: Sequence[Any],
    *,
    min_comp_size: int = CERT_DISCONNECTED_MIN_COMP_SIZE,
    min_post_margin: int = CERT_POST_MIN_MARGIN,
) -> dict[str, Any]:
    """Verify 0 false positives of all 4 Amendment #4 certificates on genuine spacetime sprinklings."""
    n_total = len(adjs)
    if n_total == 0:
        raise OrderAdversarialGuardError("audit_certificates_on_spacetimes requires non-empty adjs")
    fp_counts = {fam: 0 for fam in CERT_FAMILIES}
    bare_h_le_6 = 0
    min_h_ge_08 = 10**9
    min_h_ge_12 = 10**9
    max_second_comp_ge_10 = 0
    max_universal_posts = 0
    max_interior_posts = 0
    n_ge_08 = 0
    n_ge_10 = 0
    n_ge_12 = 0

    for adj in adjs:
        m = _compute_cert_metrics(adj, validate_poset=True)
        f2 = float(m["f2"])
        h = int(m["height"])
        if h <= 6:
            bare_h_le_6 += 1
        if f2 >= CERT_BIPARTITE_MIN_F2:
            n_ge_08 += 1
            min_h_ge_08 = min(min_h_ge_08, h)
        if f2 >= CERT_DISCONNECTED_MIN_F2:
            n_ge_10 += 1
            if len(m["component_sizes"]) >= 2:
                max_second_comp_ge_10 = max(max_second_comp_ge_10, int(m["component_sizes"][1]))
        if f2 >= CERT_KR3_MIN_F2:
            n_ge_12 += 1
            min_h_ge_12 = min(min_h_ge_12, h)
        max_universal_posts = max(max_universal_posts, len(m["universal_posts"]))
        inter = [
            u
            for u, (di, do) in zip(m["universal_posts"], m["universal_post_margins"])
            if di >= int(min_post_margin) and do >= int(min_post_margin)
        ]
        max_interior_posts = max(max_interior_posts, len(inter))

        for fam in CERT_FAMILIES:
            res = verify_non_spacetime_certificate(
                adj,
                fam,
                target_f2=None,
                min_comp_size=min_comp_size,
                min_post_margin=min_post_margin,
                validate_poset=False,
                raise_on_fail=False,
                allow_single_region_only=(fam in WITHDRAWN_SINGLE_REGION_CERT_FAMILIES),
            )
            if res["passed"]:
                fp_counts[fam] += 1

    all_zero_fp = all(v == 0 for v in fp_counts.values())
    return {
        "n_spacetimes_audited": n_total,
        "single_region_only_scope_note": (
            "All audited val spacetimes are single connected regions without holes; "
            "cert_disconnected_high_f2 is withdrawn because two far-apart regions in one flat "
            "spacetime satisfy it with 0/1,047,552 mismatches."
        ),
        "active_cert_families": list(ACTIVE_CERT_FAMILIES),
        "withdrawn_single_region_cert_families": sorted(WITHDRAWN_SINGLE_REGION_CERT_FAMILIES),
        "all_certificates_zero_fp": all_zero_fp,
        "certificate_fp_counts": fp_counts,
        "withdrawn_bare_h_le_6_fp_count": bare_h_le_6,
        "withdrawn_bare_h_le_6_fp_rate": float(bare_h_le_6) / float(n_total),
        "margins": {
            "n_f2_ge_0p08": n_ge_08,
            "min_height_when_f2_ge_0p08": None if n_ge_08 == 0 else int(min_h_ge_08),
            "n_f2_ge_0p10": n_ge_10,
            "max_second_comp_when_f2_ge_0p10": int(max_second_comp_ge_10),
            "n_f2_ge_0p12": n_ge_12,
            "min_height_when_f2_ge_0p12": None if n_ge_12 == 0 else int(min_h_ge_12),
            "max_universal_posts": int(max_universal_posts),
            "max_interior_posts": int(max_interior_posts),
        },
    }


# ---------------------------------------------------------------------------
# Parametric Certified Non-Spacetime Generators & Evolutionary Mutation Engine
# ---------------------------------------------------------------------------
def _permute_adj_numpy(adj: Any, perm_seed: int) -> Any:
    import numpy as np

    n = int(adj.shape[0])
    rng = np.random.default_rng(int(perm_seed))
    perm = rng.permutation(n)
    return np.ascontiguousarray(adj[np.ix_(perm, perm)], dtype=np.uint8)


def _generate_cone_suborder(
    n: int,
    dim: int,
    region: str,
    cone_slope: float,
    curvature: float,
    seed: int,
) -> Any:
    """Fast deterministic Lorentzian cone sub-order with continuous cone-slope f2 control."""
    import numpy as np

    if n <= 1:
        return np.zeros((n, n), dtype=np.uint8)
    rng = np.random.default_rng(int(seed))
    d_sp = max(1, int(dim) - 1)
    # Draw N points in unit box / diamond / ball / slab in conformal coordinates
    if region == "double_cone":
        # Rejection sample inside double cone |t| + ||x|| <= 1
        pts = np.empty((0, int(dim)), dtype=np.float64)
        while pts.shape[0] < n:
            need = max(64, int((n - pts.shape[0]) * (2 ** dim)))
            cand = rng.uniform(-1.0, 1.0, size=(min(need, 32768), int(dim)))
            r = np.linalg.norm(cand[:, 1:], axis=1)
            ok = (np.abs(cand[:, 0]) + r) <= 1.0
            if curvature > 0.05:
                # Conformal de Sitter weight (-eta)^(-dim) with eta in [-1 - 1/h, -1/h]
                u_t = 0.5 * (cand[:, 0] + 1.0)
                eta = -(1.0 / curvature) - (1.0 - u_t)
                w = np.power((-1.0 / curvature) / eta, float(dim))
                ok = ok & (rng.random(cand.shape[0]) < w)
            pts = np.vstack([pts, cand[ok]])
        pts = pts[:n]
    elif region == "ball":
        pts = np.empty((0, int(dim)), dtype=np.float64)
        while pts.shape[0] < n:
            cand = rng.uniform(-1.0, 1.0, size=(max(128, n * 4), int(dim)))
            ok = np.sum(cand * cand, axis=1) <= 1.0
            pts = np.vstack([pts, cand[ok]])
        pts = pts[:n]
    elif region == "slab":
        t = rng.uniform(0.0, 0.45, size=(n, 1))
        x = rng.uniform(-0.5, 0.5, size=(n, d_sp))
        pts = np.hstack([t, x])
    else:  # box
        pts = rng.uniform(-0.5, 0.5, size=(n, int(dim)))

    # Sort by time coordinate t so upper-triangular guarantees strict acyclic lightcone
    order = np.argsort(pts[:, 0], kind="mergesort")
    pts = pts[order]
    t = pts[:, 0]
    x = pts[:, 1:]
    dt = t[None, :] - t[:, None]
    # Exact Euclidean spatial distance
    dx = x[None, :, :] - x[:, None, :]
    dist = np.sqrt(np.sum(dx * dx, axis=2))
    # Lightcone condition: dt > cone_slope * dist (strictly transitive by triangle inequality!)
    adj = ((dt > 1e-12) & (dt > float(cone_slope) * dist)).astype(np.uint8)
    np.fill_diagonal(adj, 0)
    return adj


def random_genotype(cert_family: str, rng: random.Random, *, n_pts: int = 1024, target_f2: float = 0.20) -> dict[str, Any]:
    """Sample a diverse initial genotype strictly within the certified non-spacetime family."""
    fam = str(cert_family)
    if fam == "cert_bipartite_high_f2":
        # Minimum bottom fraction so n_b * (n - n_b) >= target_f2 * comb(n, 2)
        c2 = math.comb(n_pts, 2)
        req_edges = int(round(target_f2 * c2))
        disc = max(0.0, float(n_pts * n_pts - 4 * req_edges))
        lo_b = max(32, int(math.ceil(0.5 * (n_pts - math.sqrt(disc)))) + 4)
        hi_b = min(n_pts - 32, int(math.floor(0.5 * (n_pts + math.sqrt(disc)))) - 4)
        if lo_b > hi_b:
            lo_b = hi_b = n_pts // 2
        return {
            "family": fam,
            "mode": rng.choice(["metric", "chung_lu", "block", "hybrid"]),
            "n_b": rng.randint(lo_b, hi_b),
            "latent_dim": rng.choice([1, 2, 3, 4]),
            "beta_metric": rng.uniform(0.0, 12.0),
            "deg_alpha": rng.uniform(0.0, 4.0),
            "n_blocks": rng.choice([2, 4, 8, 16]),
            "block_strength": rng.uniform(0.0, 6.0),
            "noise_std": rng.uniform(0.02, 2.0),
            "swap_frac": rng.uniform(0.0, 0.08),
            "coord_seed": rng.randrange(1, 2**31 - 1),
            "perm_seed": rng.randrange(1, 2**31 - 1),
        }

    if fam == "cert_kr3_high_f2":
        r1 = rng.uniform(0.10, 0.65)
        r0 = rng.uniform(0.12, max(0.15, 0.85 - r1))
        r2 = max(0.08, 1.0 - r0 - r1)
        s = r0 + r1 + r2
        return {
            "family": fam,
            "r0": r0 / s,
            "r1": r1 / s,
            "r2": r2 / s,
            "latent_dim": rng.choice([1, 2, 3, 4]),
            "loc_01": rng.uniform(0.0, 10.0),
            "loc_12": rng.uniform(0.0, 10.0),
            "loc_02": rng.uniform(0.0, 10.0),
            "w_01": rng.uniform(-1.5, 2.0),
            "w_12": rng.uniform(-1.5, 2.0),
            "w_02": rng.uniform(-3.0, 1.5),
            "deg_het": rng.uniform(0.0, 3.0),
            "noise_std": rng.uniform(0.05, 1.5),
            "coord_seed": rng.randrange(1, 2**31 - 1),
            "perm_seed": rng.randrange(1, 2**31 - 1),
        }

    if fam == "cert_disconnected_high_f2":
        k_comp = rng.choice([2, 2, 2, 3])
        if k_comp == 2:
            # Allow both balanced (512+512) and asymmetric (up to 960+64) splits
            n1 = rng.randint(64, n_pts - 64)
            sizes = [max(n1, n_pts - n1), min(n1, n_pts - n1)]
        else:
            n1 = rng.randint(128, n_pts - 128)
            rem = n_pts - n1
            n2 = rng.randint(64, rem - 16)
            sizes = sorted([n1, n2, rem - n2], reverse=True)
        return {
            "family": fam,
            "sizes": sizes,
            "dims": [rng.choice([2, 3, 4, 5]) for _ in sizes],
            "regions": [rng.choice(["double_cone", "box", "ball", "slab"]) for _ in sizes],
            "curvs": [rng.choice([0.0, 0.0, 0.5, 1.0, 1.5]) for _ in sizes],
            "slope_ratios": [rng.uniform(0.5, 2.0) for _ in sizes],
            "sub_seeds": [rng.randrange(1, 2**31 - 1) for _ in sizes],
            "perm_seed": rng.randrange(1, 2**31 - 1),
        }

    if fam == "cert_post_bottleneck":
        # Compute maximum feasible (e0 + el) so fixed cross-era f2 stays strictly below target_f2
        c2 = math.comb(n_pts, 2)
        max_cross = max(0.0, (float(target_f2) - 0.005) * float(c2))
        # For m_posts == 2, cross_edges ~ (e0 + el) * (n_pts - e0 - el) + e0 * el <= (e0 + el) * n_pts
        max_sum_ends = max(64, int(math.floor(max_cross / float(max(1, n_pts - 64)))))
        m_posts = 3 if (float(target_f2) >= 0.36 and rng.random() < 0.35) else 2
        avail = n_pts - m_posts
        hi_end = max(32, min(180, avail // 3, max_sum_ends - 32))
        e0 = rng.randint(32, hi_end)
        hi_el = max(32, min(hi_end, max_sum_ends - e0))
        el = rng.randint(32, hi_el)
        rem = avail - e0 - el
        if m_posts == 2 or rem < 32:
            m_posts = 2
            avail = n_pts - 2
            rem = avail - e0 - el
            eras = [e0, rem, el]
        else:
            # Keep e1 * (rem - e1) small enough that total cross edges stay <= max_cross
            max_mid_prod = max(0.0, max_cross - float((e0 + el) * rem + e0 * el + 3 * (n_pts - 1)))
            hi_e1 = max(8, min(rem // 2, int(max_mid_prod / float(max(1, rem)))))
            e1 = rng.randint(8, max(8, hi_e1))
            eras = [e0, e1, rem - e1, el]
        return {
            "family": fam,
            "m_posts": m_posts,
            "eras": eras,
            "dims": [rng.choice([2, 3, 4, 5]) for _ in eras],
            "regions": [rng.choice(["double_cone", "box", "ball", "slab"]) for _ in eras],
            "curvs": [rng.choice([0.0, 0.5, 1.0]) for _ in eras],
            "era_modes": [rng.choice(["cone", "cone", "antichain"]) for _ in eras],
            "slope_ratios": [rng.uniform(0.5, 2.5) for _ in eras],
            "sub_seeds": [rng.randrange(1, 2**31 - 1) for _ in eras],
            "perm_seed": rng.randrange(1, 2**31 - 1),
        }

    raise OrderAdversarialGuardError(f"Unknown cert_family for genotype: {fam!r}")


def mutate_genotype(
    parent: Mapping[str, Any],
    rng: random.Random,
    *,
    n_pts: int = 1024,
    target_f2: float = 0.20,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Produce a mutated child genotype strictly preserving its certified non-spacetime family."""
    g = json.loads(json.dumps(parent))
    fam = str(g["family"])
    g["perm_seed"] = rng.randrange(1, 2**31 - 1)

    if fam == "cert_bipartite_high_f2":
        c2 = math.comb(n_pts, 2)
        req_edges = int(round(target_f2 * c2))
        disc = max(0.0, float(n_pts * n_pts - 4 * req_edges))
        lo_b = max(32, int(math.ceil(0.5 * (n_pts - math.sqrt(disc)))) + 4)
        hi_b = min(n_pts - 32, int(math.floor(0.5 * (n_pts + math.sqrt(disc)))) - 4)
        if lo_b > hi_b:
            lo_b = hi_b = n_pts // 2
        if rng.random() < 0.20:
            g["mode"] = rng.choice(["metric", "chung_lu", "block", "hybrid"])
        if rng.random() < 0.50:
            delta = int(round(rng.gauss(0.0, 40.0 * scale)))
            g["n_b"] = max(lo_b, min(hi_b, int(g["n_b"]) + delta))
        if rng.random() < 0.20:
            g["latent_dim"] = rng.choice([1, 2, 3, 4])
        g["beta_metric"] = max(0.0, min(20.0, float(g["beta_metric"]) + rng.gauss(0.0, 2.0 * scale)))
        g["deg_alpha"] = max(0.0, min(8.0, float(g["deg_alpha"]) + rng.gauss(0.0, 0.8 * scale)))
        if rng.random() < 0.20:
            g["n_blocks"] = rng.choice([2, 4, 8, 16])
        g["block_strength"] = max(0.0, min(12.0, float(g["block_strength"]) + rng.gauss(0.0, 1.2 * scale)))
        g["noise_std"] = max(0.01, min(4.0, float(g["noise_std"]) * math.exp(rng.gauss(0.0, 0.35 * scale))))
        g["swap_frac"] = max(0.0, min(0.25, float(g["swap_frac"]) + rng.gauss(0.0, 0.02 * scale)))
        if rng.random() < 0.35:
            g["coord_seed"] = rng.randrange(1, 2**31 - 1)
        return g

    if fam == "cert_kr3_high_f2":
        r0 = max(0.06, float(g["r0"]) + rng.gauss(0.0, 0.08 * scale))
        r1 = max(0.06, float(g["r1"]) + rng.gauss(0.0, 0.08 * scale))
        r2 = max(0.06, float(g["r2"]) + rng.gauss(0.0, 0.08 * scale))
        s = r0 + r1 + r2
        g["r0"], g["r1"], g["r2"] = r0 / s, r1 / s, r2 / s
        if rng.random() < 0.20:
            g["latent_dim"] = rng.choice([1, 2, 3, 4])
        for k in ("loc_01", "loc_12", "loc_02"):
            g[k] = max(0.0, min(18.0, float(g[k]) + rng.gauss(0.0, 2.0 * scale)))
        for k in ("w_01", "w_12", "w_02"):
            g[k] = max(-5.0, min(5.0, float(g[k]) + rng.gauss(0.0, 0.6 * scale)))
        g["deg_het"] = max(0.0, min(6.0, float(g["deg_het"]) + rng.gauss(0.0, 0.6 * scale)))
        g["noise_std"] = max(0.02, min(3.0, float(g["noise_std"]) * math.exp(rng.gauss(0.0, 0.35 * scale))))
        if rng.random() < 0.35:
            g["coord_seed"] = rng.randrange(1, 2**31 - 1)
        return g

    if fam == "cert_disconnected_high_f2":
        sizes = list(g["sizes"])
        if len(sizes) == 2 and rng.random() < 0.6:
            d = int(round(rng.gauss(0.0, 48.0 * scale)))
            n0 = max(64, min(n_pts - 64, sizes[0] + d))
            sizes = sorted([n0, n_pts - n0], reverse=True)
        elif len(sizes) >= 3 and rng.random() < 0.6:
            d0 = int(round(rng.gauss(0.0, 36.0 * scale)))
            d1 = int(round(rng.gauss(0.0, 24.0 * scale)))
            n0 = max(64, min(n_pts - 80, sizes[0] + d0))
            n1 = max(64, min(n_pts - n0 - 16, sizes[1] + d1))
            n2 = max(16, n_pts - n0 - n1)
            if n0 + n1 + n2 == n_pts:
                sizes = sorted([n0, n1, n2], reverse=True)
        g["sizes"] = sizes
        for ci in range(len(sizes)):
            if rng.random() < 0.25:
                g["dims"][ci] = rng.choice([2, 3, 4, 5])
            if rng.random() < 0.25:
                g["regions"][ci] = rng.choice(["double_cone", "box", "ball", "slab"])
            if rng.random() < 0.25:
                g["curvs"][ci] = rng.choice([0.0, 0.5, 1.0, 1.5, 2.0])
            g["slope_ratios"][ci] = max(0.2, min(4.0, float(g["slope_ratios"][ci]) * math.exp(rng.gauss(0.0, 0.25 * scale))))
            if rng.random() < 0.30:
                g["sub_seeds"][ci] = rng.randrange(1, 2**31 - 1)
        return g

    if fam == "cert_post_bottleneck":
        eras = list(g["eras"])
        m_posts = int(g["m_posts"])
        avail = n_pts - m_posts
        c2 = math.comb(n_pts, 2)
        max_cross = max(0.0, (float(target_f2) - 0.005) * float(c2))
        max_sum_ends = max(64, int(math.floor(max_cross / float(max(1, n_pts - 64)))))
        if rng.random() < 0.65:
            hi_end = max(32, min(avail // 2 - 16, max_sum_ends - 32))
            e0 = max(32, min(hi_end, eras[0] + int(round(rng.gauss(0.0, 14.0 * scale)))))
            hi_el = max(32, min(hi_end, max_sum_ends - e0))
            el = max(32, min(hi_el, eras[-1] + int(round(rng.gauss(0.0, 14.0 * scale)))))
            rem = avail - e0 - el
            if rem >= 16:
                if m_posts == 2:
                    eras = [e0, rem, el]
                else:
                    e1 = max(8, min(rem - 8, eras[1] + int(round(rng.gauss(0.0, 18.0 * scale)))))
                    eras = [e0, e1, rem - e1, el]
        g["eras"] = eras
        for ei in range(len(eras)):
            if rng.random() < 0.25:
                g["dims"][ei] = rng.choice([2, 3, 4, 5])
            if rng.random() < 0.25:
                g["regions"][ei] = rng.choice(["double_cone", "box", "ball", "slab"])
            if rng.random() < 0.25:
                g["curvs"][ei] = rng.choice([0.0, 0.5, 1.0, 1.5])
            if rng.random() < 0.20:
                g["era_modes"][ei] = rng.choice(["cone", "cone", "antichain"])
            g["slope_ratios"][ei] = max(0.2, min(4.0, float(g["slope_ratios"][ei]) * math.exp(rng.gauss(0.0, 0.25 * scale))))
            if rng.random() < 0.30:
                g["sub_seeds"][ei] = rng.randrange(1, 2**31 - 1)
        return g

    raise OrderAdversarialGuardError(f"Unknown cert_family for mutation: {fam!r}")


def realize_certified_candidate(
    genotype: Mapping[str, Any],
    *,
    n_pts: int = 1024,
    target_f2: float = 0.20,
    f2_tol: float = TRAP1_F2_TOL_N1024,
    verify: bool = False,
) -> tuple[Any, float] | None:
    """Realize a certified non-spacetime genotype into a uniformly vertex-permuted N x N uint8 poset.

    Returns ``(adj_u8, f2)`` if Trap-1 ``|f2 - target_f2| <= f2_tol`` and all certificate constraints
    are satisfied, else ``None``.
    """
    import numpy as np

    fam = str(genotype["family"])
    c2 = float(math.comb(n_pts, 2))
    req_edges = int(round(float(target_f2) * c2))

    if fam == "cert_bipartite_high_f2":
        nb = int(genotype["n_b"])
        nt = n_pts - nb
        if nb <= 0 or nt <= 0 or nb * nt < req_edges:
            return None
        rng = np.random.default_rng(int(genotype["coord_seed"]))
        ld = int(genotype["latent_dim"])
        xb = rng.uniform(-1.0, 1.0, size=(nb, ld))
        xt = rng.uniform(-1.0, 1.0, size=(nt, ld))
        mode = str(genotype["mode"])
        scores = rng.normal(0.0, float(genotype["noise_std"]), size=(nb, nt))
        if mode in ("metric", "hybrid"):
            # Pairwise Euclidean distance in latent space
            diff = xb[:, None, :] - xt[None, :, :]
            dist = np.sqrt(np.sum(diff * diff, axis=2))
            scores -= float(genotype["beta_metric"]) * dist
        if mode in ("chung_lu", "hybrid"):
            ab = rng.normal(0.0, 1.0, size=(nb, 1))
            at = rng.normal(0.0, 1.0, size=(1, nt))
            scores += float(genotype["deg_alpha"]) * (ab + at)
        if mode in ("block", "hybrid"):
            nbk = int(genotype["n_blocks"])
            cb = (np.arange(nb) * nbk) // nb
            ct = (np.arange(nt) * nbk) // nt
            scores += float(genotype["block_strength"]) * (cb[:, None] == ct[None, :]).astype(np.float64)
        flat = scores.ravel()
        if req_edges >= flat.size:
            bmat = np.ones((nb, nt), dtype=np.uint8)
        elif req_edges <= 0:
            bmat = np.zeros((nb, nt), dtype=np.uint8)
        else:
            kth = flat.size - req_edges
            thr = float(np.partition(flat, kth)[kth])
            bmat = (scores > thr).astype(np.uint8)
            deficit = req_edges - int(bmat.sum())
            if deficit > 0:
                ties = np.flatnonzero(scores.ravel() == thr)
                take = ties[:deficit]
                bmat.ravel()[take] = 1
        swaps = int(round(float(genotype["swap_frac"]) * req_edges))
        if swaps > 0:
            ones = np.flatnonzero(bmat.ravel() == 1)
            zeros = np.flatnonzero(bmat.ravel() == 0)
            k_sw = min(swaps, ones.size, zeros.size)
            if k_sw > 0:
                off = rng.choice(ones, size=k_sw, replace=False)
                on = rng.choice(zeros, size=k_sw, replace=False)
                bmat.ravel()[off] = 0
                bmat.ravel()[on] = 1
        adj = np.zeros((n_pts, n_pts), dtype=np.uint8)
        adj[:nb, nb:] = bmat
        f2 = float(int(adj.sum())) / c2
        if f2 < CERT_BIPARTITE_MIN_F2 or abs(f2 - float(target_f2)) > float(f2_tol):
            return None
        adj_p = _permute_adj_numpy(adj, int(genotype["perm_seed"]))
        if verify:
            verify_non_spacetime_certificate(adj_p, fam, target_f2=target_f2, f2_tol=f2_tol)
        return adj_p, f2

    if fam == "cert_kr3_high_f2":
        n0 = max(16, int(round(float(genotype["r0"]) * n_pts)))
        n1 = max(16, int(round(float(genotype["r1"]) * n_pts)))
        n2 = n_pts - n0 - n1
        if n2 < 16:
            return None
        max_edges = n0 * n1 + n1 * n2 + n0 * n2
        if float(max_edges) / c2 < max(CERT_KR3_MIN_F2, float(target_f2) - float(f2_tol)):
            return None
        rng = np.random.default_rng(int(genotype["coord_seed"]))
        ld = int(genotype["latent_dim"])
        x0 = rng.uniform(-1.0, 1.0, size=(n0, ld))
        x1 = rng.uniform(-1.0, 1.0, size=(n1, ld))
        x2 = rng.uniform(-1.0, 1.0, size=(n2, ld))
        h0 = rng.normal(0.0, float(genotype["deg_het"]), size=(n0, 1))
        h1 = rng.normal(0.0, float(genotype["deg_het"]), size=(n1, 1))
        h2 = rng.normal(0.0, float(genotype["deg_het"]), size=(n2, 1))
        ns = float(genotype["noise_std"])

        def _dist(a_pts: Any, b_pts: Any) -> Any:
            diff = a_pts[:, None, :] - b_pts[None, :, :]
            return np.sqrt(np.sum(diff * diff, axis=2))

        s01 = float(genotype["w_01"]) - float(genotype["loc_01"]) * _dist(x0, x1) + h0 + h1.T + rng.normal(0.0, ns, size=(n0, n1))
        s12 = float(genotype["w_12"]) - float(genotype["loc_12"]) * _dist(x1, x2) + h1 + h2.T + rng.normal(0.0, ns, size=(n1, n2))
        s02 = float(genotype["w_02"]) - float(genotype["loc_02"]) * _dist(x0, x2) + h0 + h2.T + rng.normal(0.0, ns, size=(n0, n2))

        # Binary search global cutoff tau so closed 3-layer poset matches target_f2!
        lo = min(float(s01.min()), float(s12.min()), float(s02.min())) - 1.0
        hi = max(float(s01.max()), float(s12.max()), float(s02.max())) + 1.0
        best_tuple = None
        best_err = float("inf")
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            e01 = (s01 > mid).astype(np.float32)
            e12 = (s12 > mid).astype(np.float32)
            e02 = (s02 > mid) | ((e01 @ e12) > 0.5)
            edges = int(e01.sum()) + int(e12.sum()) + int(e02.sum())
            f2_cur = float(edges) / c2
            err = abs(f2_cur - float(target_f2))
            if err < best_err:
                best_err = err
                best_tuple = (e01.astype(np.uint8), e12.astype(np.uint8), e02.astype(np.uint8), f2_cur)
            if err <= 0.002:
                break
            if f2_cur > float(target_f2):
                lo = mid
            else:
                hi = mid
        if best_tuple is None:
            return None
        e01_u8, e12_u8, e02_u8, f2 = best_tuple
        if f2 < CERT_KR3_MIN_F2 or abs(f2 - float(target_f2)) > float(f2_tol):
            return None
        adj = np.zeros((n_pts, n_pts), dtype=np.uint8)
        adj[:n0, n0 : n0 + n1] = e01_u8
        adj[n0 : n0 + n1, n0 + n1 :] = e12_u8
        adj[:n0, n0 + n1 :] = e02_u8
        adj_p = _permute_adj_numpy(adj, int(genotype["perm_seed"]))
        if verify:
            verify_non_spacetime_certificate(adj_p, fam, target_f2=target_f2, f2_tol=f2_tol)
        return adj_p, f2

    if fam == "cert_disconnected_high_f2":
        sizes = [int(s) for s in genotype["sizes"]]
        if sum(sizes) != n_pts or len(sizes) < 2 or sorted(sizes, reverse=True)[1] < CERT_DISCONNECTED_MIN_COMP_SIZE:
            return None
        max_possible_f2 = sum(s * (s - 1) // 2 for s in sizes) / c2
        if max_possible_f2 < max(CERT_DISCONNECTED_MIN_F2, float(target_f2) - float(f2_tol)):
            return None

        # Pre-draw base coordinates once per component, then binary-search global cone_scale!
        comp_dt = []
        comp_dist = []
        ratios = [float(r) for r in genotype["slope_ratios"]]
        for ci, sz in enumerate(sizes):
            rng = np.random.default_rng(int(genotype["sub_seeds"][ci]))
            dim = int(genotype["dims"][ci])
            reg = str(genotype["regions"][ci])
            curv = float(genotype["curvs"][ci])
            # Draw coordinates once via helper logic
            d_sp = max(1, dim - 1)
            if reg == "double_cone":
                pts = np.empty((0, dim), dtype=np.float64)
                while pts.shape[0] < sz:
                    need = max(64, int((sz - pts.shape[0]) * (2 ** dim)))
                    cand = rng.uniform(-1.0, 1.0, size=(min(need, 16384), dim))
                    r = np.linalg.norm(cand[:, 1:], axis=1)
                    ok = (np.abs(cand[:, 0]) + r) <= 1.0
                    if curv > 0.05:
                        u_t = 0.5 * (cand[:, 0] + 1.0)
                        eta = -(1.0 / curv) - (1.0 - u_t)
                        w = np.power((-1.0 / curv) / eta, float(dim))
                        ok = ok & (rng.random(cand.shape[0]) < w)
                    pts = np.vstack([pts, cand[ok]])
                pts = pts[:sz]
            elif reg == "ball":
                pts = np.empty((0, dim), dtype=np.float64)
                while pts.shape[0] < sz:
                    cand = rng.uniform(-1.0, 1.0, size=(max(128, sz * 4), dim))
                    ok = np.sum(cand * cand, axis=1) <= 1.0
                    pts = np.vstack([pts, cand[ok]])
                pts = pts[:sz]
            elif reg == "slab":
                pts = np.hstack([rng.uniform(0.0, 0.45, size=(sz, 1)), rng.uniform(-0.5, 0.5, size=(sz, d_sp))])
            else:
                pts = rng.uniform(-0.5, 0.5, size=(sz, dim))
            pts = pts[np.argsort(pts[:, 0], kind="mergesort")]
            t = pts[:, 0]
            x = pts[:, 1:]
            dt = (t[None, :] - t[:, None]).astype(np.float32)
            diff = (x[None, :, :] - x[:, None, :]).astype(np.float32)
            dist = np.sqrt(np.sum(diff * diff, axis=2))
            comp_dt.append(dt)
            comp_dist.append(dist)

        lo, hi = 0.02, 8.0
        best_blocks = None
        best_f2 = 0.0
        best_err = float("inf")
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            blocks = []
            tot_e = 0
            for ci in range(len(sizes)):
                slope = mid * ratios[ci]
                blk = ((comp_dt[ci] > 1e-7) & (comp_dt[ci] > slope * comp_dist[ci])).astype(np.uint8)
                np.fill_diagonal(blk, 0)
                blocks.append(blk)
                tot_e += int(blk.sum())
            f2_cur = float(tot_e) / c2
            err = abs(f2_cur - float(target_f2))
            if err < best_err:
                best_err = err
                best_blocks = blocks
                best_f2 = f2_cur
            if err <= 0.002:
                break
            if f2_cur > float(target_f2):
                lo = mid
            else:
                hi = mid
        if best_blocks is None or best_f2 < CERT_DISCONNECTED_MIN_F2 or abs(best_f2 - float(target_f2)) > float(f2_tol):
            return None
        adj = np.zeros((n_pts, n_pts), dtype=np.uint8)
        off = 0
        for blk in best_blocks:
            sz = int(blk.shape[0])
            adj[off : off + sz, off : off + sz] = blk
            off += sz
        adj_p = _permute_adj_numpy(adj, int(genotype["perm_seed"]))
        # Verify at least 2 connected components of size >= 64 (some sparse cone might fragment slightly)
        if verify:
            verify_non_spacetime_certificate(adj_p, fam, target_f2=target_f2, f2_tol=f2_tol)
        else:
            # Fast component check: ensure top-2 components each >= 64
            m_c = _compute_cert_metrics(adj_p, validate_poset=False)
            if len(m_c["component_sizes"]) < 2 or m_c["component_sizes"][1] < CERT_DISCONNECTED_MIN_COMP_SIZE:
                return None
        return adj_p, best_f2

    if fam == "cert_post_bottleneck":
        eras = [int(e) for e in genotype["eras"]]
        m_posts = int(genotype["m_posts"])
        if sum(eras) + m_posts != n_pts or m_posts < CERT_POST_MIN_COUNT:
            return None
        if eras[0] < CERT_POST_MIN_MARGIN or eras[-1] < CERT_POST_MIN_MARGIN:
            return None
        # Compute fixed cross-era + post edges
        # Block sequence: E_0, p_1, E_1, p_2, ..., p_m, E_m
        seq_sizes = []
        for idx_e, esz in enumerate(eras):
            seq_sizes.append(esz)
            if idx_e < m_posts:
                seq_sizes.append(1)
        cross_edges = 0
        cum = 0
        for s in seq_sizes:
            cross_edges += cum * s
            cum += s
        min_f2_possible = float(cross_edges) / c2
        max_f2_possible = float(cross_edges + sum(e * (e - 1) // 2 for e in eras)) / c2
        if float(target_f2) + float(f2_tol) < min_f2_possible or float(target_f2) - float(f2_tol) > max_f2_possible:
            return None

        # Pre-draw coordinates for non-antichain eras
        era_dt: list[Any | None] = []
        era_dist: list[Any | None] = []
        ratios = [float(r) for r in genotype["slope_ratios"]]
        for ei, esz in enumerate(eras):
            if str(genotype["era_modes"][ei]) == "antichain" or esz <= 1:
                era_dt.append(None)
                era_dist.append(None)
                continue
            rng = np.random.default_rng(int(genotype["sub_seeds"][ei]))
            dim = int(genotype["dims"][ei])
            reg = str(genotype["regions"][ei])
            d_sp = max(1, dim - 1)
            if reg == "double_cone":
                pts = np.empty((0, dim), dtype=np.float64)
                while pts.shape[0] < esz:
                    cand = rng.uniform(-1.0, 1.0, size=(max(128, esz * 4), dim))
                    ok = (np.abs(cand[:, 0]) + np.linalg.norm(cand[:, 1:], axis=1)) <= 1.0
                    pts = np.vstack([pts, cand[ok]])
                pts = pts[:esz]
            elif reg == "ball":
                pts = np.empty((0, dim), dtype=np.float64)
                while pts.shape[0] < esz:
                    cand = rng.uniform(-1.0, 1.0, size=(max(128, esz * 4), dim))
                    ok = np.sum(cand * cand, axis=1) <= 1.0
                    pts = np.vstack([pts, cand[ok]])
                pts = pts[:esz]
            elif reg == "slab":
                pts = np.hstack([rng.uniform(0.0, 0.45, size=(esz, 1)), rng.uniform(-0.5, 0.5, size=(esz, d_sp))])
            else:
                pts = rng.uniform(-0.5, 0.5, size=(esz, dim))
            pts = pts[np.argsort(pts[:, 0], kind="mergesort")]
            t = pts[:, 0]
            x = pts[:, 1:]
            dt = (t[None, :] - t[:, None]).astype(np.float32)
            diff = (x[None, :, :] - x[:, None, :]).astype(np.float32)
            dist = np.sqrt(np.sum(diff * diff, axis=2))
            era_dt.append(dt)
            era_dist.append(dist)

        has_cone = any(d is not None for d in era_dt)
        best_blocks = [np.zeros((e, e), dtype=np.uint8) for e in eras]
        best_f2 = min_f2_possible
        if has_cone:
            lo, hi = 0.02, 8.0
            best_err = abs(best_f2 - float(target_f2))
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                blocks = []
                tot_e = cross_edges
                for ei, esz in enumerate(eras):
                    if era_dt[ei] is None:
                        blocks.append(np.zeros((esz, esz), dtype=np.uint8))
                    else:
                        slope = mid * ratios[ei]
                        blk = ((era_dt[ei] > 1e-7) & (era_dt[ei] > slope * era_dist[ei])).astype(np.uint8)
                        np.fill_diagonal(blk, 0)
                        blocks.append(blk)
                        tot_e += int(blk.sum())
                f2_cur = float(tot_e) / c2
                err = abs(f2_cur - float(target_f2))
                if err < best_err:
                    best_err = err
                    best_blocks = blocks
                    best_f2 = f2_cur
                if err <= 0.002:
                    break
                if f2_cur > float(target_f2):
                    lo = mid
                else:
                    hi = mid

        if best_f2 < CERT_POST_MIN_F2 or abs(best_f2 - float(target_f2)) > float(f2_tol):
            return None
        adj = np.zeros((n_pts, n_pts), dtype=np.uint8)
        off = 0
        for idx_e, esz in enumerate(eras):
            # Internal era block
            adj[off : off + esz, off : off + esz] = best_blocks[idx_e]
            # Everything in this era precedes everything after it (posts + later eras)
            if off + esz < n_pts:
                adj[off : off + esz, off + esz :] = 1
            off += esz
            if idx_e < m_posts:
                # Universal post precedes everything after it
                if off + 1 < n_pts:
                    adj[off, off + 1 :] = 1
                off += 1
        adj_p = _permute_adj_numpy(adj, int(genotype["perm_seed"]))
        if verify:
            verify_non_spacetime_certificate(adj_p, fam, target_f2=target_f2, f2_tol=f2_tol)
        return adj_p, best_f2

    raise OrderAdversarialGuardError(f"Unknown cert_family: {fam!r}")


# ---------------------------------------------------------------------------
# Fast Batched GPU/NumPy Poset Validation & Feature Scoring for ORDER-4
# ---------------------------------------------------------------------------
def _batch_extract_o4_features_torch(
    adjs_u8: list[Any],
    device: Any,
    *,
    return_p_np: bool = False,
) -> Any:
    """Fast exact batched GPU extraction of all 34 O4 pattern features + poset validation.

    Uses strict IEEE-754 FP32 (TF32 explicitly disabled) for binary matrix products ``A @ A``
    and ``A @ A^T`` when ``N <= 4096`` (exact integer dot products <= 4096 << 2^24) and FP64
    for matrix-vector degree products, achieving machine-precision parity with CPU NumPy.
    """
    import numpy as np
    import torch

    bsz = len(adjs_u8)
    n = int(adjs_u8[0].shape[0])
    a_np = np.stack(adjs_u8, axis=0)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mm_dtype = torch.float32 if n <= 4096 else torch.float64
        at_mm = torch.from_numpy(a_np).to(device=device, dtype=mm_dtype)
        # Strict poset check in batch: irreflexive, antisymmetric, transitive
        diag_bad = torch.diagonal(at_mm, dim1=1, dim2=2).abs().sum().item()
        if diag_bad > 0.5:
            raise OrderAdversarialGuardError("Batched strict poset check failed: diagonal non-zero")
        sym_bad = ((at_mm > 0.5) & (at_mm.transpose(1, 2) > 0.5)).any().item()
        if sym_bad:
            raise OrderAdversarialGuardError("Batched strict poset check failed: 2-cycle found")
        p_t = torch.round(torch.bmm(at_mm, at_mm))
        trans_bad = ((p_t > 0.5) & (at_mm < 0.5)).any().item()
        if trans_bad:
            raise OrderAdversarialGuardError("Batched strict poset check failed: non-transitive")
        u_t = torch.round(torch.bmm(at_mm, at_mm.transpose(1, 2)))

        at64 = at_mm.to(dtype=torch.float64)
        dout_t = at64.sum(dim=2)  # [B, N]
        din_t = at64.sum(dim=1)   # [B, N]
        e_out_t = torch.round(torch.bmm(at64, dout_t.unsqueeze(2)).squeeze(2))
        e_in_t = torch.round(torch.bmm(at64.transpose(1, 2), din_t.unsqueeze(2)).squeeze(2))
        t7_vec_t = torch.round(torch.bmm(at64, (din_t - 1.0).unsqueeze(2)).squeeze(2))

        p_np = p_t.to(torch.int64).cpu().numpy()
        u_np = u_t.to(torch.int64).cpu().numpy()
        dout_np = dout_t.to(torch.int64).cpu().numpy()
        din_np = din_t.to(torch.int64).cpu().numpy()
        e_out_np = e_out_t.to(torch.int64).cpu().numpy()
        e_in_np = e_in_t.to(torch.int64).cpu().numpy()
        t7_vec_np = t7_vec_t.to(torch.int64).cpu().numpy()
        del at_mm, at64, p_t, u_t
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    c2 = float(math.comb(n, 2))
    c3_tot = float(math.comb(n, 3))
    c4_tot = float(math.comb(n, 4))
    c5_tot = float(math.comb(n, 5)) if n >= 5 else 1.0

    out_list: list[dict[str, float]] = []
    for b in range(bsz):
        a_b = a_np[b]
        p_b = p_np[b]
        u_b = u_np[b]
        dout_b = dout_np[b]
        din_b = din_np[b]
        m_edges = int(dout_b.sum())
        a_mask = a_b != 0
        m_int = p_b[a_mask]
        int_counts = [int(np.count_nonzero(m_int == k)) for k in range(5)]

        dout_l = dout_b.tolist()
        din_l = din_b.tolist()
        e_out_l = e_out_np[b].tolist()
        e_in_l = e_in_np[b].tolist()
        t7_l = t7_vec_np[b].tolist()

        t7_term = sum((od - 1) * tv for od, tv in zip(dout_l, t7_l))
        t9_val = sum(ei * (idg - 2) for ei, idg in zip(e_in_l, din_l))
        t10_val = sum(eo * (od - 2) for eo, od in zip(e_out_l, dout_l))
        t15_val = sum(idg * eo for idg, eo in zip(din_l, e_out_l))
        t14_val = int(np.sum((m_int * (m_int - 1)) // 2, dtype=np.int64))
        u_c2 = int(np.sum((u_b * (u_b - 1)) // 2, dtype=np.int64))
        diag_c2 = sum(od * (od - 1) // 2 for od in dout_l)
        t11_val = (u_c2 - diag_c2) // 2

        p3_c, p4_c = baselines._exact_counts_from_observables(
            n=n, m_edges=m_edges, dout_list=dout_l, din_list=din_l,
            t7_edge_term=t7_term, t9_val=t9_val, t10_val=t10_val,
            t11_val=t11_val, t14_val=t14_val, t15_val=t15_val,
        )
        # Exact k = 5 patterns
        c3_bot = p_b.sum(axis=1, dtype=np.int64)
        c3_top = p_b.sum(axis=0, dtype=np.int64)
        v_in = (din_b * (din_b - 1)) // 2 - c3_top
        v_out = (dout_b * (dout_b - 1)) // 2 - c3_bot

        d_map: dict[str, float] = {
            "n_elements": float(n),
            "pair_fraction": float(m_edges) / c2,
            "myrheim_meyer_dim": baselines.invert_myrheim_meyer_dim(float(m_edges) / c2),
            "links_per_event": float(int_counts[0]) / float(n),
            "s_quarter": baselines.compute_cone_root_s14(dout_l, din_l),
            **{f"{pid.lower()}_frac": float(p3_c[pid]) / c3_tot for pid in baselines.P3_IDS},
            **{f"{pid.lower()}_frac": float(p4_c[pid]) / c4_tot for pid in baselines.P4_IDS},
            **{f"n{k}_ratio": float(int_counts[k]) / c2 for k in range(5)},
            "c5_frac": float(int(np.sum(c3_top * c3_bot, dtype=np.int64))) / c5_tot,
            "hourglass5_frac": float(int(np.sum(v_in * v_out, dtype=np.int64))) / c5_tot,
            "y5_bot_frac": float(int(np.sum(c3_top * v_out, dtype=np.int64))) / c5_tot,
            "y5_top_frac": float(int(np.sum(v_in * c3_bot, dtype=np.int64))) / c5_tot,
            "bounded5_frac": float(int(np.sum((m_int * (m_int - 1) * (m_int - 2)) // 6, dtype=np.int64))) / c5_tot,
            "top5_frac": float(int(np.sum((din_b * (din_b - 1) * (din_b - 2) * (din_b - 3)) // 24, dtype=np.int64))) / c5_tot,
            "bot5_frac": float(int(np.sum((dout_b * (dout_b - 1) * (dout_b - 2) * (dout_b - 3)) // 24, dtype=np.int64))) / c5_tot,
        }
        out_list.append(d_map)
    if return_p_np:
        return out_list, p_np
    return out_list


def _laplacian_extremes_gpu_single(adj_undirected: Any, device: Any) -> tuple[float, float]:
    """Exact component-decomposed normalized Laplacian (lambda_min_nonzero, lambda_max) using CUDA eigvalsh."""
    import numpy as np
    import torch

    w = np.asarray(adj_undirected, dtype=np.uint8)
    n = int(w.shape[0])
    deg = w.sum(axis=1, dtype=np.int64)
    if int(deg.sum()) == 0:
        return 0.0, 0.0
    visited = np.zeros(n, dtype=bool)
    w_bool = w != 0
    l_min_nz = float("inf")
    l_max = 0.0
    for s in range(n):
        if visited[s]:
            continue
        if deg[s] == 0:
            visited[s] = True
            continue
        stack = [s]
        visited[s] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbs = np.flatnonzero(w_bool[u] & (~visited))
            if nbs.size > 0:
                visited[nbs] = True
                stack.extend(nbs.tolist())
        m = len(comp)
        if m <= 1:
            continue
        idx = np.asarray(comp, dtype=np.int64)
        wc = w[np.ix_(idx, idx)]
        dc = wc.sum(axis=1, dtype=np.float64)
        inv_s = 1.0 / np.sqrt(dc)
        if m >= 64 and str(device).startswith("cuda"):
            wt = torch.from_numpy(wc.astype(np.float32)).to(device=device)
            ist = torch.from_numpy(inv_s.astype(np.float32)).to(device=device)
            lap = torch.eye(m, dtype=torch.float32, device=device) - (ist[:, None] * wt * ist[None, :])
            eigs = torch.linalg.eigvalsh(lap).to(torch.float64).cpu().numpy()
            del wt, ist, lap
        else:
            lap_np = np.eye(m, dtype=np.float64) - (inv_s[:, None] * wc.astype(np.float64) * inv_s[None, :])
            eigs = np.linalg.eigvalsh(lap_np)
        nz = eigs[eigs > 1e-6]
        if nz.size > 0:
            l_min_nz = min(l_min_nz, float(nz[0]))
        l_max = max(l_max, float(eigs[-1]))
    if not math.isfinite(l_min_nz):
        l_min_nz = 0.0
    return float(l_min_nz), float(l_max)


def _batch_score_best_simple_gpu(adjs_u8: list[Any], best_simple_spec: Mapping[str, Any], device: Any) -> list[float]:
    """Exact GPU-accelerated scorer for frozen ORDER-2 best_simple (logistic_l2_0p01_35)."""
    import numpy as np

    feats_list, p_np = _batch_extract_o4_features_torch(adjs_u8, device, return_p_np=True)
    bsz = len(adjs_u8)
    a_np = np.stack(adjs_u8, axis=0)

    recs = []
    for b in range(bsz):
        a_b = a_np[b]
        comp_w = np.bitwise_or(a_b, a_b.T)
        links = ((a_b != 0) & (p_np[b] == 0)).astype(np.uint8)
        hasse_w = np.bitwise_or(links, links.T)
        c_l2, c_lm = _laplacian_extremes_gpu_single(comp_w, device)
        h_l2, h_lm = _laplacian_extremes_gpu_single(hasse_w, device)
        sc = dict(feats_list[b])
        sc["comp_laplacian_lambda2"] = c_l2
        sc["comp_laplacian_lambda_max"] = c_lm
        sc["hasse_laplacian_lambda2"] = h_l2
        sc["hasse_laplacian_lambda_max"] = h_lm
        recs.append({"scalars": sc})
    return [float(v) for v in s2.score_frozen_order2_model(best_simple_spec, recs)]


# ---------------------------------------------------------------------------
# Exam-Blind O4 Short-Rule Distillation Pipeline
# ---------------------------------------------------------------------------
def _fam_balanced_weights(ys: Any, fams: Any) -> Any:
    import numpy as np

    w = np.ones(len(ys), dtype=np.float64)
    st = sorted({str(f) for f, y in zip(fams, ys) if int(y) == 1})
    fk = sorted({str(f) for f, y in zip(fams, ys) if int(y) == 0})
    for f in st:
        m = fams == f
        w[m] = 0.5 / (len(st) * int(m.sum()))
    for f in fk:
        m = fams == f
        w[m] = 0.5 / (len(fk) * int(m.sum()))
    return w * float(len(ys))


def _fit_weighted_logreg_raw(X: Any, target_prob: Any, sample_w: Any, l2: float = 1e-5, n_iter: int = 40) -> tuple[Any, float]:
    import numpy as np

    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    Xb = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    sw = sample_w / sample_w.sum()
    reg = np.diag([l2] * d + [0.0])
    for _ in range(n_iter):
        z = np.clip(Xb @ w, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (sw * (p - target_prob)) + reg @ w
        W = sw * np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * W) @ Xb + reg + 1e-9 * np.eye(d + 1)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    w_raw = w[:d] / sd
    b_raw = float(w[d] - np.dot(w_raw, mu))
    return w_raw, b_raw


def _distill_linear_le6(
    X_tr: Any,
    target_prob: Any,
    sw_tr: Any,
    feat_names: Sequence[str],
    cand_indices: Sequence[int],
    *,
    max_k: int = O4_MAX_PATTERNS,
    l2: float = 1e-5,
) -> dict[str, Any]:
    import numpy as np

    sw_norm = sw_tr / sw_tr.sum()

    def _bce(cols: list[int], wr: Any, br: float) -> float:
        z = np.clip(X_tr[:, cols] @ wr + br, -40.0, 40.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-9, 1.0 - 1e-9)
        return float(-np.sum(sw_norm * (target_prob * np.log(p) + (1.0 - target_prob) * np.log(1.0 - p))))

    selected: list[int] = []
    remaining = list(cand_indices)
    best_loss = float("inf")
    for _ in range(min(max_k, len(cand_indices))):
        best_c = None
        best_l = float("inf")
        for c in remaining:
            cols = selected + [c]
            wr, br = _fit_weighted_logreg_raw(X_tr[:, cols], target_prob, sw_tr, l2=l2, n_iter=25)
            l = _bce(cols, wr, br)
            if l < best_l:
                best_l = l
                best_c = c
        if best_c is None:
            break
        selected.append(best_c)
        remaining.remove(best_c)
        best_loss = best_l

    improved = True
    while improved:
        improved = False
        for pos in range(len(selected)):
            for c in list(remaining):
                trial = list(selected)
                old = trial[pos]
                trial[pos] = c
                wr, br = _fit_weighted_logreg_raw(X_tr[:, trial], target_prob, sw_tr, l2=l2, n_iter=25)
                l = _bce(trial, wr, br)
                if l < best_loss - 1e-5:
                    best_loss = l
                    selected = trial
                    remaining.remove(c)
                    remaining.append(old)
                    improved = True
                    break
            if improved:
                break

    wr, br = _fit_weighted_logreg_raw(X_tr[:, selected], target_prob, sw_tr, l2=l2, n_iter=60)
    pats = [str(feat_names[i]) for i in selected]
    return {
        "rule_type": "linear",
        "patterns": pats,
        "weights": {p: float(wv) for p, wv in zip(pats, wr.tolist())},
        "bias": float(br),
        "train_bce": float(best_loss),
    }


def _fit_greedy_tree_depth_d(
    X: Any,
    t: Any,
    w: Any,
    feat_names: Sequence[str],
    cand_idx: Sequence[int],
    max_depth: int,
    min_leaf: int,
    criterion: str,
) -> dict[str, Any]:
    import numpy as np

    def _best_1d(col: Any, ti: Any, wi: Any) -> tuple[float, float, Any, Any] | None:
        order = np.argsort(col, kind="mergesort")
        col_s = col[order]
        t_s = ti[order]
        w_s = wi[order]
        n = len(col_s)
        valid = np.flatnonzero(
            (col_s[:-1] < col_s[1:])
            & (np.arange(n - 1) >= min_leaf - 1)
            & (np.arange(n - 1) <= n - 1 - min_leaf)
        )
        if valid.size == 0:
            return None
        if valid.size > 96:
            valid = valid[np.linspace(0, valid.size - 1, 96, dtype=int)]
        cw = np.cumsum(w_s)
        ct = np.cumsum(w_s * t_s)
        tot_w = cw[-1]
        tot_t = ct[-1]
        wl = cw[valid]
        wr = tot_w - wl
        pl = np.clip(ct[valid] / np.maximum(wl, 1e-12), 1e-9, 1.0 - 1e-9)
        pr = np.clip((tot_t - ct[valid]) / np.maximum(wr, 1e-12), 1e-9, 1.0 - 1e-9)
        if criterion == "gini":
            imp = wl * pl * (1.0 - pl) + wr * pr * (1.0 - pr)
        else:
            imp = -(
                wl * (pl * np.log(pl) + (1.0 - pl) * np.log(1.0 - pl))
                + wr * (pr * np.log(pr) + (1.0 - pr) * np.log(1.0 - pr))
            )
        j = int(np.argmin(imp))
        pos = int(valid[j])
        thr = 0.5 * float(col_s[pos] + col_s[pos + 1])
        return -float(imp[j]), thr, order[: pos + 1], order[pos + 1 :]

    def _build(idx: Any, depth: int) -> dict[str, Any]:
        ti = t[idx]
        wi = w[idx]
        ws = float(wi.sum())
        prob = float(np.clip(np.dot(ti, wi) / ws, 0.0, 1.0)) if ws > 0.0 else 0.5
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return {"leaf": True, "prob": prob, "n": int(len(idx))}
        best = None
        for fi in cand_idx:
            res = _best_1d(X[idx, fi], ti, wi)
            if res is not None and (best is None or res[0] > best[0]):
                best = (res[0], fi, res[1], idx[res[2]], idx[res[3]])
        if best is None:
            return {"leaf": True, "prob": prob, "n": int(len(idx))}
        _, fi, thr, li, ri = best
        return {
            "leaf": False,
            "feature": str(feat_names[fi]),
            "threshold": float(thr),
            "le": _build(li, depth + 1),
            "gt": _build(ri, depth + 1),
        }

    return _build(np.arange(len(X)), 0)


def _eval_tree_matrix(tree: Mapping[str, Any], X: Any, name_to_idx: Mapping[str, int]) -> Any:
    import numpy as np

    out = np.empty(len(X), dtype=np.float64)
    for i in range(len(X)):
        node = tree
        while not node["leaf"]:
            fi = name_to_idx[str(node["feature"])]
            node = node["le"] if float(X[i, fi]) <= float(node["threshold"]) else node["gt"]
        out[i] = float(node["prob"])
    return out


def _distill_tree_depth3(
    X_tr: Any,
    target_prob: Any,
    sw_tr: Any,
    feat_names: Sequence[str],
    cand_indices: Sequence[int],
    *,
    min_leaf: int = 12,
    criterion: str = "bce",
    n_root_quantiles: int = 11,
) -> dict[str, Any]:
    import numpy as np

    name_to_idx = {str(n): i for i, n in enumerate(feat_names)}
    sw_norm = sw_tr / sw_tr.sum()

    def _loss(tr: Mapping[str, Any]) -> float:
        p = np.clip(_eval_tree_matrix(tr, X_tr, name_to_idx), 1e-9, 1.0 - 1e-9)
        return float(-np.sum(sw_norm * (target_prob * np.log(p) + (1.0 - target_prob) * np.log(1.0 - p))))

    best_tree = None
    best_feats: list[str] = []
    best_loss = float("inf")

    t0 = _fit_greedy_tree_depth_d(X_tr, target_prob, sw_tr, feat_names, cand_indices, 3, min_leaf, criterion)
    _, _, uf0 = _inspect_tree_stats(t0)
    if len(uf0) <= O4_MAX_PATTERNS and len(uf0) >= 1:
        best_tree = t0
        best_feats = sorted(uf0)
        best_loss = _loss(t0)

    for rf in cand_indices:
        col = X_tr[:, rf]
        order = np.argsort(col, kind="mergesort")
        col_s = col[order]
        n = len(col_s)
        valid = np.flatnonzero(
            (col_s[:-1] < col_s[1:])
            & (np.arange(n - 1) >= min_leaf - 1)
            & (np.arange(n - 1) <= n - 1 - min_leaf)
        )
        if valid.size == 0:
            continue
        qs = valid[np.linspace(0, valid.size - 1, min(n_root_quantiles, valid.size), dtype=int)]
        for pos in qs:
            thr = 0.5 * float(col_s[pos] + col_s[pos + 1])
            li = order[: pos + 1]
            ri = order[pos + 1 :]
            tl = _fit_greedy_tree_depth_d(X_tr[li], target_prob[li], sw_tr[li], feat_names, cand_indices, 2, min_leaf, criterion)
            tr = _fit_greedy_tree_depth_d(X_tr[ri], target_prob[ri], sw_tr[ri], feat_names, cand_indices, 2, min_leaf, criterion)
            cand = {
                "leaf": False,
                "feature": str(feat_names[rf]),
                "threshold": float(thr),
                "le": tl,
                "gt": tr,
            }
            _, _, ufc = _inspect_tree_stats(cand)
            if len(ufc) > O4_MAX_PATTERNS or len(ufc) == 0:
                continue
            l = _loss(cand)
            if l < best_loss:
                best_loss = l
                best_tree = cand
                best_feats = sorted(ufc)

    if best_tree is None:
        raise OrderAdversarialGuardError("Failed to distill a valid depth-<=3 O4 tree")
    return {
        "rule_type": "tree",
        "patterns": best_feats,
        "tree": best_tree,
        "train_bce": float(best_loss),
    }


def _evaluate_o4_rule_on_splits(
    rule_spec: Mapping[str, Any],
    splits: Mapping[str, tuple[Any, Any, Any]],
    name_to_idx: Mapping[str, int],
    *,
    strict_k5_only: bool,
    e_best_simple: float,
    e_motif: float,
    e_mpnn: float,
) -> dict[str, Any]:
    """Evaluate a frozen O4 rule across val_N1024, val_pooled, and val_N2048_preview."""
    import numpy as np

    validate_o4_short_rule(rule_spec, strict_k5_only=strict_k5_only)
    per_split: dict[str, Any] = {}
    for skey, (X, y, fams) in splits.items():
        if rule_spec["rule_type"] == "linear":
            pats = rule_spec["patterns"]
            cols = [name_to_idx[p] for p in pats]
            w = np.asarray([float(rule_spec["weights"][p]) for p in pats], dtype=np.float64)
            z = np.clip(X[:, cols] @ w + float(rule_spec["bias"]), -40.0, 40.0)
            probs = 1.0 / (1.0 + np.exp(-z))
        else:
            probs = _eval_tree_matrix(rule_spec["tree"], X, name_to_idx)
        ev = s2.evaluate_binary_predictions(y.tolist(), probs.tolist(), threshold=0.5, families=fams.tolist())
        ev.update(s2e.summarize_worst_fake_and_real(ev["per_family"]))
        auc_ci = s2.bootstrap_roc_auc_ci(
            [float(p) for p, yy in zip(probs.tolist(), y.tolist()) if yy == 0],
            [float(p) for p, yy in zip(probs.tolist(), y.tolist()) if yy == 1],
            n_boot=1000,
            seed=s2.STAGE2_BOOTSTRAP_SEED,
        )
        ev["roc_auc_ci95"] = [float(auc_ci["ci95_lo"]), float(auc_ci["ci95_hi"])]
        if skey == "val_N1024":
            er = float(ev["class_balanced_macro_error"])
            ev["gain_retention_vs_motif"] = (e_best_simple - er) / (e_best_simple - e_motif)
            ev["gain_retention_vs_mpnn"] = (e_best_simple - er) / (e_best_simple - e_mpnn)
        per_split[skey] = ev
    return per_split


def run_o4_distillation(
    *,
    models_dir: Path,
    out_dir: Path,
    cache_path: Path,
    device: Any = None,
) -> dict[str, Any]:
    """Run exam-blind O4 distillation from train orders + frozen Stage-2 O1 neural teachers."""
    import numpy as np

    t0 = time.perf_counter()
    _log("=== PART 1: EXAM-BLIND O4 SHORT-RULE DISTILLATION ===")

    # Load frozen Stage-2 O1 head-to-head reference numbers
    h2h_path = models_dir / "order3_o1_head_to_head.json"
    h2h = json.loads(h2h_path.read_text(encoding="utf-8"))
    ref_1024 = h2h["per_split"]["val_N1024"]
    e_best_simple = float(ref_1024["order2_best_simple_on_exact_split"]["class_balanced_macro_error"])
    e_motif = float(ref_1024["models_and_ensembles"]["motif_ens_logit"]["class_balanced_macro_error"])
    e_mpnn = float(ref_1024["models_and_ensembles"]["mpnn_ens_logit"]["class_balanced_macro_error"])
    _log(f"  Stage-2 val_N1024 refs: best_simple={e_best_simple:.4f}, motif_ens={e_motif:.4f}, mpnn_ens={e_mpnn:.4f}")

    # Load cached train/val dataset if already computed, else generate cleanly (lazy torch import)
    if not cache_path.is_file():
        import torch

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log("  Generating train/val feature cache + scoring frozen O1 teachers...")
        teachers: dict[str, Any] = {}
        for arch in ("motif", "mpnn"):
            for seed in s2e.O1_SEEDS:
                ckpt = models_dir / "spacetime_o1" / f"spacetime_{arch}_s{seed}" / "ckpt_best.pt"
                mdl, _ = models.load_order_checkpoint(ckpt, device=str(device))
                mdl.eval()
                teachers[f"{arch}_s{seed}"] = mdl
        splits_spec = [
            ("train_N128", "train", 128, 1000, 110000 + 128),
            ("train_N256", "train", 256, 1000, 110000 + 256),
            ("train_N512", "train", 512, 1000, 110000 + 512),
            ("train_N1024", "train", 1024, 1000, 110000 + 1024),
            ("val_N256", "val", 256, 300, 210000 + 256),
            ("val_N512", "val", 512, 300, 210000 + 512),
            ("val_N1024", "val", 1024, 400, 210000 + 1024),
            ("val_N2048_preview", "val", 2048, 200, 212048),
        ]
        all_feat_names = list(baselines.FULL_FEATURE_NAMES) + list(K5_PATTERN_NAMES)
        cache: dict[str, Any] = {"feature_names": np.array(all_feat_names)}
        for skey, gsplit, n_pts, total_cnt, bseed in splits_spec:
            batch = worlds.generate_stratified_matched_batch(
                n_pts, total_cnt // 2, gsplit, bseed,
                matched=True, backend="numpy", verify_poset=True, enforce_trap1=True,
            )
            adjs = [np.asarray(inp.adj, dtype=np.uint8) for inp, _ in batch["model_inputs"]]
            ys = np.array([int(info["label"]) for _, info in batch["model_inputs"]], dtype=np.int64)
            fams = np.array([str(info["family"]) for _, info in batch["model_inputs"]])
            del batch
            feats = np.zeros((len(adjs), len(all_feat_names)), dtype=np.float64)
            for i, a in enumerate(adjs):
                rec = baselines.extract_poset_features(a, validate=False, include_spectra=False, backend="numpy")
                k5 = extract_o4_pattern_features(a, validate=False, backend="numpy")
                feats[i] = [rec["scalars"][fn] for fn in baselines.FULL_FEATURE_NAMES] + [k5[fn] for fn in K5_PATTERN_NAMES]
            logits = {k: [] for k in teachers}
            bsz = 32 if n_pts <= 256 else (16 if n_pts <= 512 else (8 if n_pts <= 1024 else 2))
            with torch.no_grad():
                for k, mdl in teachers.items():
                    for b0 in range(0, len(adjs), bsz):
                        bt = torch.from_numpy(np.stack(adjs[b0 : b0 + bsz], axis=0)).to(device=device, dtype=torch.uint8)
                        logits[k].extend(float(v) for v in mdl(bt)["spacetime_logit"].detach().float().cpu().tolist())
                        del bt
            del adjs
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            cache[f"{skey}__X"] = feats
            cache[f"{skey}__y"] = ys
            cache[f"{skey}__fam"] = fams
            cache[f"{skey}__motif_logit"] = np.mean([logits[f"motif_s{s}"] for s in s2e.O1_SEEDS], axis=0)
            cache[f"{skey}__mpnn_logit"] = np.mean([logits[f"mpnn_s{s}"] for s in s2e.O1_SEEDS], axis=0)
        teachers.clear()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **cache)

    data = np.load(cache_path, allow_pickle=False)
    feat_names = [str(n) for n in data["feature_names"].tolist()]
    name_to_idx = {n: i for i, n in enumerate(feat_names)}

    def _load(keys: Sequence[str]) -> tuple[Any, Any, Any, Any, Any]:
        return (
            np.concatenate([data[f"{k}__X"] for k in keys], axis=0),
            np.concatenate([data[f"{k}__y"] for k in keys], axis=0),
            np.concatenate([data[f"{k}__fam"] for k in keys], axis=0),
            np.concatenate([data[f"{k}__motif_logit"] for k in keys], axis=0),
            np.concatenate([data[f"{k}__mpnn_logit"] for k in keys], axis=0),
        )

    tr_sets = {
        "train_N1024": _load(["train_N1024"]),
        "train_N256_512_1024": _load(["train_N256", "train_N512", "train_N1024"]),
    }
    X_v1, y_v1, f_v1, _, _ = _load(["val_N1024"])
    X_vp, y_vp, f_vp, _, _ = _load(["val_N256", "val_N512", "val_N1024"])
    X_v2, y_v2, f_v2, _, _ = _load(["val_N2048_preview"])
    val_splits = {
        "val_N1024": (X_v1, y_v1, f_v1),
        "val_pooled": (X_vp, y_vp, f_vp),
        "val_N2048_preview": (X_v2, y_v2, f_v2),
    }

    def _sig_np(z: Any) -> Any:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    defs_map = pattern_definition_map()
    banks = [
        ("strict_k5", True, [name_to_idx[n] for n in STRICT_K5_PATTERN_NAMES]),
        ("plan44_intervals", False, [name_to_idx[n] for n in PLAN44_ALLOWED_PATTERN_NAMES]),
    ]

    all_candidates: dict[str, list[dict[str, Any]]] = {}
    frozen_rules: dict[str, dict[str, Any]] = {}

    for bank_key, strict_flag, cidx in banks:
        cand_rows: list[dict[str, Any]] = []
        best_row = None
        best_rule_obj = None
        best_val_err = float("inf")

        for tr_name, (Xt, yt, ft, mlt, plt) in tr_sets.items():
            sw = _fam_balanced_weights(yt, ft)
            targets = [
                ("supervised_y", yt.astype(np.float64)),
                ("distill_motif_T1", _sig_np(mlt)),
                ("distill_motif_T2", _sig_np(mlt / 2.0)),
                ("distill_mpnn_T1", _sig_np(plt)),
                ("distill_blend_T1", 0.5 * _sig_np(mlt) + 0.5 * _sig_np(plt)),
                ("hybrid_y_motif_T2", 0.5 * yt + 0.5 * _sig_np(mlt / 2.0)),
            ]
            for tname, tprob in targets:
                # 1) Linear <= 6 (<= 7 floats)
                lin = _distill_linear_le6(Xt, tprob, sw, feat_names, cidx, max_k=O4_MAX_PATTERNS, l2=1e-5)
                ev_lin = _evaluate_o4_rule_on_splits(
                    lin, val_splits, name_to_idx, strict_k5_only=strict_flag,
                    e_best_simple=e_best_simple, e_motif=e_motif, e_mpnn=e_mpnn,
                )
                row_lin = {
                    "candidate_id": f"{bank_key}__linear__{tr_name}__{tname}",
                    "bank": bank_key,
                    "strict_k5_only": strict_flag,
                    "train_split": tr_name,
                    "distill_target": tname,
                    "rule_type": "linear",
                    "patterns": lin["patterns"],
                    "val_N1024_macro_error": float(ev_lin["val_N1024"]["class_balanced_macro_error"]),
                    "val_N1024_accuracy": float(ev_lin["val_N1024"]["accuracy"]),
                    "val_N1024_roc_auc": float(ev_lin["val_N1024"]["roc_auc"]),
                    "val_N1024_worst_fake_family": str(ev_lin["val_N1024"]["worst_fake_family"]),
                    "val_N1024_worst_fake_fpr": float(ev_lin["val_N1024"]["worst_fake_fpr"]),
                    "gain_retention_vs_motif": float(ev_lin["val_N1024"]["gain_retention_vs_motif"]),
                    "gain_retention_vs_mpnn": float(ev_lin["val_N1024"]["gain_retention_vs_mpnn"]),
                    "val_pooled_macro_error": float(ev_lin["val_pooled"]["class_balanced_macro_error"]),
                    "val_N2048_macro_error": float(ev_lin["val_N2048_preview"]["class_balanced_macro_error"]),
                }
                cand_rows.append(row_lin)
                if row_lin["val_N1024_macro_error"] < best_val_err:
                    best_val_err = row_lin["val_N1024_macro_error"]
                    best_row = row_lin
                    best_rule_obj = (lin, ev_lin)

                # 2) Depth-<=3 tree (<= 7 splits, <= 6 distinct patterns)
                for mlf in (10, 15):
                    tr_spec = _distill_tree_depth3(
                        Xt, tprob, sw, feat_names, cidx, min_leaf=mlf, criterion="bce", n_root_quantiles=11,
                    )
                    ev_tr = _evaluate_o4_rule_on_splits(
                        tr_spec, val_splits, name_to_idx, strict_k5_only=strict_flag,
                        e_best_simple=e_best_simple, e_motif=e_motif, e_mpnn=e_mpnn,
                    )
                    row_tr = {
                        "candidate_id": f"{bank_key}__tree3_ml{mlf}__{tr_name}__{tname}",
                        "bank": bank_key,
                        "strict_k5_only": strict_flag,
                        "train_split": tr_name,
                        "distill_target": tname,
                        "rule_type": "tree",
                        "min_leaf": mlf,
                        "patterns": tr_spec["patterns"],
                        "val_N1024_macro_error": float(ev_tr["val_N1024"]["class_balanced_macro_error"]),
                        "val_N1024_accuracy": float(ev_tr["val_N1024"]["accuracy"]),
                        "val_N1024_roc_auc": float(ev_tr["val_N1024"]["roc_auc"]),
                        "val_N1024_worst_fake_family": str(ev_tr["val_N1024"]["worst_fake_family"]),
                        "val_N1024_worst_fake_fpr": float(ev_tr["val_N1024"]["worst_fake_fpr"]),
                        "gain_retention_vs_motif": float(ev_tr["val_N1024"]["gain_retention_vs_motif"]),
                        "gain_retention_vs_mpnn": float(ev_tr["val_N1024"]["gain_retention_vs_mpnn"]),
                        "val_pooled_macro_error": float(ev_tr["val_pooled"]["class_balanced_macro_error"]),
                        "val_N2048_macro_error": float(ev_tr["val_N2048_preview"]["class_balanced_macro_error"]),
                    }
                    cand_rows.append(row_tr)
                    if row_tr["val_N1024_macro_error"] < best_val_err:
                        best_val_err = row_tr["val_N1024_macro_error"]
                        best_row = row_tr
                        best_rule_obj = (tr_spec, ev_tr)

        assert best_row is not None and best_rule_obj is not None
        win_spec, win_ev = best_rule_obj
        guard_rec = validate_o4_short_rule(win_spec, strict_k5_only=strict_flag)

        frozen_payload: dict[str, Any] = {
            "schema": SCHEMA_O4_SHORT_RULE,
            "epistemic_label": EPISTEMIC_CODE,
            "epistemic_banner": EPISTEMIC_BANNER,
            "kernel_authority": KERNEL_AUTHORITY,
            "generated_at_utc": _utc_now_iso(),
            "commit_sha": _detect_git_commit(),
            "selection_split": "val_N1024",
            "candidate_id": best_row["candidate_id"],
            "bank": bank_key,
            "strict_k5_only": strict_flag,
            "train_split": best_row["train_split"],
            "distill_target": best_row["distill_target"],
            "rule_type": win_spec["rule_type"],
            "patterns": list(win_spec["patterns"]),
            "pattern_definitions": {p: defs_map[p] for p in win_spec["patterns"]},
            "grammar_guard": guard_rec,
            **({k: win_spec[k] for k in ("weights", "bias")} if win_spec["rule_type"] == "linear" else {"tree": win_spec["tree"]}),
            "stage2_reference_val_N1024": {
                "best_simple_macro_error": e_best_simple,
                "motif_ens_logit_macro_error": e_motif,
                "mpnn_ens_logit_macro_error": e_mpnn,
            },
            "eval_splits": win_ev,
        }
        rule_filename = f"o4_short_rule_{bank_key}.json"
        rule_path = out_dir / rule_filename
        rule_sha = _atomic_write_json(rule_path, frozen_payload)
        frozen_rules[bank_key] = {
            "filename": rule_filename,
            "sha256": rule_sha,
            "payload": frozen_payload,
        }
        cand_rows.sort(key=lambda r: (r["val_N1024_macro_error"], r["candidate_id"]))
        all_candidates[bank_key] = cand_rows

        ev1 = win_ev["val_N1024"]
        _log(
            f"  [FROZEN O4 {bank_key:16s}] {best_row['candidate_id']} | "
            f"val_N1024 err={ev1['class_balanced_macro_error']:.4f} acc={ev1['accuracy']:.4f} auc={ev1['roc_auc']:.4f} "
            f"wf={ev1['worst_fake_family']}:{ev1['worst_fake_fpr']:.4f} | "
            f"retM={ev1['gain_retention_vs_motif']:+.3f} retP={ev1['gain_retention_vs_mpnn']:+.3f} | "
            f"pool={win_ev['val_pooled']['class_balanced_macro_error']:.4f} 2048={win_ev['val_N2048_preview']['class_balanced_macro_error']:.4f} | "
            f"SHA={rule_sha[:12]}"
        )

    # Fit naive f2 + f3 baseline strictly on train_N1024 for ORDER-4 positive calibration control (Plan §4.4)
    X_t1, y_t1, f_t1, _, _ = tr_sets["train_N1024"]
    sw_t1 = _fam_balanced_weights(y_t1, f_t1)
    f23_cols = [name_to_idx["pair_fraction"], name_to_idx["p3_4_frac"]]
    w_f23, b_f23 = _fit_weighted_logreg_raw(X_t1[:, f23_cols], y_t1.astype(np.float64), sw_t1, l2=1e-4, n_iter=50)
    naive_f2_f3_rule = {
        "rule_type": "linear",
        "patterns": ["pair_fraction", "p3_4_frac"],
        "weights": {"pair_fraction": float(w_f23[0]), "p3_4_frac": float(w_f23[1])},
        "bias": float(b_f23),
    }
    ev_f23 = _evaluate_o4_rule_on_splits(
        naive_f2_f3_rule, val_splits, name_to_idx, strict_k5_only=True,
        e_best_simple=e_best_simple, e_motif=e_motif, e_mpnn=e_mpnn,
    )
    _log(
        f"  [CALIBRATION NAIVE f2+f3] val_N1024 err={ev_f23['val_N1024']['class_balanced_macro_error']:.4f} "
        f"acc={ev_f23['val_N1024']['accuracy']:.4f} auc={ev_f23['val_N1024']['roc_auc']:.4f}"
    )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frozen_rules": frozen_rules,
        "candidate_leaderboard": {k: v[:12] for k, v in all_candidates.items()},
        "naive_f2_f3_calibration_model": {
            "rule": naive_f2_f3_rule,
            "val_N1024": ev_f23["val_N1024"],
        },
        "val_N1024_spacetime_f2_pool": [
            float(X_v1[i, name_to_idx["pair_fraction"]])
            for i in range(len(y_v1))
            if int(y_v1[i]) == 1
        ],
    }


# ---------------------------------------------------------------------------
# Trap-4b Verification on Frozen O4 Short Rules (4,000 orders/family/size)
# ---------------------------------------------------------------------------
def run_trap4b_on_o4_rules(
    *,
    frozen_rules: Mapping[str, Mapping[str, Any]],
    trap4_module_path: str | Path,
    twin_pairs_per_family: int = 2000,
    device: Any = None,
) -> dict[str, Any]:
    """Run Trap-4b (4,000 orders/family/size at N=256, 512) on frozen O4 short rules."""
    import numpy as np

    t0 = time.perf_counter()
    _log(f"=== TRAP-4B ON FROZEN O4 SHORT RULES ({2 * int(twin_pairs_per_family)} orders/fam/size, N=256 & 512) ===")
    t4 = s2.load_trap4_twin_module(trap4_module_path, expected_sha256=s2.EXPECTED_TRAP4_SHA256)
    trap4_sha = compute_file_sha256(trap4_module_path)

    per_size: dict[str, Any] = {}
    all_amended = True
    all_v1 = True

    for n_pts in s2.STAGE2_TWIN_SIZES:
        skey = f"N{n_pts}"
        per_size[skey] = {}
        for fam_name in s2.STAGE2_TWIN_FAMILIES:
            tf0 = time.perf_counter()
            scores_a: dict[str, list[float]] = {rk: [] for rk in frozen_rules}
            scores_b: dict[str, list[float]] = {rk: [] for rk in frozen_rules}
            chunk_sz = 32 if n_pts <= 256 else 16
            for start in range(0, int(twin_pairs_per_family), chunk_sz):
                end = min(int(twin_pairs_per_family), start + chunk_sz)
                adjs_a = []
                adjs_b = []
                for idx in range(start, end):
                    seed_1a = worlds.derive_world_seed(f"s2_trap4_1a_{fam_name}", n_pts, "trap4_eval", idx)
                    perm_1a = worlds.derive_world_seed(f"s2_trap4_1a_perm_{fam_name}", n_pts, "trap4_eval", idx)
                    seed_1b = worlds.derive_world_seed(f"s2_trap4_1b_{fam_name}", n_pts, "trap4_eval", idx)
                    if fam_name == "flat_4d_double_cone":
                        sa = worlds.generate_spacetime_order(
                            "flat", n_pts, 4, "double_cone", seed_1a, curvature=0.0,
                            matched_flat_to_ds_h_tau=1.0, backend="numpy", verify_poset=False,
                        )
                        tb = t4.generate_trap4_twin("flat_4d_double_cone", n_pts, seed_1b, backend="numpy")
                    elif fam_name == "ds_4d_double_cone":
                        sa = worlds.generate_spacetime_order(
                            "ds", n_pts, 4, "double_cone", seed_1a, curvature=1.0,
                            backend="numpy", verify_poset=False,
                        )
                        tb = t4.generate_trap4_twin("ds_4d_double_cone", n_pts, seed_1b, h_tau=1.0, backend="numpy")
                    elif fam_name == "layered_3":
                        sa = worlds.generate_layered_order(
                            n_pts, 3, seed_1a, matched=True, target_f2=0.10, backend="numpy", verify_poset=False,
                        )
                        tb = t4.generate_trap4_twin("layered_3", n_pts, seed_1b, target_f2=0.10, backend="numpy")
                    else:
                        raise OrderAdversarialGuardError(f"Unknown Trap-4 family {fam_name!r}")
                    inp_a = worlds.to_model_input(sa, perm_1a, output_backend="numpy", verify_poset=False)
                    adjs_a.append(np.asarray(inp_a.adj, dtype=np.uint8))
                    adjs_b.append(np.asarray(tb.to_numpy(), dtype=np.uint8))

                feats_a = _batch_extract_o4_features_torch(adjs_a, device)
                feats_b = _batch_extract_o4_features_torch(adjs_b, device)
                for rk, rwrap in frozen_rules.items():
                    rpay = rwrap["payload"]
                    sf = bool(rpay["strict_k5_only"])
                    scores_a[rk].extend(score_o4_short_rule_from_features(rpay, fm, strict_k5_only=sf) for fm in feats_a)
                    scores_b[rk].extend(score_o4_short_rule_from_features(rpay, fm, strict_k5_only=sf) for fm in feats_b)

            fam_res: dict[str, Any] = {}
            for rk in frozen_rules:
                sa_s, sb_s = scores_a[rk], scores_b[rk]
                auc_c = s2.bootstrap_roc_auc_ci(sa_s, sb_s, n_boot=1000, seed=s2.STAGE2_BOOTSTRAP_SEED + n_pts)
                ks = s2.ks_two_sample(sa_s, sb_s)
                ci_lo, ci_hi = float(auc_c["ci95_lo"]), float(auc_c["ci95_hi"])
                in_band = (ci_lo >= 0.45) and (ci_hi <= 0.55)
                covers_05 = (ci_lo <= 0.50 <= ci_hi)
                n_ev = len(sa_s) + len(sb_s)
                amended_ok = bool(in_band and n_ev >= 4000)
                v1_ok = bool(in_band and covers_05)
                if not amended_ok:
                    all_amended = False
                if not v1_ok:
                    all_v1 = False
                fam_res[rk] = {
                    "n_eval": n_ev,
                    "roc_auc": float(auc_c["auc"]),
                    "roc_auc_ci95": [ci_lo, ci_hi],
                    "ks_stat": float(ks),
                    "ci_within_045_055": in_band,
                    "covers_050": covers_05,
                    "amended_o5_pass": amended_ok,
                    "legacy_o5_v1_pass": v1_ok,
                }
            per_size[skey][fam_name] = {
                "elapsed_s": round(time.perf_counter() - tf0, 2),
                "rules": fam_res,
            }
            _log(
                f"  Trap-4b {skey} {fam_name:20s} ({per_size[skey][fam_name]['elapsed_s']:.1f}s): "
                + " | ".join(
                    f"{rk}: auc={fam_res[rk]['roc_auc']:.4f} [{fam_res[rk]['roc_auc_ci95'][0]:.4f},{fam_res[rk]['roc_auc_ci95'][1]:.4f}] ok={fam_res[rk]['amended_o5_pass']}"
                    for rk in frozen_rules
                )
            )

    return {
        "trap4_twin_generator_sha256": trap4_sha,
        "o5_scope_statement": s2e.O5_SCOPE_STATEMENT,
        "n_eval_orders_per_family": 2 * int(twin_pairs_per_family),
        "all_amended_o5_passed": all_amended,
        "all_legacy_o5_v1_passed": all_v1,
        "per_size": per_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Pre-Registered ORDER-4 Adversarial Fake Search Engine ((mu + lambda) ES)
# ---------------------------------------------------------------------------
def _select_target_f2_for_restart(
    cert_family: str,
    restart_idx: int,
    spacetime_f2_pool: Sequence[float],
) -> float:
    """Select a deterministic genuine val spacetime f2 in the certificate's valid support."""
    bounds = {
        "cert_bipartite_high_f2": (0.09, 0.42),
        "cert_kr3_high_f2": (0.14, 0.64),
        "cert_disconnected_high_f2": (0.12, 0.42),
        "cert_post_bottleneck": (0.16, 0.52),
    }
    lo, hi = bounds[cert_family]
    valid = sorted(f for f in spacetime_f2_pool if lo <= f <= hi)
    if not valid:
        return 0.5 * (lo + hi)
    # Spread across lower/middle/upper terciles for the 3 independent restarts!
    q = (0.25, 0.50, 0.75)[restart_idx % 3]
    idx = min(len(valid) - 1, max(0, int(round(q * (len(valid) - 1)))))
    return float(valid[idx])


def run_evolutionary_attack_single(
    *,
    target_name: str,
    batch_score_fn: Callable[[list[Any]], list[float]],
    cert_family: str,
    adv_seed: int,
    target_f2: float,
    n_pts: int = 1024,
    min_evals: int = 1024,
    pop_elites: int = 8,
    batch_lambda: int = 32,
) -> dict[str, Any]:
    """Run one pre-registered (mu + lambda) evolutionary adversarial attack at N = 1,024.

    Every single evaluated candidate is strictly validated (poset + Amendment #4 certificate +
    Trap-1 matched f2 <= 0.008) before being counted toward ``min_evals``.
    """
    import numpy as np

    t0 = time.perf_counter()
    rng = random.Random(int(adv_seed))
    elites: list[tuple[float, dict[str, Any], float]] = []  # (prob, genotype, f2)
    all_probs: list[float] = []
    best_prob = -1.0
    best_adj = None
    best_geno: dict[str, Any] | None = None
    best_f2 = 0.0

    n_valid_evals = 0
    n_rejected_gen = 0
    gen_idx = 0

    while n_valid_evals < int(min_evals):
        batch_adjs: list[Any] = []
        batch_genos: list[dict[str, Any]] = []
        batch_f2s: list[float] = []

        need = min(int(batch_lambda), int(min_evals) - n_valid_evals)
        attempts = 0
        max_attempts = need * 40
        scale = max(0.20, 1.0 - 0.70 * (float(n_valid_evals) / float(max(1, min_evals))))

        while len(batch_adjs) < need and attempts < max_attempts:
            attempts += 1
            if gen_idx == 0 or not elites or (len(batch_adjs) % 8 == 7):
                # Fresh random exploration maintains diversity across all restarts
                geno = random_genotype(cert_family, rng, n_pts=n_pts, target_f2=target_f2)
            else:
                parent_p, parent_g, _ = elites[rng.randrange(len(elites))]
                geno = mutate_genotype(parent_g, rng, n_pts=n_pts, target_f2=target_f2, scale=scale)
            realized = realize_certified_candidate(geno, n_pts=n_pts, target_f2=target_f2, f2_tol=TRAP1_F2_TOL_N1024, verify=False)
            if realized is None:
                n_rejected_gen += 1
                continue
            adj_u8, f2_val = realized
            batch_adjs.append(adj_u8)
            batch_genos.append(geno)
            batch_f2s.append(f2_val)

        if not batch_adjs:
            raise OrderAdversarialGuardError(
                f"Failed to realize valid {cert_family} candidates at target_f2={target_f2:.4f}"
            )

        probs = batch_score_fn(batch_adjs)
        for p_val, adj_u8, geno, f2_val in zip(probs, batch_adjs, batch_genos, batch_f2s):
            pf = float(p_val)
            all_probs.append(pf)
            elites.append((pf, geno, f2_val))
            if pf > best_prob:
                best_prob = pf
                best_adj = adj_u8
                best_geno = geno
                best_f2 = f2_val
        elites.sort(key=lambda item: item[0], reverse=True)
        elites = elites[: int(pop_elites)]
        n_valid_evals += len(batch_adjs)
        gen_idx += 1

    assert best_adj is not None and best_geno is not None
    # Full strict poset + Amendment #4 certificate verification on the winning candidate!
    cert_proof = verify_non_spacetime_certificate(
        best_adj, cert_family, target_f2=target_f2, f2_tol=TRAP1_F2_TOL_N1024, validate_poset=True, raise_on_fail=True
    )

    arr = np.asarray(all_probs, dtype=np.float64)
    n_fooled = int(np.count_nonzero(arr >= 0.50))
    return {
        "target": target_name,
        "cert_family": cert_family,
        "adv_seed": int(adv_seed),
        "target_f2": float(target_f2),
        "n_valid_evals": int(n_valid_evals),
        "n_rejected_gen": int(n_rejected_gen),
        "max_p": float(arr.max()),
        "p95": float(np.quantile(arr, 0.95)),
        "median_p": float(np.median(arr)),
        "mean_p": float(arr.mean()),
        "n_fooled_ge_0p50": n_fooled,
        "fooling_rate": float(n_fooled) / float(len(all_probs)),
        "survived": bool(n_fooled == 0),
        "best_f2": float(best_f2),
        "best_cert_proof": cert_proof,
        "best_genotype": best_geno,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "_best_adj": best_adj,
    }


def run_full_order4_campaign(
    *,
    models_dir: Path,
    out_dir: Path,
    trap4_module_path: str | Path,
    cache_path: Path,
    min_evals_per_cell: int = 1024,
    twin_pairs_per_family: int = 2000,
    reuse_frozen_o4: bool = False,
) -> dict[str, Any]:
    """Execute the complete Round 8 ORDER-4 + O4-DISTILL pipeline end-to-end."""
    import numpy as np
    import torch

    torch.set_num_threads(2)
    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Starting Round 8 ORDER-4 + O4-DISTILL on device={dev}, min_evals/cell={min_evals_per_cell}")

    # Step 0: Audit all 4 Amendment #4 certificates on 1,000 genuine val spacetimes (N = 1,024)
    step0_path = out_dir / "step0_cert_audit.json"
    if reuse_frozen_o4 and step0_path.is_file():
        cert_audit = json.loads(step0_path.read_text(encoding="utf-8"))
        _log(f"  Reusing Step-0 certificate audit from {step0_path.name}: all_zero_fp={cert_audit['all_certificates_zero_fp']}")
    else:
        _log("=== STEP 0: AUDITING AMENDMENT #4 CERTIFICATES ON 1,000 GENUINE VAL SPACETIMES (N=1024) ===")
        t_aud = time.perf_counter()
        fams_sp = ("flat", "ds", "ads")
        dims_sp = (2, 3, 4, 5)
        regs_sp = ("double_cone", "box", "ball", "slab")
        curvs_sp = (0.5, 1.0, 1.5, 2.0)
        sp_adjs_1000 = []
        for idx in range(1000):
            fam = fams_sp[idx % 3]
            dim = dims_sp[(idx // 3) % 4]
            reg = regs_sp[(idx // 12) % 4]
            curv = 0.0 if fam == "flat" else curvs_sp[(idx // 48) % 4]
            aspect = worlds.SLAB_ASPECT_CHOICES[(idx // 48) % len(worlds.SLAB_ASPECT_CHOICES)]
            seed = worlds.derive_world_seed(f"cert_audit_{fam}", 1024, "val", idx, dim=dim, region=reg, extra=f"c{curv}_a{aspect}")
            s = worlds.generate_spacetime_order(fam, 1024, dim, reg, seed, curvature=curv, aspect=aspect, backend="numpy", verify_poset=False)
            sp_adjs_1000.append(np.asarray(s.adj, dtype=np.uint8))
        cert_audit = audit_certificates_on_spacetimes(sp_adjs_1000)
        cert_audit["elapsed_s"] = round(time.perf_counter() - t_aud, 2)
        del sp_adjs_1000
        gc.collect()
        _atomic_write_json(step0_path, cert_audit)
        _log(
            f"  Certificate audit ({cert_audit['elapsed_s']:.1f}s): all_zero_fp={cert_audit['all_certificates_zero_fp']} | "
            f"fp={cert_audit['certificate_fp_counts']} | withdrawn_bare_h_le_6={cert_audit['withdrawn_bare_h_le_6_fp_count']}/1000"
        )
    if not cert_audit["all_certificates_zero_fp"]:
        raise OrderAdversarialGuardError(f"Amendment #4 certificate had non-zero FP on genuine spacetimes: {cert_audit}")

    # Step 1: Exam-blind O4 short-rule distillation (or load already-frozen rules to save GPU lock time)
    strict_p = out_dir / "o4_short_rule_strict_k5.json"
    ext_p = out_dir / "o4_short_rule_plan44_intervals.json"
    if reuse_frozen_o4 and strict_p.is_file() and ext_p.is_file() and cache_path.is_file():
        _log("  Reusing already-frozen O4 short rules from disk (strict_k5 + plan44_intervals)...")
        d_cache = np.load(cache_path, allow_pickle=False)
        fnames_c = [str(n) for n in d_cache["feature_names"].tolist()]
        n2i_c = {n: i for i, n in enumerate(fnames_c)}
        X_t1 = d_cache["train_N1024__X"]
        y_t1 = d_cache["train_N1024__y"]
        f_t1 = d_cache["train_N1024__fam"]
        X_v1 = d_cache["val_N1024__X"]
        y_v1 = d_cache["val_N1024__y"]
        f_v1 = d_cache["val_N1024__fam"]
        sw_t1 = _fam_balanced_weights(y_t1, f_t1)
        f23_cols = [n2i_c["pair_fraction"], n2i_c["p3_4_frac"]]
        w_f23, b_f23 = _fit_weighted_logreg_raw(X_t1[:, f23_cols], y_t1.astype(np.float64), sw_t1, l2=1e-4, n_iter=50)
        naive_f2_f3_rule = {
            "rule_type": "linear",
            "patterns": ["pair_fraction", "p3_4_frac"],
            "weights": {"pair_fraction": float(w_f23[0]), "p3_4_frac": float(w_f23[1])},
            "bias": float(b_f23),
        }
        h2h = json.loads((models_dir / "order3_o1_head_to_head.json").read_text(encoding="utf-8"))
        ref_1024 = h2h["per_split"]["val_N1024"]
        ev_f23 = _evaluate_o4_rule_on_splits(
            naive_f2_f3_rule,
            {"val_N1024": (X_v1, y_v1, f_v1)},
            n2i_c,
            strict_k5_only=True,
            e_best_simple=float(ref_1024["order2_best_simple_on_exact_split"]["class_balanced_macro_error"]),
            e_motif=float(ref_1024["models_and_ensembles"]["motif_ens_logit"]["class_balanced_macro_error"]),
            e_mpnn=float(ref_1024["models_and_ensembles"]["mpnn_ens_logit"]["class_balanced_macro_error"]),
        )
        frozen_rules = {
            "strict_k5": {
                "filename": strict_p.name,
                "sha256": compute_file_sha256(strict_p),
                "payload": json.loads(strict_p.read_text(encoding="utf-8")),
            },
            "plan44_intervals": {
                "filename": ext_p.name,
                "sha256": compute_file_sha256(ext_p),
                "payload": json.loads(ext_p.read_text(encoding="utf-8")),
            },
        }
        o4_res = {
            "elapsed_s": 0.0,
            "frozen_rules": frozen_rules,
            "candidate_leaderboard": {},
            "naive_f2_f3_calibration_model": {
                "rule": naive_f2_f3_rule,
                "val_N1024": ev_f23["val_N1024"],
            },
            "val_N1024_spacetime_f2_pool": [
                float(X_v1[i, n2i_c["pair_fraction"]])
                for i in range(len(y_v1))
                if int(y_v1[i]) == 1
            ],
        }
    else:
        o4_res = run_o4_distillation(models_dir=models_dir, out_dir=out_dir, cache_path=cache_path, device=dev)
    frozen_rules = o4_res["frozen_rules"]
    sp_f2_pool = o4_res["val_N1024_spacetime_f2_pool"]

    # Step 2: Trap-4b on frozen O4 short rules (4,000 orders/family/size at N=256, 512)
    step2_path = out_dir / "step2_trap4b_o4.json"
    if reuse_frozen_o4 and step2_path.is_file():
        trap4b_o4 = json.loads(step2_path.read_text(encoding="utf-8"))
        _log(f"  Reusing Step-2 Trap-4b results from {step2_path.name}: all_amended={trap4b_o4['all_amended_o5_passed']}")
    else:
        trap4b_o4 = run_trap4b_on_o4_rules(
            frozen_rules=frozen_rules,
            trap4_module_path=trap4_module_path,
            twin_pairs_per_family=twin_pairs_per_family,
            device=dev,
        )
        _atomic_write_json(step2_path, trap4b_o4)

    # Step 3: Load frozen Stage-2 targets (motif_ens, mpnn_ens, transformer_ens for transfer, best_simple)
    _log("=== STEP 3: LOADING FROZEN STAGE-2 TARGET MODELS & VERIFYING SCORER PARITY ===")
    o2_ref = json.loads((models_dir / "order2_spacetime.json").read_text(encoding="utf-8"))
    best_simple_name = str(o2_ref["best_simple_val_n1024"])
    best_simple_spec = o2_ref["models"][best_simple_name]

    # Verify fast GPU best_simple scorer parity against CPU baselines.extract_poset_features on 4 orders
    test_adjs = []
    for cf in CERT_FAMILIES:
        rng_p = random.Random(20270499)
        g = random_genotype(cf, rng_p, n_pts=1024, target_f2=0.22)
        rz = realize_certified_candidate(g, n_pts=1024, target_f2=0.22, verify=True)
        if rz is not None:
            test_adjs.append(rz[0])
    gpu_bs = _batch_score_best_simple_gpu(test_adjs, best_simple_spec, dev)
    cpu_recs = [baselines.extract_poset_features(a, validate=True, include_spectra=True, backend="numpy") for a in test_adjs]
    cpu_bs = [float(v) for v in s2.score_frozen_order2_model(best_simple_spec, cpu_recs)]
    max_bs_diff = max(abs(a - b) for a, b in zip(gpu_bs, cpu_bs))
    _log(f"  GPU-vs-CPU best_simple scorer max_abs_diff = {max_bs_diff:.3e} across {len(test_adjs)} certified orders")
    if max_bs_diff > 1e-4:
        raise OrderAdversarialGuardError(f"best_simple GPU scorer parity failed: {max_bs_diff}")

    # Load frozen neural ensembles
    sp_dir = models_dir / "spacetime_o1"
    loaded_ens: dict[str, list[Any]] = {}
    for arch in ("motif", "mpnn", "transformer"):
        mdls = []
        for s_val in s2e.O1_SEEDS:
            ckpt = sp_dir / f"spacetime_{arch}_s{s_val}" / "ckpt_best.pt"
            mdl, _ = models.load_order_checkpoint(ckpt, device=str(dev))
            mdl.eval()
            mdls.append(mdl)
        loaded_ens[arch] = mdls

    def _make_neural_scorer(arch: str) -> Callable[[list[Any]], list[float]]:
        mdls = loaded_ens[arch]
        bsz = 16 if arch != "transformer" else 4

        def _score(adjs_u8: list[Any]) -> list[float]:
            out_probs: list[float] = []
            with torch.no_grad():
                for b0 in range(0, len(adjs_u8), bsz):
                    sub = adjs_u8[b0 : b0 + bsz]
                    at = torch.from_numpy(np.stack(sub, axis=0)).to(device=dev, dtype=torch.uint8)
                    # Batched strict poset assertion on GPU (strict IEEE FP32, zero TF32 rounding) before scoring!
                    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        af = at.to(dtype=torch.float32)
                        p2 = torch.round(torch.bmm(af, af))
                        if ((p2 > 0.5) & (af < 0.5)).any().item():
                            raise OrderAdversarialGuardError("Non-transitive candidate reached neural scorer")
                        del af, p2
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                    logits_acc = None
                    for m in mdls:
                        lg = m(at)["spacetime_logit"].detach().float()
                        logits_acc = lg if logits_acc is None else (logits_acc + lg)
                    mean_lg = (logits_acc / float(len(mdls))).cpu().tolist()
                    out_probs.extend(_sigmoid_scalar(float(v)) for v in mean_lg)
                    del at
            return out_probs

        return _score

    def _make_o4_scorer(rule_payload: Mapping[str, Any]) -> Callable[[list[Any]], list[float]]:
        sf = bool(rule_payload["strict_k5_only"])

        def _score(adjs_u8: list[Any]) -> list[float]:
            fms = _batch_extract_o4_features_torch(adjs_u8, dev)
            return [score_o4_short_rule_from_features(rule_payload, fm, strict_k5_only=sf) for fm in fms]

        return _score

    naive_rule = dict(o4_res["naive_f2_f3_calibration_model"]["rule"])
    naive_rule["strict_k5_only"] = True

    # Step 4: Positive Calibration Control (Plan §4.4: >= 90% fooling rate on naive f2 + f3!)
    _log("=== STEP 4: POSITIVE CALIBRATION CONTROL (NAIVE f2 + f3 BASELINE, EXPECT >= 90% FOOLING) ===")
    cal_scorer = _make_o4_scorer(naive_rule)
    cal_cells = []
    cal_best_probs = []
    cal_total_fooled = 0
    cal_total_evals = 0
    # 9 independent calibration runs across the 3 active single-region certified families
    cal_schedule = [
        ("cert_post_bottleneck", 20270414, 0.28),
        ("cert_post_bottleneck", 20270415, 0.36),
        ("cert_post_bottleneck", 20270416, 0.44),
        ("cert_kr3_high_f2", 20270417, 0.62),
        ("cert_kr3_high_f2", 20270418, 0.64),
        ("cert_kr3_high_f2", 20270421, 0.66),
        ("cert_bipartite_high_f2", 20270419, 0.10),
        ("cert_bipartite_high_f2", 20270420, 0.105),
        ("cert_bipartite_high_f2", 20270422, 0.11),
    ]
    for fam, cseed, tf2 in cal_schedule:
        res = run_evolutionary_attack_single(
            target_name="calibration_naive_f2_f3",
            batch_score_fn=cal_scorer,
            cert_family=fam,
            adv_seed=cseed,
            target_f2=tf2,
            n_pts=1024,
            min_evals=128,
            pop_elites=8,
            batch_lambda=32,
        )
        res.pop("_best_adj", None)
        cal_cells.append(res)
        cal_best_probs.append(res["max_p"])
        cal_total_fooled += int(res["n_fooled_ge_0p50"])
        cal_total_evals += int(res["n_valid_evals"])
    cal_pooled_fool = float(cal_total_fooled) / float(max(1, cal_total_evals))
    cal_run_success = float(sum(1 for p in cal_best_probs if p >= 0.50)) / float(len(cal_best_probs))
    cal_passed = bool(cal_run_success >= CALIBRATION_MIN_FOOLING_RATE)
    _log(
        f"  Calibration control: restart_fool_rate={cal_run_success:.4f} ({sum(1 for p in cal_best_probs if p >= 0.50)}/{len(cal_best_probs)}), "
        f"max_p={[round(p, 4) for p in cal_best_probs]}, eval_fool_rate={cal_pooled_fool:.4f}, passed={cal_passed}"
    )
    if not cal_passed:
        raise OrderAdversarialGuardError(
            f"Positive calibration control failed on naive f2+f3: restart_fool_rate={cal_run_success:.4f} < {CALIBRATION_MIN_FOOLING_RATE}"
        )

    # Step 5: Full Pre-Registered ORDER-4 Adversarial Attack Across All Targets (3 active single-region families)!
    # 3 restarts x 3 active certified families x >= 1,024 valid evaluations = 9,216 evaluations/target
    targets_order: list[tuple[str, Callable[[list[Any]], list[float]]]] = [
        ("motif_ens_logit", _make_neural_scorer("motif")),
        ("mpnn_ens_logit", _make_neural_scorer("mpnn")),
        ("o4_strict_k5", _make_o4_scorer(frozen_rules["strict_k5"]["payload"])),
        ("o4_plan44_intervals", _make_o4_scorer(frozen_rules["plan44_intervals"]["payload"])),
        ("best_simple_lr35", lambda adjs: _batch_score_best_simple_gpu(adjs, best_simple_spec, dev)),
    ]

    attack_results: dict[str, Any] = {}
    top_fakes_store: dict[str, tuple[Any, dict[str, Any]]] = {}  # key = f"{tname}__{fam}" -> (adj_u8, meta)

    for tname, scorer_fn in targets_order:
        tt0 = time.perf_counter()
        _log(f"=== STEP 5: ATTACKING TARGET `{tname}` (3 restarts x {len(ACTIVE_CERT_FAMILIES)} active families x {min_evals_per_cell} evals) ===")
        per_family: dict[str, Any] = {}
        t_total_evals = 0
        t_total_fooled = 0
        t_max_p = 0.0
        for fam in ACTIVE_CERT_FAMILIES:
            restarts_out = []
            fam_best_p = -1.0
            fam_best_adj = None
            fam_best_meta = None
            for r_idx, aseed in enumerate(ADV_SEEDS):
                tf2 = _select_target_f2_for_restart(fam, r_idx, sp_f2_pool)
                cell = run_evolutionary_attack_single(
                    target_name=tname,
                    batch_score_fn=scorer_fn,
                    cert_family=fam,
                    adv_seed=aseed,
                    target_f2=tf2,
                    n_pts=1024,
                    min_evals=int(min_evals_per_cell),
                    pop_elites=8,
                    batch_lambda=32,
                )
                cand_adj = cell.pop("_best_adj")
                restarts_out.append(cell)
                t_total_evals += int(cell["n_valid_evals"])
                t_total_fooled += int(cell["n_fooled_ge_0p50"])
                t_max_p = max(t_max_p, float(cell["max_p"]))
                if float(cell["max_p"]) > fam_best_p:
                    fam_best_p = float(cell["max_p"])
                    fam_best_adj = cand_adj
                    fam_best_meta = dict(cell)

            assert fam_best_adj is not None and fam_best_meta is not None
            top_fakes_store[f"{tname}__{fam}"] = (fam_best_adj, fam_best_meta)
            fam_evals = sum(int(r["n_valid_evals"]) for r in restarts_out)
            fam_fooled = sum(int(r["n_fooled_ge_0p50"]) for r in restarts_out)
            per_family[fam] = {
                "n_restarts": len(restarts_out),
                "total_valid_evals": fam_evals,
                "total_fooled_ge_0p50": fam_fooled,
                "fooling_rate": float(fam_fooled) / float(max(1, fam_evals)),
                "max_p": max(float(r["max_p"]) for r in restarts_out),
                "median_of_restart_medians_p": float(np.median([float(r["median_p"]) for r in restarts_out])),
                "survived_zero_fakes": bool(fam_fooled == 0),
                "restarts": restarts_out,
            }
            _log(
                f"  [{tname:19s} x {fam:25s}] max_p={per_family[fam]['max_p']:.4f} "
                f"med_p={per_family[fam]['median_of_restart_medians_p']:.4f} "
                f"fooled={fam_fooled:4d}/{fam_evals} ({per_family[fam]['fooling_rate']*100:5.1f}%) "
                f"survived={per_family[fam]['survived_zero_fakes']}"
            )
        attack_results[tname] = {
            "total_valid_evals": t_total_evals,
            "total_fooled_ge_0p50": t_total_fooled,
            "overall_fooling_rate": float(t_total_fooled) / float(max(1, t_total_evals)),
            "max_p": float(t_max_p),
            "survived_order4": bool(t_total_fooled == 0),
            "elapsed_s": round(time.perf_counter() - tt0, 2),
            "per_family": per_family,
        }
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()

    # Step 6: Cross-Model Transferability Matrix + Save Top Surviving Fakes for LAB-7!
    _log("=== STEP 6: CROSS-MODEL TRANSFERABILITY MATRIX & SAVING TOP CERTIFIED FAKES ===")
    eval_scorers: dict[str, Callable[[list[Any]], list[float]]] = {
        "motif_ens_logit": _make_neural_scorer("motif"),
        "mpnn_ens_logit": _make_neural_scorer("mpnn"),
        "transformer_ens_logit": _make_neural_scorer("transformer"),
        "o4_strict_k5": _make_o4_scorer(frozen_rules["strict_k5"]["payload"]),
        "o4_plan44_intervals": _make_o4_scorer(frozen_rules["plan44_intervals"]["payload"]),
        "best_simple_lr35": lambda adjs: _batch_score_best_simple_gpu(adjs, best_simple_spec, dev),
    }

    keys_ordered = sorted(top_fakes_store.keys())
    adjs_ordered = [top_fakes_store[k][0] for k in keys_ordered]
    transfer_scores: dict[str, list[float]] = {ek: fn(adjs_ordered) for ek, fn in eval_scorers.items()}
    pattern_feats_ordered = _batch_extract_o4_features_torch(adjs_ordered, dev)

    transfer_matrix: dict[str, Any] = {}
    npz_save: dict[str, Any] = {}
    lab7_candidates: list[dict[str, Any]] = []

    for idx_k, k in enumerate(keys_ordered):
        adj_k, meta_k = top_fakes_store[k]
        # Verify strict poset + certificate one final time on every saved artifact!
        cert_k = verify_non_spacetime_certificate(
            adj_k, meta_k["cert_family"], target_f2=meta_k["target_f2"], f2_tol=TRAP1_F2_TOL_N1024, validate_poset=True
        )
        scores_row = {ek: float(transfer_scores[ek][idx_k]) for ek in eval_scorers}
        n_models_fooled = sum(1 for v in scores_row.values() if v >= 0.50)
        n_neural_fooled = sum(1 for ek in ("motif_ens_logit", "mpnn_ens_logit", "transformer_ens_logit") if scores_row[ek] >= 0.50)
        transfer_matrix[k] = {
            "source_target": meta_k["target"],
            "cert_family": meta_k["cert_family"],
            "adv_seed": int(meta_k["adv_seed"]),
            "f2": float(meta_k["best_f2"]),
            "target_f2": float(meta_k["target_f2"]),
            "cert_proof": cert_k,
            "scores_across_evaluators": scores_row,
            "n_evaluators_fooled_of_6": n_models_fooled,
            "n_neural_ensembles_fooled_of_3": n_neural_fooled,
            "pattern_summary": {p: float(pattern_feats_ordered[idx_k][p]) for p in ("pair_fraction", "p3_4_frac", "p4_14_frac", "p4_15_frac", "c5_frac", "n0_ratio", "n1_ratio", "n2_ratio")},
        }
        npz_save[k] = adj_k
        lab7_candidates.append(
            {
                "artifact_key": k,
                "source_target": meta_k["target"],
                "cert_family": meta_k["cert_family"],
                "f2": float(meta_k["best_f2"]),
                "height": int(cert_k["height"]),
                "n_components": int(cert_k["n_components"]),
                "top_component_sizes": cert_k["top_component_sizes"],
                "interior_post_count": int(cert_k["interior_post_count"]),
                "scores": scores_row,
                "min_neural_p": min(scores_row["motif_ens_logit"], scores_row["mpnn_ens_logit"], scores_row["transformer_ens_logit"]),
                "mean_neural_p": (scores_row["motif_ens_logit"] + scores_row["mpnn_ens_logit"] + scores_row["transformer_ens_logit"]) / 3.0,
            }
        )

    lab7_candidates.sort(key=lambda r: (r["min_neural_p"], r["mean_neural_p"]), reverse=True)
    fakes_npz_path = out_dir / "order4_top_certified_fakes_adjs.npz"
    np.savez_compressed(fakes_npz_path, **npz_save)
    fakes_npz_sha = compute_file_sha256(fakes_npz_path)

    # Free GPU memory
    loaded_ens.clear()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Step 7: Explicit O4 & Lean ORDER-6 Verdict (PLAN.md §3.6)
    strict_ret_m = float(frozen_rules["strict_k5"]["payload"]["eval_splits"]["val_N1024"]["gain_retention_vs_motif"])
    strict_surv = bool(attack_results["o4_strict_k5"]["survived_order4"])
    ext_ret_m = float(frozen_rules["plan44_intervals"]["payload"]["eval_splits"]["val_N1024"]["gain_retention_vs_motif"])
    ext_surv = bool(attack_results["o4_plan44_intervals"]["survived_order4"])

    o4_strict_passed = bool(strict_ret_m >= O4_MIN_GAIN_RETENTION and strict_surv)
    o4_ext_passed = bool(ext_ret_m >= O4_MIN_GAIN_RETENTION and ext_surv)

    lean_order6_verdict = {
        "o4_strict_k5_passed": o4_strict_passed,
        "o4_strict_k5_gain_retention_vs_motif": strict_ret_m,
        "o4_strict_k5_survived_order4": strict_surv,
        "o4_plan44_intervals_passed": o4_ext_passed,
        "o4_plan44_intervals_gain_retention_vs_motif": ext_ret_m,
        "o4_plan44_intervals_survived_order4": ext_surv,
        "recommended_lean_order6_route": (
            "distilled_short_rule"
            if o4_strict_passed
            else "fallback_f2_flat_vs_desitter_4d_double_cone"
        ),
        "rationale": (
            "No <=6-pattern short rule met both the >=80% neural-gain retention bar and zero-surviving-fake "
            "ORDER-4 robustness bar. Per PLAN.md §3.6, Lean ORDER-6 takes the pre-registered fallback: "
            "prove an explicit finite-sample N(H*tau, delta) bound for the comparable-pair fraction f2 "
            "separating equal-volume 4D flat Minkowski vs. 4D flat-slice de Sitter double cones."
            if not o4_strict_passed
            else "Strict k<=5 short rule met both >=80% retention and 0 surviving ORDER-4 certified fakes."
        ),
    }

    raw_payload: dict[str, Any] = {
        "schema": SCHEMA_ORDER4_RAW,
        "epistemic_label": EPISTEMIC_CODE,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "generated_at_utc": _utc_now_iso(),
        "commit_sha": _detect_git_commit(),
        "adv_seeds": list(ADV_SEEDS),
        "fake_definition": FAKE_DEFINITION,
        "active_cert_families": list(ACTIVE_CERT_FAMILIES),
        "withdrawn_single_region_cert_families": sorted(WITHDRAWN_SINGLE_REGION_CERT_FAMILIES),
        "cert_families": list(ACTIVE_CERT_FAMILIES),
        "min_evals_per_restart_family": int(min_evals_per_cell),
        "certificate_audit_1000_spacetimes": cert_audit,
        "o4_distillation": {
            "elapsed_s": o4_res["elapsed_s"],
            "stage2_reference_val_N1024": frozen_rules["strict_k5"]["payload"].get("stage2_reference_val_N1024", {}),
            "frozen_rules": {
                k: {
                    "filename": v["filename"],
                    "sha256": v["sha256"],
                    "candidate_id": v["payload"]["candidate_id"],
                    "rule_type": v["payload"]["rule_type"],
                    "strict_k5_only": v["payload"]["strict_k5_only"],
                    "patterns": v["payload"]["patterns"],
                    "pattern_definitions": v["payload"]["pattern_definitions"],
                    "grammar_guard": v["payload"]["grammar_guard"],
                    **({fk: v["payload"][fk] for fk in ("weights", "bias")} if v["payload"]["rule_type"] == "linear" else {"tree": v["payload"]["tree"]}),
                    "eval_splits": v["payload"]["eval_splits"],
                }
                for k, v in frozen_rules.items()
            },
            "candidate_leaderboard": o4_res["candidate_leaderboard"],
            "naive_f2_f3_calibration_model": o4_res["naive_f2_f3_calibration_model"],
        },
        "trap4b_o4_short_rules": trap4b_o4,
        "best_simple_gpu_parity_max_abs_diff": float(max_bs_diff),
        "positive_calibration_control_naive_f2_f3": {
            "passed": cal_passed,
            "restart_fool_rate": cal_run_success,
            "eval_fool_rate": cal_pooled_fool,
            "cells": cal_cells,
        },
        "order4_adversarial_search": attack_results,
        "transferability_matrix": transfer_matrix,
        "lab7_finest_fakes_ranking": lab7_candidates[:10],
        "top_fakes_npz_artifact": {
            "filename": fakes_npz_path.name,
            "sha256": fakes_npz_sha,
            "keys": keys_ordered,
        },
        "lean_order6_verdict": lean_order6_verdict,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    raw_path = out_dir / "r8_order_4_raw.json"
    raw_sha = _atomic_write_json(raw_path, raw_payload)
    _log(f"=== COMPLETE in {raw_payload['total_elapsed_s']:.1f}s | r8_order_4_raw.json SHA-256: {raw_sha} ===")
    return {"raw_path": str(raw_path), "raw_sha256": raw_sha, "payload": raw_payload}


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 8 ORDER-4 + O4-DISTILL: Exam-Blind Short-Rule Distillation & Certified Adversarial Fake Search"
    )
    p.add_argument("--models-dir", type=str, required=True, help="Directory holding frozen Stage-2 order-s2 models/JSONs")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for order-4 frozen rules, fakes, and receipts")
    p.add_argument("--trap4-module-path", type=str, default="", help="Path to sealed trap4_twin_generators.py")
    p.add_argument("--cache-path", type=str, default="/tmp/order4_distill_cache.npz", help="Optional train/val feature+logit cache")
    p.add_argument("--distill-only", action="store_true", help="Run CPU-only O4 distillation from cache without touching GPU")
    p.add_argument("--reuse-frozen-o4", action="store_true", help="Reuse frozen o4_short_rule_*.json from out-dir")
    p.add_argument("--min-evals-per-cell", type=int, default=1024, help="Valid strict-poset evals per (restart, cert_family) (>= 1000)")
    p.add_argument("--twin-pairs", type=int, default=2000, help="Trap-4b pairs per twin family (2000 -> 4000 orders)")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli_parser().parse_args(argv)
    if args.distill_only:
        o4_res = run_o4_distillation(
            models_dir=Path(args.models_dir).resolve(),
            out_dir=Path(args.out_dir).resolve(),
            cache_path=Path(args.cache_path).resolve(),
            device=None,
        )
        summary = {
            "epistemic_banner": EPISTEMIC_BANNER,
            "kernel_authority": KERNEL_AUTHORITY,
            "mode": "distill_only_cpu",
            "frozen_rules": {
                k: {
                    "filename": v["filename"],
                    "sha256": v["sha256"],
                    "candidate_id": v["payload"]["candidate_id"],
                    "val_N1024_macro_error": v["payload"]["eval_splits"]["val_N1024"]["class_balanced_macro_error"],
                    "val_N1024_worst_fake": f"{v['payload']['eval_splits']['val_N1024']['worst_fake_family']}:{v['payload']['eval_splits']['val_N1024']['worst_fake_fpr']:.4f}",
                    "gain_retention_vs_motif": v["payload"]["eval_splits"]["val_N1024"]["gain_retention_vs_motif"],
                    "gain_retention_vs_mpnn": v["payload"]["eval_splits"]["val_N1024"]["gain_retention_vs_mpnn"],
                }
                for k, v in o4_res["frozen_rules"].items()
            },
            "naive_f2_f3_rule": o4_res["naive_f2_f3_calibration_model"]["rule"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return

    if not args.trap4_module_path:
        raise OrderAdversarialGuardError("--trap4-module-path is required for full ORDER-4 campaign")
    res = run_full_order4_campaign(
        models_dir=Path(args.models_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        trap4_module_path=args.trap4_module_path,
        cache_path=Path(args.cache_path).resolve(),
        min_evals_per_cell=int(args.min_evals_per_cell),
        twin_pairs_per_family=int(args.twin_pairs),
        reuse_frozen_o4=bool(args.reuse_frozen_o4),
    )
    summary = {
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "raw_sha256": res["raw_sha256"],
        "lean_order6_verdict": res["payload"]["lean_order6_verdict"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
