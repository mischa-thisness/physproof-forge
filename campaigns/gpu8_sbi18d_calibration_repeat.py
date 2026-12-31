#!/usr/bin/env python3
"""GPU-8: High-N Repeat of the Failed 18D `affine_ensemble_5x` Calibration Test.

Pure Python >= 3.10 standard library core at import time (`pyproject.toml`
`dependencies = []`, `kernel_authority == 0`, strictly quarantined as
`class_c_empirical_quarantined` / `class_c_empirical_unverified_by_kernel`).

Repeats the `2026-12-28` in-distribution false-rejection failure of
`affine_ensemble_5x` (`10 / 150 = 6.667% > 5.0%`, `wave2/sbi_flow_boed_18d.py`)
across `N = 5,000` primary trials (`1,000` SM null + `4,000` BSM prior) plus
`4` independent full retraining replicates (`4 x 1,000 = 4,000` additional
trials; `9,000` total `affine_ensemble_5x` trials) and a side-by-side
`cfm_flow_matching` reference (`5,000` identical trials), locking every
threshold, simulator parameter, estimator hyperparameter, and seed schedule
verbatim beforehand (`docs/research/2026-12-30_gpu8_calibration_repeat_protocol.md`).

Enforces fail-closed guards against:
  1. Moving `chi2_threshold = 25.18817957197117` (`chi2.ppf(0.995, df=10)`),
     `id_fpr_alpha = 0.05`, or the strict `>` rejection operator.
  2. Altering estimator hyperparameters (`18D`/`28D`, `5` members, `8` layers,
     `hidden=256`, `36` epochs, `n_train=100_000`, `512` requested / `510`
     effective draws per trial, `20%` SM / `80%` BSM mixture) or shrinking
     `primary_n_trials` below `2,000`.
  3. Selective sub-run filtering (missing, skipped, duplicated, or out-of-range
     trial seeds; omitted retraining replicates).
  4. Per-trial relabeling (`rejected != (best_chi2 > chi2_threshold)`),
     aggregate count/FPR drift, or trial-log SHA-256 mismatch.
  5. Dishonest verdicts (claiming `GATE_PASS` when `empirical_fpr > 0.05` or
     mislabeling the exact Clopper-Pearson 95% CI classification).
  6. Class-C quarantine violations, missing live `flavio==2.8.0` anchoring,
     non-finite floats, or PII/local-path leakage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    assert_zero_pii,
    find_pii_or_local_paths,
)
from wave2.sbi_flow_boed_18d import (
    EPISTEMIC_CLASS_C_QUARANTINED,
    ID_MAX_FALSE_REJECTION,
    KERNEL_AUTHORITY_FORGE,
    PARAM_NAMES_18D,
)

SCHEMA_GPU8_REPEAT = "physproof-gpu8-sbi18d-calibration-repeat/v1"
SCHEMA_GPU8_PROTOCOL = "physproof-gpu8-sbi18d-calibration-protocol/v1"
PROTOCOL_DOC_PATH = "docs/research/2026-12-30_gpu8_calibration_repeat_protocol.md"
PROTOCOL_LOCK_COMMIT = "4d7c1edc801bd087f36ed0845ad60b259309c7d0"

TARGET_ESTIMATOR_NAME = "affine_ensemble_5x"
REFERENCE_ESTIMATOR_NAME = "cfm_flow_matching"

# Exact locked simulator, estimator, and threshold constants from wave2/sbi_flow_boed_18d.py (37ec04f)
LOCKED_PARAM_DIM = len(PARAM_NAMES_18D)  # 18
LOCKED_OBS_DIM = 28
LOCKED_DF_RESID = LOCKED_OBS_DIM - LOCKED_PARAM_DIM  # 10
LOCKED_CHI2_QUANTILE = 0.995
LOCKED_ID_FPR_ALPHA = float(ID_MAX_FALSE_REJECTION)  # 0.05
LOCKED_REJECTION_OP = ">"

LOCKED_N_DRAWS_REQUESTED = 512
LOCKED_N_MEMBERS = 5
LOCKED_DRAWS_PER_MEMBER = LOCKED_N_DRAWS_REQUESTED // LOCKED_N_MEMBERS  # 102
LOCKED_EFFECTIVE_DRAWS_PER_TRIAL = LOCKED_DRAWS_PER_MEMBER * LOCKED_N_MEMBERS  # 510
LOCKED_SM_FRACTION = 0.20
LOCKED_PRIOR_STD = 0.85

LOCKED_N_TRAIN = 100_000
LOCKED_BATCH_SIZE = 2048
LOCKED_EPOCHS = 36
LOCKED_LR = 1.5e-3
LOCKED_WEIGHT_DECAY = 1e-4
LOCKED_CLIP_GRAD_NORM = 5.0
LOCKED_N_LAYERS = 8
LOCKED_HIDDEN = 256
LOCKED_SIM_SEED = 20261220

LOCKED_FLAVIO_VERSION = "2.8.0"
LOCKED_WILSON_VERSION = "2.5.2"
LOCKED_FLAVIO_ANCHORED_OBS = 6

# Pre-registered repeat trial counts & deterministic contiguous seed ranges
MIN_PRIMARY_TRIALS = 2000
PRIMARY_N_TRIALS = 5000
PRIMARY_SM_TRIALS = 1000
PRIMARY_BSM_TRIALS = 4000
PRIMARY_BASE_SEED = 2026123000
PRIMARY_TRAIN_DATA_SEED = 20261220
PRIMARY_MEMBER_SEEDS: Tuple[int, ...] = (1000, 1001, 1002, 1003, 1004)
POSTERIOR_LATENT_SEED_OFFSET = 10_000_000

OOD_N_TRIALS = 1000
OOD_BASE_SEED = 2026140000
CFM_TRAIN_SEED = 2026
CFM_EPOCHS = 55
CFM_HIDDEN = 384
CFM_STEPS = 24

PRIOR_FAILURE_K = 10
PRIOR_FAILURE_N = 150

VALID_CALIBRATION_VERDICTS: Tuple[str, ...] = (
    "EXCEEDS_5PCT_CONFIRMED",
    "BELOW_OR_AT_5PCT_CONFIRMED",
    "STRADDLES_5PCT_BOUNDARY",
)


@dataclass(frozen=True)
class ReplicateSpec:
    replicate_id: str
    train_data_seed: int
    member_seeds: Tuple[int, ...]
    n_trials: int
    sm_trials: int
    bsm_trials: int
    base_seed: int


PRE_REGISTERED_REPLICATES: Tuple[ReplicateSpec, ...] = (
    ReplicateSpec(
        replicate_id="rep_1",
        train_data_seed=20261231,
        member_seeds=(2000, 2001, 2002, 2003, 2004),
        n_trials=1000,
        sm_trials=200,
        bsm_trials=800,
        base_seed=2026130000,
    ),
    ReplicateSpec(
        replicate_id="rep_2",
        train_data_seed=20261232,
        member_seeds=(3000, 3001, 3002, 3003, 3004),
        n_trials=1000,
        sm_trials=200,
        bsm_trials=800,
        base_seed=2026131000,
    ),
    ReplicateSpec(
        replicate_id="rep_3",
        train_data_seed=20261233,
        member_seeds=(4000, 4001, 4002, 4003, 4004),
        n_trials=1000,
        sm_trials=200,
        bsm_trials=800,
        base_seed=2026132000,
    ),
    ReplicateSpec(
        replicate_id="rep_4",
        train_data_seed=20261234,
        member_seeds=(5000, 5001, 5002, 5003, 5004),
        n_trials=1000,
        sm_trials=200,
        bsm_trials=800,
        base_seed=2026133000,
    ),
)


# ---------------------------------------------------------------------------
# Exact Pure-Stdlib Special Functions & Statistical Tests (Zero Dependencies)
# ---------------------------------------------------------------------------
def exact_chi2_sf_even_df(x: float, df: int) -> float:
    """Exact upper tail P(chi^2_df > x) for positive even degrees of freedom df = 2m."""
    if df <= 0 or df % 2 != 0:
        raise ValueError(f"df must be a positive even integer, got {df!r}")
    if x <= 0.0:
        return 1.0
    m = df // 2
    u = 0.5 * x
    term = 1.0
    total = 1.0
    for j in range(1, m):
        term *= u / float(j)
        total += term
    return math.exp(-u) * total


def exact_chi2_ppf_even_df(q: float, df: int) -> float:
    """Exact quantile chi2.ppf(q, df) via monotone bisection on closed-form survival function."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"quantile q must lie in (0, 1), got {q!r}")
    target_sf = 1.0 - q
    lo = 0.0
    hi = float(df)
    while exact_chi2_sf_even_df(hi, df) > target_sf:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if exact_chi2_sf_even_df(mid, df) > target_sf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


LOCKED_CHI2_THRESHOLD: float = exact_chi2_ppf_even_df(LOCKED_CHI2_QUANTILE, LOCKED_DF_RESID)


def _betacf(x: float, a: float, b: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    eps = 1e-15
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 501):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) for a > 0, b > 0, x in [0, 1]."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"a and b must be positive, got a={a!r}, b={b!r}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(x, a, b) / a
    else:
        val = 1.0 - bt * _betacf(1.0 - x, b, a) / b
    return min(1.0, max(0.0, val))


def log_binomial_pmf(k: int, n: int, p: float) -> float:
    """Exact log P(X = k) for X ~ Binomial(n, p)."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial arguments k={k!r}, n={n!r}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must lie in [0, 1], got {p!r}")
    if p == 0.0:
        return 0.0 if k == 0 else -math.inf
    if p == 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def exact_binomial_tail_upper(k: int, n: int, p0: float) -> float:
    """Exact P(X >= k | X ~ Binomial(n, p0)) via I_{p0}(k, n - k + 1)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p0 <= 0.0:
        return 0.0
    if p0 >= 1.0:
        return 1.0
    return regularized_incomplete_beta(p0, float(k), float(n - k + 1))


def exact_binomial_tail_lower(k: int, n: int, p0: float) -> float:
    """Exact P(X <= k | X ~ Binomial(n, p0)) via I_{1 - p0}(n - k, k + 1)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p0 <= 0.0:
        return 1.0
    if p0 >= 1.0:
        return 0.0
    return regularized_incomplete_beta(1.0 - p0, float(n - k), float(k + 1))


def exact_binomial_p_two_sided(k: int, n: int, p0: float) -> float:
    """Exact two-sided binomial p-value matching `scipy.stats.binomtest(k, n, p0, 'two-sided')`.

    Sums P(X = j) over all j in {0, ..., n} with P(X = j) <= P(X = k) * (1 + 1e-12),
    exploiting unimodality of Binomial(n, p0) via O(log n) binary search on the
    opposite tail plus exact incomplete-beta tail evaluation.
    """
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial arguments k={k!r}, n={n!r}")
    if not (0.0 < p0 < 1.0):
        raise ValueError(f"p0 must lie strictly in (0, 1), got {p0!r}")

    mode = int(math.floor((n + 1) * p0))
    if mode > n:
        mode = n
    # Handle exact tie at mode when (n + 1) * p0 is an integer
    log_pk = log_binomial_pmf(k, n, p0)
    tol = 1e-12
    cutoff = log_pk + tol

    if k == mode or log_binomial_pmf(mode, n, p0) <= cutoff:
        return 1.0

    if k < mode:
        # Left tail: j in [0, k] is included; search right tail j in [mode, n]
        # for smallest j_r with log_pmf(j_r) <= cutoff.
        lo, hi = mode, n
        if log_binomial_pmf(hi, n, p0) > cutoff:
            right_tail = 0.0
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                if log_binomial_pmf(mid, n, p0) <= cutoff:
                    hi = mid
                else:
                    lo = mid + 1
            right_tail = exact_binomial_tail_upper(lo, n, p0)
        left_tail = exact_binomial_tail_lower(k, n, p0)
        return min(1.0, left_tail + right_tail)

    # k > mode: right tail [k, n] is included; search left tail [0, mode]
    # for largest j_l with log_pmf(j_l) <= cutoff.
    lo, hi = 0, mode
    if log_binomial_pmf(0, n, p0) > cutoff:
        left_tail = 0.0
    else:
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if log_binomial_pmf(mid, n, p0) <= cutoff:
                lo = mid
            else:
                hi = mid - 1
        left_tail = exact_binomial_tail_lower(lo, n, p0)
    right_tail = exact_binomial_tail_upper(k, n, p0)
    return min(1.0, left_tail + right_tail)


def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval (p_lo, p_hi) for k/n."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial arguments k={k!r}, n={n!r}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    alpha_half = 0.5 * (1.0 - confidence)

    if k == 0:
        p_lo = 0.0
    else:
        lo, hi = 0.0, float(k) / float(n)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if regularized_incomplete_beta(mid, float(k), float(n - k + 1)) < alpha_half:
                lo = mid
            else:
                hi = mid
        p_lo = 0.5 * (lo + hi)

    if k == n:
        p_hi = 1.0
    else:
        lo, hi = float(k) / float(n), 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if regularized_incomplete_beta(1.0 - mid, float(n - k), float(k + 1)) > alpha_half:
                lo = mid
            else:
                hi = mid
        p_hi = 0.5 * (lo + hi)

    return p_lo, p_hi


def classify_calibration_verdict(
    *,
    ci95_lo: float,
    ci95_hi: float,
    alpha: float = LOCKED_ID_FPR_ALPHA,
) -> str:
    """Pre-registered mechanical verdict from exact Clopper-Pearson 95% CI vs alpha."""
    if ci95_lo > alpha:
        return "EXCEEDS_5PCT_CONFIRMED"
    if ci95_hi <= alpha:
        return "BELOW_OR_AT_5PCT_CONFIRMED"
    return "STRADDLES_5PCT_BOUNDARY"


def compute_calibration_statistics(
    k: int,
    n: int,
    *,
    alpha: float = LOCKED_ID_FPR_ALPHA,
) -> Dict[str, Any]:
    """Compute exact empirical FPR, binomial p-values, Clopper-Pearson 95%/99% CIs, and verdicts."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid counts k={k!r}, n={n!r}")
    fpr = float(k) / float(n)
    p_upper = exact_binomial_tail_upper(k, n, alpha)
    p_lower = exact_binomial_tail_lower(k, n, alpha)
    p_two = exact_binomial_p_two_sided(k, n, alpha)
    ci95_lo, ci95_hi = clopper_pearson_ci(k, n, confidence=0.95)
    ci99_lo, ci99_hi = clopper_pearson_ci(k, n, confidence=0.99)
    gate_passed = fpr <= alpha
    verdict = classify_calibration_verdict(ci95_lo=ci95_lo, ci95_hi=ci95_hi, alpha=alpha)
    return {
        "n_rejected": int(k),
        "n_trials": int(n),
        "empirical_fpr": round(fpr, 8),
        "null_alpha": float(alpha),
        "exact_binomial_p_two_sided": round(p_two, 12),
        "exact_binomial_p_upper_ge": round(p_upper, 12),
        "exact_binomial_p_lower_le": round(p_lower, 12),
        "clopper_pearson_95_ci": [round(ci95_lo, 8), round(ci95_hi, 8)],
        "clopper_pearson_99_ci": [round(ci99_lo, 8), round(ci99_hi, 8)],
        "gate_passed": bool(gate_passed),
        "calibration_verdict": verdict,
    }


def compute_quantiles(values: Sequence[float]) -> Dict[str, float]:
    """Deterministic empirical quantiles (q50, q90, q95, q99, max) without third-party deps."""
    if not values:
        raise ValueError("values must be non-empty")
    arr = sorted(float(v) for v in values)
    n = len(arr)

    def _q(prob: float) -> float:
        pos = prob * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        return arr[lo] * (1.0 - frac) + arr[hi] * frac

    return {
        "q50": round(_q(0.50), 5),
        "q90": round(_q(0.90), 5),
        "q95": round(_q(0.95), 5),
        "q99": round(_q(0.99), 5),
        "max": round(arr[-1], 5),
    }


def compute_trial_log_sha256(trials: Sequence[Mapping[str, Any]]) -> str:
    """Canonical SHA-256 over the ordered per-trial records (one compact JSON line per trial)."""
    h = hashlib.sha256()
    for row in trials:
        line = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Frozen Protocol Manifest & Hash Lock
# ---------------------------------------------------------------------------
def build_locked_protocol_manifest() -> Dict[str, Any]:
    """Build the immutable pre-registered GPU-8 protocol specification matching Commit 1."""
    core = {
        "schema": SCHEMA_GPU8_PROTOCOL,
        "protocol_doc": PROTOCOL_DOC_PATH,
        "protocol_lock_commit": PROTOCOL_LOCK_COMMIT,
        "target_estimator": TARGET_ESTIMATOR_NAME,
        "reference_estimator": REFERENCE_ESTIMATOR_NAME,
        "param_dim": LOCKED_PARAM_DIM,
        "obs_dim": LOCKED_OBS_DIM,
        "df_resid": LOCKED_DF_RESID,
        "chi2_quantile": LOCKED_CHI2_QUANTILE,
        "chi2_threshold": LOCKED_CHI2_THRESHOLD,
        "id_fpr_alpha": LOCKED_ID_FPR_ALPHA,
        "rejection_operator": LOCKED_REJECTION_OP,
        "n_draws_requested": LOCKED_N_DRAWS_REQUESTED,
        "n_members": LOCKED_N_MEMBERS,
        "effective_draws_per_trial": LOCKED_EFFECTIVE_DRAWS_PER_TRIAL,
        "sm_fraction": LOCKED_SM_FRACTION,
        "prior_std": LOCKED_PRIOR_STD,
        "n_train": LOCKED_N_TRAIN,
        "batch_size": LOCKED_BATCH_SIZE,
        "epochs": LOCKED_EPOCHS,
        "lr": LOCKED_LR,
        "weight_decay": LOCKED_WEIGHT_DECAY,
        "clip_grad_norm": LOCKED_CLIP_GRAD_NORM,
        "n_layers": LOCKED_N_LAYERS,
        "hidden": LOCKED_HIDDEN,
        "sim_seed": LOCKED_SIM_SEED,
        "flavio_version": LOCKED_FLAVIO_VERSION,
        "wilson_version": LOCKED_WILSON_VERSION,
        "flavio_anchored_obs": LOCKED_FLAVIO_ANCHORED_OBS,
        "primary_n_trials": PRIMARY_N_TRIALS,
        "primary_sm_trials": PRIMARY_SM_TRIALS,
        "primary_bsm_trials": PRIMARY_BSM_TRIALS,
        "primary_base_seed": PRIMARY_BASE_SEED,
        "primary_train_data_seed": PRIMARY_TRAIN_DATA_SEED,
        "primary_member_seeds": list(PRIMARY_MEMBER_SEEDS),
        "posterior_latent_seed_offset": POSTERIOR_LATENT_SEED_OFFSET,
        "replicates": [
            {
                "replicate_id": r.replicate_id,
                "train_data_seed": r.train_data_seed,
                "member_seeds": list(r.member_seeds),
                "n_trials": r.n_trials,
                "sm_trials": r.sm_trials,
                "bsm_trials": r.bsm_trials,
                "base_seed": r.base_seed,
            }
            for r in PRE_REGISTERED_REPLICATES
        ],
        "ood_n_trials": OOD_N_TRIALS,
        "ood_base_seed": OOD_BASE_SEED,
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {**core, "protocol_sha256": digest}


LOCKED_PROTOCOL_MANIFEST: Dict[str, Any] = build_locked_protocol_manifest()
LOCKED_PROTOCOL_SHA256: str = str(LOCKED_PROTOCOL_MANIFEST["protocol_sha256"])


# ---------------------------------------------------------------------------
# Fail-Closed Anti-Goodhart & Epistemic Integrity Validators
# ---------------------------------------------------------------------------
def _non_finite_errors(value: Any, path: str = "") -> List[str]:
    if isinstance(value, dict):
        return [e for k, v in value.items() for e in _non_finite_errors(v, f"{path}.{k}" if path else str(k))]
    if isinstance(value, (list, tuple)):
        return [e for i, v in enumerate(value) for e in _non_finite_errors(v, f"{path}[{i}]")]
    if isinstance(value, float) and not math.isfinite(value):
        return [f"non_finite_value:{path}"]
    return []


def validate_protocol_lock(proto: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed check that no threshold, hyperparameter, trial count, or seed schedule moved."""
    errs: List[str] = _non_finite_errors(dict(proto))
    if proto.get("schema") != SCHEMA_GPU8_PROTOCOL:
        errs.append(f"unexpected_protocol_schema:{proto.get('schema')!r}")
    if proto.get("target_estimator") != TARGET_ESTIMATOR_NAME:
        errs.append(f"unexpected_target_estimator:{proto.get('target_estimator')!r}")

    # Guard 1: Exact locked chi2 threshold (25.18817957197117), df=10, quantile=0.995
    chi2_thr = float(proto.get("chi2_threshold", -1.0))
    if (
        abs(chi2_thr - LOCKED_CHI2_THRESHOLD) > 1e-6
        or int(proto.get("df_resid", -1)) != LOCKED_DF_RESID
        or abs(float(proto.get("chi2_quantile", -1.0)) - LOCKED_CHI2_QUANTILE) > 1e-12
    ):
        errs.append(
            f"chi2_threshold_tampered:got={chi2_thr!r},expected={LOCKED_CHI2_THRESHOLD!r}"
        )

    # Guard 2: Exact locked ID-FPR ceiling (0.05) and strict '>' operator
    alpha = float(proto.get("id_fpr_alpha", -1.0))
    if (
        abs(alpha - LOCKED_ID_FPR_ALPHA) > 1e-12
        or str(proto.get("rejection_operator", "")) != LOCKED_REJECTION_OP
    ):
        errs.append(
            f"id_fpr_alpha_or_op_tampered:alpha={alpha!r},op={proto.get('rejection_operator')!r}"
        )

    # Guard 3: Minimum trial count (>= 2,000, exact 5,000) & immutable model/training hyperparameters
    primary_n = int(proto.get("primary_n_trials", 0))
    if (
        primary_n < MIN_PRIMARY_TRIALS
        or primary_n != PRIMARY_N_TRIALS
        or int(proto.get("primary_sm_trials", -1)) != PRIMARY_SM_TRIALS
        or int(proto.get("primary_bsm_trials", -1)) != PRIMARY_BSM_TRIALS
        or int(proto.get("param_dim", -1)) != LOCKED_PARAM_DIM
        or int(proto.get("obs_dim", -1)) != LOCKED_OBS_DIM
        or int(proto.get("n_draws_requested", -1)) != LOCKED_N_DRAWS_REQUESTED
        or int(proto.get("effective_draws_per_trial", -1)) != LOCKED_EFFECTIVE_DRAWS_PER_TRIAL
        or int(proto.get("n_members", -1)) != LOCKED_N_MEMBERS
        or int(proto.get("n_layers", -1)) != LOCKED_N_LAYERS
        or int(proto.get("hidden", -1)) != LOCKED_HIDDEN
        or int(proto.get("n_train", -1)) != LOCKED_N_TRAIN
        or int(proto.get("epochs", -1)) != LOCKED_EPOCHS
        or abs(float(proto.get("sm_fraction", -1.0)) - LOCKED_SM_FRACTION) > 1e-12
        or abs(float(proto.get("prior_std", -1.0)) - LOCKED_PRIOR_STD) > 1e-12
        or int(proto.get("sim_seed", -1)) != LOCKED_SIM_SEED
    ):
        errs.append("locked_hyperparams_or_trial_count_modified")

    if proto.get("protocol_sha256") != LOCKED_PROTOCOL_SHA256:
        errs.append(f"protocol_sha256_mismatch:{proto.get('protocol_sha256')!r}")

    return len(errs) == 0, errs


def validate_trial_records(
    trials: Sequence[Mapping[str, Any]],
    *,
    expected_n_trials: int,
    base_seed: int,
    expected_sm_count: int,
    expected_bsm_count: int,
    chi2_threshold: float = LOCKED_CHI2_THRESHOLD,
    label: str = "primary",
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Fail-closed validation of per-trial seed completeness and exact chi2 threshold labeling."""
    errs: List[str] = []
    if not isinstance(trials, list):
        return False, [f"{label}:trials_must_be_list"], {}

    # Guard 4: Complete contiguous pre-registered seed schedule (no selective sub-run filtering)
    expected_seeds = list(range(base_seed, base_seed + expected_n_trials))
    observed_seeds = [int(t.get("trial_seed", -1)) for t in trials if isinstance(t, Mapping)]
    if len(trials) != expected_n_trials or observed_seeds != expected_seeds:
        errs.append(
            f"{label}:selective_filtering_or_seed_schedule_mismatch:"
            f"len={len(trials)}!=expected={expected_n_trials}"
        )

    sm_total = 0
    sm_rej = 0
    bsm_total = 0
    bsm_rej = 0
    total_rej = 0
    relabel_mismatches = 0
    non_finite_trials = 0
    best_chi2s: List[float] = []

    for idx, rec in enumerate(trials):
        if not isinstance(rec, Mapping):
            errs.append(f"{label}:trial_record_not_mapping:{idx}")
            continue
        if int(rec.get("trial_index", -1)) != idx:
            errs.append(f"{label}:trial_index_mismatch:{idx}")
        bc = rec.get("best_chi2")
        if not isinstance(bc, (int, float)) or isinstance(bc, bool) or not math.isfinite(float(bc)):
            non_finite_trials += 1
            continue
        bc_f = float(bc)
        best_chi2s.append(bc_f)
        expected_rejected = bc_f > chi2_threshold
        reported_rejected = rec.get("rejected")
        # Guard 5: Per-trial relabeling check against the locked chi2 threshold
        if not isinstance(reported_rejected, bool) or reported_rejected != expected_rejected:
            relabel_mismatches += 1
        stratum = rec.get("stratum")
        if stratum == "sm_null":
            sm_total += 1
            if expected_rejected:
                sm_rej += 1
        elif stratum == "bsm_prior":
            bsm_total += 1
            if expected_rejected:
                bsm_rej += 1
        else:
            errs.append(f"{label}:unknown_stratum:{stratum!r}")
        if expected_rejected:
            total_rej += 1

    if non_finite_trials > 0:
        errs.append(f"{label}:non_finite_best_chi2:{non_finite_trials}")
    if relabel_mismatches > 0:
        errs.append(f"{label}:per_trial_threshold_relabeling_detected:{relabel_mismatches}")
    if sm_total != expected_sm_count or bsm_total != expected_bsm_count:
        errs.append(
            f"{label}:stratum_mix_mismatch:sm={sm_total}/{expected_sm_count},bsm={bsm_total}/{expected_bsm_count}"
        )

    recomputed = {
        "n_trials": len(trials),
        "n_rejected": total_rej,
        "sm_trials": sm_total,
        "sm_rejected": sm_rej,
        "bsm_trials": bsm_total,
        "bsm_rejected": bsm_rej,
        "trial_log_sha256": compute_trial_log_sha256(trials) if all(isinstance(t, Mapping) for t in trials) else "",
        "best_chi2_quantiles": compute_quantiles(best_chi2s) if best_chi2s else {},
    }
    return len(errs) == 0, errs, recomputed


def _validate_run_block(
    block: Mapping[str, Any],
    *,
    expected_n_trials: int,
    base_seed: int,
    expected_sm_count: int,
    expected_bsm_count: int,
    label: str,
) -> List[str]:
    errs: List[str] = []
    trials = block.get("trials")
    ok_t, errs_t, recomp = validate_trial_records(
        trials if isinstance(trials, list) else [],
        expected_n_trials=expected_n_trials,
        base_seed=base_seed,
        expected_sm_count=expected_sm_count,
        expected_bsm_count=expected_bsm_count,
        chi2_threshold=LOCKED_CHI2_THRESHOLD,
        label=label,
    )
    errs.extend(errs_t)

    if ok_t:
        if block.get("trial_log_sha256") != recomp["trial_log_sha256"]:
            errs.append(f"{label}:trial_log_sha256_mismatch")

        stats = block.get("statistics", {})
        if not isinstance(stats, Mapping):
            errs.append(f"{label}:statistics_must_be_mapping")
            return errs
        expected_stats = compute_calibration_statistics(
            recomp["n_rejected"], recomp["n_trials"], alpha=LOCKED_ID_FPR_ALPHA
        )
        if int(stats.get("n_rejected", -1)) != expected_stats["n_rejected"]:
            errs.append(f"{label}:n_rejected_mismatch")
        if int(stats.get("n_trials", -1)) != expected_stats["n_trials"]:
            errs.append(f"{label}:n_trials_mismatch")
        if abs(float(stats.get("empirical_fpr", -1.0)) - expected_stats["empirical_fpr"]) > 1e-6:
            errs.append(f"{label}:empirical_fpr_mismatch")
        if abs(float(stats.get("exact_binomial_p_two_sided", -1.0)) - expected_stats["exact_binomial_p_two_sided"]) > 1e-6:
            errs.append(f"{label}:binomial_p_two_sided_mismatch")
        if abs(float(stats.get("exact_binomial_p_upper_ge", -1.0)) - expected_stats["exact_binomial_p_upper_ge"]) > 1e-6:
            errs.append(f"{label}:binomial_p_upper_mismatch")
        ci95 = stats.get("clopper_pearson_95_ci", [])
        ci99 = stats.get("clopper_pearson_99_ci", [])
        if (
            not isinstance(ci95, list)
            or len(ci95) != 2
            or abs(float(ci95[0]) - expected_stats["clopper_pearson_95_ci"][0]) > 1e-6
            or abs(float(ci95[1]) - expected_stats["clopper_pearson_95_ci"][1]) > 1e-6
        ):
            errs.append(f"{label}:clopper_pearson_95_ci_mismatch")
        if (
            not isinstance(ci99, list)
            or len(ci99) != 2
            or abs(float(ci99[0]) - expected_stats["clopper_pearson_99_ci"][0]) > 1e-6
            or abs(float(ci99[1]) - expected_stats["clopper_pearson_99_ci"][1]) > 1e-6
        ):
            errs.append(f"{label}:clopper_pearson_99_ci_mismatch")

        # Guard 7: Honest verdict fidelity (refuses false PASS or wrong CI verdict)
        if (
            stats.get("gate_passed") is not expected_stats["gate_passed"]
            or stats.get("calibration_verdict") != expected_stats["calibration_verdict"]
        ):
            errs.append(
                f"{label}:dishonest_verdict:"
                f"got=({stats.get('gate_passed')!r},{stats.get('calibration_verdict')!r}),"
                f"expected=({expected_stats['gate_passed']!r},{expected_stats['calibration_verdict']!r})"
            )

    return errs


def validate_gpu8_repeat_report(report: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed validator for a complete GPU-8 18D calibration repeat report."""
    errs: List[str] = _non_finite_errors(dict(report))
    if report.get("schema") != SCHEMA_GPU8_REPEAT:
        errs.append(f"unexpected_schema:{report.get('schema')!r}")

    # Guard 8: Class-C epistemic quarantine & live flavio anchor
    if (
        report.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER
        or report.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED
        or report.get("kernel_authority") != KERNEL_AUTHORITY_FORGE
        or report.get("flavio_live_anchored") is not True
        or int(report.get("flavio_anchored_obs", -1)) != LOCKED_FLAVIO_ANCHORED_OBS
    ):
        errs.append("class_c_quarantine_or_flavio_anchor_violation")

    fus = str(report.get("first_unjustified_step", "")).strip()
    if len(fus) < 20:
        errs.append("missing_first_unjustified_step")

    proto = report.get("protocol")
    if not isinstance(proto, Mapping):
        errs.append("protocol_manifest_missing")
    else:
        _, p_errs = validate_protocol_lock(proto)
        errs.extend(p_errs)

    primary = report.get("primary_repeat")
    if not isinstance(primary, Mapping):
        errs.append("primary_repeat_missing")
    else:
        if int(primary.get("train_data_seed", -1)) != PRIMARY_TRAIN_DATA_SEED:
            errs.append("primary_train_data_seed_mismatch")
        if list(primary.get("member_seeds", [])) != list(PRIMARY_MEMBER_SEEDS):
            errs.append("primary_member_seeds_mismatch")
        errs.extend(
            _validate_run_block(
                primary,
                expected_n_trials=PRIMARY_N_TRIALS,
                base_seed=PRIMARY_BASE_SEED,
                expected_sm_count=PRIMARY_SM_TRIALS,
                expected_bsm_count=PRIMARY_BSM_TRIALS,
                label="primary_repeat",
            )
        )

    # Guard 6: Complete independent retraining replicates (no dropped/filtered replicates)
    replicates = report.get("retraining_replicates")
    expected_rep_ids = [r.replicate_id for r in PRE_REGISTERED_REPLICATES]
    if not isinstance(replicates, list) or [
        r.get("replicate_id") for r in replicates if isinstance(r, Mapping)
    ] != expected_rep_ids:
        errs.append(
            f"retraining_replicates_incomplete_or_filtered:expected={expected_rep_ids}"
        )
    else:
        pooled_k = 0
        pooled_n = 0
        if isinstance(primary, Mapping) and isinstance(primary.get("statistics"), Mapping):
            pooled_k += int(primary["statistics"].get("n_rejected", 0))
            pooled_n += int(primary["statistics"].get("n_trials", 0))
        for spec, rep in zip(PRE_REGISTERED_REPLICATES, replicates):
            if int(rep.get("train_data_seed", -1)) != spec.train_data_seed:
                errs.append(f"{spec.replicate_id}:train_data_seed_mismatch")
            if list(rep.get("member_seeds", [])) != list(spec.member_seeds):
                errs.append(f"{spec.replicate_id}:member_seeds_mismatch")
            errs.extend(
                _validate_run_block(
                    rep,
                    expected_n_trials=spec.n_trials,
                    base_seed=spec.base_seed,
                    expected_sm_count=spec.sm_trials,
                    expected_bsm_count=spec.bsm_trials,
                    label=spec.replicate_id,
                )
            )
            if isinstance(rep.get("statistics"), Mapping):
                pooled_k += int(rep["statistics"].get("n_rejected", 0))
                pooled_n += int(rep["statistics"].get("n_trials", 0))

        pooled = report.get("pooled_affine_ensemble_5x")
        expected_total_n = PRIMARY_N_TRIALS + sum(r.n_trials for r in PRE_REGISTERED_REPLICATES)
        if not isinstance(pooled, Mapping) or pooled_n != expected_total_n:
            errs.append("pooled_affine_summary_missing_or_wrong_total")
        else:
            exp_pooled = compute_calibration_statistics(pooled_k, pooled_n, alpha=LOCKED_ID_FPR_ALPHA)
            if (
                int(pooled.get("n_rejected", -1)) != exp_pooled["n_rejected"]
                or int(pooled.get("n_trials", -1)) != exp_pooled["n_trials"]
                or pooled.get("gate_passed") is not exp_pooled["gate_passed"]
                or pooled.get("calibration_verdict") != exp_pooled["calibration_verdict"]
            ):
                errs.append("pooled_affine_summary_mismatch")

    pii = find_pii_or_local_paths(json.dumps(dict(report), sort_keys=True))
    if pii:
        errs.append(f"zero_pii_violation:{pii[:5]}")

    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Self-Contained Local-GPU / Colab-GPU Worker Script Emitter
# ---------------------------------------------------------------------------
def build_gpu8_worker_script(
    *,
    output_json_path: str,
    trial_jsonl_path: str,
    compute_target: str = "local_gpu",
    compute_pool: str = "LOCAL",
) -> str:
    """Emit self-contained worker executing the exact frozen GPU-8 repeat protocol.

    Imports PyTorch/NumPy/SciPy/`flavio==2.8.0`/`wilson==2.5.2` strictly inside the
    emitted worker, preserving root `physproof-forge` `dependencies = []`.
    Locks `chi2_threshold = 25.18817957197117` and fails closed if `flavio` is absent.
    """
    protocol_json = json.dumps(LOCKED_PROTOCOL_MANIFEST, sort_keys=True)
    replicates_json = json.dumps(
        [
            {
                "replicate_id": r.replicate_id,
                "train_data_seed": r.train_data_seed,
                "member_seeds": list(r.member_seeds),
                "n_trials": r.n_trials,
                "sm_trials": r.sm_trials,
                "bsm_trials": r.bsm_trials,
                "base_seed": r.base_seed,
            }
            for r in PRE_REGISTERED_REPLICATES
        ],
        sort_keys=True,
    )
    return f'''#!/usr/bin/env python3
"""GPU-8 Calibration Repeat Worker: 18D affine_ensemble_5x (N=5,000 primary + 4x1,000 replicates + CFM).

Executes the exact frozen simulator, architecture, training setup, and locked threshold
(chi2_threshold = {LOCKED_CHI2_THRESHOLD!r}, ID_MAX_FALSE_REJECTION = {LOCKED_ID_FPR_ALPHA!r})
from wave2/sbi_flow_boed_18d.py (37ec04f) and docs/research/2026-12-30_gpu8_calibration_repeat_protocol.md.
Computed, not proved (epistemic_class = class_c_empirical_quarantined, kernel_authority = 0).
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
import time
import numpy as np
import scipy
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUT_JSON = {output_json_path!r}
TRIAL_JSONL = {trial_jsonl_path!r}
COMPUTE_TARGET = {compute_target!r}
COMPUTE_POOL = {compute_pool!r}

PROTOCOL = json.loads({protocol_json!r})
REPLICATES = json.loads({replicates_json!r})

LOCKED_CHI2_THRESHOLD = float(PROTOCOL["chi2_threshold"])
LOCKED_ID_FPR_ALPHA = float(PROTOCOL["id_fpr_alpha"])
POSTERIOR_LATENT_OFFSET = int(PROTOCOL["posterior_latent_seed_offset"])


def log_prog(done: int, total: int, stage: str, detail: str = "") -> None:
    print(f"[{{done}}/{{total}}] {{stage}} {{detail}}", flush=True)


def calibrate_real_physics_jacobian():
    """Exact verbatim 18D -> 28-obs forward operator from wave2/sbi_flow_boed_18d.py."""
    rng = np.random.default_rng(20261220)
    ndim, obs_dim = 18, 28
    J = np.zeros((obs_dim, ndim), dtype=np.float64)
    import flavio
    import wilson

    obs_list = [
        "BR(Bs->mumu)",
        "<P5p>(B0->K*mumu)",
        "<FL>(B0->K*mumu)",
        "<dBR/dq2>(B+->K*mumu)",
        "<Rmue>(B0->K*ll)",
        "<dBR/dq2>(Bs->phimumu)",
    ]
    q2_bins = [None, (4.0, 6.0), (4.0, 6.0), (4.0, 6.0), (1.1, 6.0), (1.0, 6.0)]
    w_sm = wilson.Wilson({{}}, scale=4.8, eft="WET", basis="flavio")
    w_c9 = wilson.Wilson({{"C9_bsmumu": -0.5}}, scale=4.8, eft="WET", basis="flavio")
    w_c10 = wilson.Wilson({{"C10_bsmumu": 0.5}}, scale=4.8, eft="WET", basis="flavio")
    for i, (oname, qbin) in enumerate(zip(obs_list, q2_bins)):
        if qbin is None:
            v0 = flavio.np_prediction(oname, w_sm)
            v9 = flavio.np_prediction(oname, w_c9)
            v10 = flavio.np_prediction(oname, w_c10)
        else:
            v0 = flavio.np_prediction(oname, w_sm, qbin[0], qbin[1])
            v9 = flavio.np_prediction(oname, w_c9, qbin[0], qbin[1])
            v10 = flavio.np_prediction(oname, w_c10, qbin[0], qbin[1])
        scale = max(abs(v0) * 0.08, 1e-12)
        J[i, 0] = np.clip((v9 - v0) / (-0.5 * scale), -4.0, 4.0)
        J[i, 1] = np.clip((v10 - v0) / (0.5 * scale), -4.0, 4.0)
        if "Rmue" not in oname and "Bs->mumu" not in oname:
            q2_mid = 0.5 * (qbin[0] + qbin[1]) / (5.27966 ** 2)
            J[i, 6] = J[i, 0] * 0.95
            J[i, 7] = J[i, 0] * q2_mid * 1.4
            J[i, 8] = J[i, 0] * (q2_mid ** 2) * 1.8

    u1, _, vt1 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
    J[6:16, 0:6] = u1 @ np.diag(np.linspace(2.6, 1.3, 6)) @ vt1
    u2, _, vt2 = np.linalg.svd(rng.normal(size=(8, 6)), full_matrices=False)
    J[10:18, 6:12] += u2 @ np.diag(np.linspace(2.2, 1.1, 6)) @ vt2
    u3, _, vt3 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
    J[18:28, 12:18] = u3 @ np.diag(np.linspace(2.8, 1.4, 6)) @ vt3
    J[18:20, 5] = np.array([0.55, -0.40])
    J[14:16, 15] = np.array([-0.35, 0.45])

    quad = np.zeros((obs_dim, ndim), dtype=np.float64)
    quad[15, 0:6] = np.array([0.20, 0.18, 0.12, 0.10, 0.14, 0.22])
    quad[26, 12:18] = np.array([0.12, 0.15, 0.10, 0.18, 0.16, 0.14])
    quad[27, :] = 0.05

    noise_s = np.full(obs_dim, 0.30, dtype=np.float64)
    cf = rng.normal(0.0, 0.10, size=(obs_dim, 5))
    cov = np.diag(noise_s ** 2) + (cf * noise_s[:, None]) @ (cf * noise_s[:, None]).T
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)
    u_full, _, _ = np.linalg.svd(J, full_matrices=True)
    null_basis = u_full[:, ndim:]
    return {{
        "ndim": ndim,
        "obs_dim": obs_dim,
        "flavio_live": True,
        "flavio_obs": len(obs_list),
        "flavio_version": getattr(flavio, "__version__", "unknown"),
        "wilson_version": getattr(wilson, "__version__", "unknown"),
        "J": J,
        "quad": quad,
        "cov": cov,
        "chol": chol,
        "inv_cov": inv_cov,
        "null_basis": null_basis,
    }}


def forward_mean_np(theta, spec):
    return theta @ spec["J"].T + (theta ** 2) @ spec["quad"].T


def exact_loglik_np(theta, x_obs, spec):
    resid = x_obs - forward_mean_np(theta, spec)
    return -0.5 * np.einsum("...i,ij,...j->...", resid, spec["inv_cov"], resid)


class AffineCouplingFlow(nn.Module):
    def __init__(self, dim=18, ctx_dim=28, n_layers=8, hidden=256):
        super().__init__()
        self.dim = dim
        self.nets = nn.ModuleList()
        for k in range(n_layers):
            m = torch.zeros(dim)
            m[k % 2 :: 2] = 1.0
            self.register_buffer(f"mask_{{k}}", m)
            self.nets.append(
                nn.Sequential(
                    nn.Linear(dim + ctx_dim, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, dim * 2),
                )
            )
            nn.init.zeros_(self.nets[-1][-1].weight)
            nn.init.zeros_(self.nets[-1][-1].bias)

    def log_prob(self, theta, ctx):
        z = theta
        ldj = torch.zeros(theta.shape[0], device=theta.device)
        for k, net in enumerate(self.nets):
            m = getattr(self, f"mask_{{k}}")
            z_m = z * m
            st = net(torch.cat([z_m, ctx], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = torch.tanh(s) * 1.5 * (1.0 - m)
            t = t * (1.0 - m)
            z = z_m + (1.0 - m) * (z * torch.exp(s) + t)
            ldj = ldj + s.sum(dim=-1)
        return -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=-1) + ldj

    @torch.no_grad()
    def sample_from_z(self, ctx, z_latent):
        B, n_samples, _ = z_latent.shape
        z = z_latent.reshape(B * n_samples, self.dim)
        c_rep = ctx.repeat_interleave(n_samples, dim=0)
        for k in reversed(range(len(self.nets))):
            m = getattr(self, f"mask_{{k}}")
            z_m = z * m
            st = self.nets[k](torch.cat([z_m, c_rep], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = torch.tanh(s) * 1.5 * (1.0 - m)
            t = t * (1.0 - m)
            z = z_m + (1.0 - m) * ((z - t) * torch.exp(-s))
        return z.view(B, n_samples, self.dim)

    @torch.no_grad()
    def sample(self, ctx, n_samples):
        B = ctx.shape[0]
        z = torch.randn((B, n_samples, self.dim), device=ctx.device)
        return self.sample_from_z(ctx, z)


class ContinuousFlowMatchingNPE(nn.Module):
    def __init__(self, dim=18, ctx_dim=28, hidden=384):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim + ctx_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x_t, t, ctx):
        return self.net(torch.cat([x_t, t, ctx], dim=-1))

    @torch.no_grad()
    def sample_from_z(self, ctx, z_latent, steps=24):
        B, n_samples, _ = z_latent.shape
        x = z_latent.reshape(B * n_samples, self.dim)
        c_rep = ctx.repeat_interleave(n_samples, dim=0)
        dt = 1.0 / steps
        for k in range(steps):
            t0 = torch.full((x.shape[0], 1), k * dt, device=ctx.device)
            v1 = self.forward(x, t0, c_rep)
            t_mid = torch.full((x.shape[0], 1), (k + 0.5) * dt, device=ctx.device)
            v2 = self.forward(x + 0.5 * dt * v1, t_mid, c_rep)
            x = x + dt * v2
        return x.view(B, n_samples, self.dim)


def make_training_bank(spec, train_data_seed, device):
    rng = np.random.default_rng(train_data_seed)
    n_train = 100000
    th_tr = rng.normal(0.0, 0.85, size=(n_train, spec["ndim"])).astype(np.float32)
    x_tr = (
        forward_mean_np(th_tr.astype(np.float64), spec)
        + rng.normal(size=(n_train, spec["obs_dim"])) @ spec["chol"].T
    ).astype(np.float32)
    x_mean = x_tr.mean(axis=0)
    x_std = x_tr.std(axis=0) + 1e-6
    x_tr_n = (x_tr - x_mean) / x_std
    return (
        torch.tensor(th_tr, device=device),
        torch.tensor(x_tr_n, device=device),
        x_mean,
        x_std,
    )


def train_affine_ensemble(th_t, x_t, member_seeds, device):
    t0 = time.perf_counter()
    n_train = th_t.shape[0]
    bs = 2048
    epochs = 36
    members = []
    for seed in member_seeds:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        model = AffineCouplingFlow(dim=18, ctx_dim=28, n_layers=8, hidden=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            perm = torch.randperm(n_train, device=device)
            for i in range(0, n_train, bs):
                idx = perm[i : i + bs]
                loss = -model.log_prob(th_t[idx], x_t[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
        members.append(model.eval())
    return members, round(time.perf_counter() - t0, 3)


def train_cfm(th_t, x_t, device):
    t0 = time.perf_counter()
    n_train = th_t.shape[0]
    bs = 2048
    cfm_epochs = 55
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)
    cfm = ContinuousFlowMatchingNPE(dim=18, ctx_dim=28, hidden=384).to(device)
    opt_c = torch.optim.AdamW(cfm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=cfm_epochs)
    for _ in range(cfm_epochs):
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            x1 = th_t[idx]
            x0 = torch.randn_like(x1)
            t_u = torch.rand((x1.shape[0], 1), device=device)
            xt = (1.0 - t_u) * x0 + t_u * x1
            loss = F.mse_loss(cfm(xt, t_u, x_t[idx]), x1 - x0)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cfm.parameters(), 5.0)
            opt_c.step()
        sched_c.step()
    return cfm.eval(), round(time.perf_counter() - t0, 3)


def compute_exact_stats(k: int, n: int, alpha: float = LOCKED_ID_FPR_ALPHA):
    bt = stats.binomtest(k, n, alpha, alternative="two-sided")
    bt_u = stats.binomtest(k, n, alpha, alternative="greater")
    bt_l = stats.binomtest(k, n, alpha, alternative="less")
    ci95 = bt.proportion_ci(confidence_level=0.95, method="exact")
    ci99 = bt.proportion_ci(confidence_level=0.99, method="exact")
    fpr = float(k) / float(n)
    if float(ci95.low) > alpha:
        verdict = "EXCEEDS_5PCT_CONFIRMED"
    elif float(ci95.high) <= alpha:
        verdict = "BELOW_OR_AT_5PCT_CONFIRMED"
    else:
        verdict = "STRADDLES_5PCT_BOUNDARY"
    return {{
        "n_rejected": int(k),
        "n_trials": int(n),
        "empirical_fpr": round(fpr, 8),
        "null_alpha": float(alpha),
        "exact_binomial_p_two_sided": round(float(bt.pvalue), 12),
        "exact_binomial_p_upper_ge": round(float(bt_u.pvalue), 12),
        "exact_binomial_p_lower_le": round(float(bt_l.pvalue), 12),
        "clopper_pearson_95_ci": [round(float(ci95.low), 8), round(float(ci95.high), 8)],
        "clopper_pearson_99_ci": [round(float(ci99.low), 8), round(float(ci99.high), 8)],
        "gate_passed": bool(fpr <= alpha),
        "calibration_verdict": verdict,
    }}


def evaluate_seeded_trials_affine(members, spec, x_mean, x_std, n_trials, sm_trials, base_seed, device, chunk_size=250):
    t0 = time.perf_counter()
    chi2_thr = float(stats.chi2.ppf(0.995, df=spec["obs_dim"] - spec["ndim"]))
    assert abs(chi2_thr - LOCKED_CHI2_THRESHOLD) < 1e-12, f"chi2 threshold drift: {{chi2_thr}} != {{LOCKED_CHI2_THRESHOLD}}"
    per = 512 // len(members)  # 102 -> 510 effective draws/trial verbatim
    trials = []
    sm_rej = 0
    bsm_rej = 0
    mode_hits = 0
    best_chi2s = []
    true_chi2s = []

    for start in range(0, n_trials, chunk_size):
        end = min(n_trials, start + chunk_size)
        B = end - start
        th_batch = np.zeros((B, spec["ndim"]), dtype=np.float64)
        x_batch = np.zeros((B, spec["obs_dim"]), dtype=np.float64)
        z_chunks = [np.empty((B, per, spec["ndim"]), dtype=np.float32) for _ in members]
        strata = []
        seeds = []

        for bi, idx in enumerate(range(start, end)):
            tseed = base_seed + idx
            seeds.append(tseed)
            rng_d = np.random.default_rng(tseed)
            if idx < sm_trials:
                stratum = "sm_null"
                th_i = np.zeros(spec["ndim"], dtype=np.float64)
            else:
                stratum = "bsm_prior"
                th_i = rng_d.normal(0.0, 0.85, size=spec["ndim"])
            x_i = forward_mean_np(th_i[None, :], spec)[0] + rng_d.normal(size=spec["obs_dim"]) @ spec["chol"].T
            th_batch[bi] = th_i
            x_batch[bi] = x_i
            strata.append(stratum)
            rng_p = np.random.default_rng(tseed + POSTERIOR_LATENT_OFFSET)
            for mi in range(len(members)):
                z_chunks[mi][bi] = rng_p.standard_normal((per, spec["ndim"])).astype(np.float32)

        x_norm = torch.tensor((x_batch - x_mean) / x_std, dtype=torch.float32, device=device)
        parts = [
            m.sample_from_z(x_norm, torch.tensor(z_chunks[mi], device=device))
            for mi, m in enumerate(members)
        ]
        draws_np = torch.cat(parts, dim=1).cpu().numpy()  # (B, 510, 18)

        for bi, idx in enumerate(range(start, end)):
            ll_cands = exact_loglik_np(draws_np[bi], x_batch[bi], spec)
            ll_true = float(exact_loglik_np(th_batch[bi : bi + 1], x_batch[bi], spec)[0])
            best_ll = float(np.max(ll_cands))
            best_chi2 = -2.0 * best_ll
            true_chi2 = -2.0 * ll_true
            delta_mode = -2.0 * (best_ll - ll_true)
            rejected = bool(best_chi2 > chi2_thr)
            if delta_mode <= 4.0:
                mode_hits += 1
            if rejected:
                if strata[bi] == "sm_null":
                    sm_rej += 1
                else:
                    bsm_rej += 1
            best_chi2s.append(best_chi2)
            true_chi2s.append(true_chi2)
            trials.append({{
                "trial_index": idx,
                "trial_seed": seeds[bi],
                "stratum": strata[bi],
                "best_chi2": float(best_chi2),
                "true_chi2": float(true_chi2),
                "delta_chi2_mode": float(delta_mode),
                "rejected": rejected,
            }})

    h = hashlib.sha256()
    for row in trials:
        h.update((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\\n").encode("utf-8"))
    n_rej = sm_rej + bsm_rej
    return {{
        "eval_elapsed_s": round(time.perf_counter() - t0, 3),
        "trial_log_sha256": h.hexdigest(),
        "statistics": compute_exact_stats(n_rej, n_trials),
        "strata": {{
            "sm_null": compute_exact_stats(sm_rej, sm_trials),
            "bsm_prior": compute_exact_stats(bsm_rej, n_trials - sm_trials),
        }},
        "exact_ll_mode_recall": round(mode_hits / float(n_trials), 6),
        "best_chi2_quantiles": {{
            "q50": round(float(np.quantile(best_chi2s, 0.50)), 5),
            "q90": round(float(np.quantile(best_chi2s, 0.90)), 5),
            "q95": round(float(np.quantile(best_chi2s, 0.95)), 5),
            "q99": round(float(np.quantile(best_chi2s, 0.99)), 5),
            "max": round(float(np.max(best_chi2s)), 5),
        }},
        "true_chi2_quantiles": {{
            "q50": round(float(np.quantile(true_chi2s, 0.50)), 5),
            "q90": round(float(np.quantile(true_chi2s, 0.90)), 5),
            "q95": round(float(np.quantile(true_chi2s, 0.95)), 5),
            "q99": round(float(np.quantile(true_chi2s, 0.99)), 5),
            "max": round(float(np.max(true_chi2s)), 5),
        }},
        "trials": trials,
    }}


def evaluate_seeded_trials_cfm(cfm, spec, x_mean, x_std, n_trials, sm_trials, base_seed, device, chunk_size=250):
    t0 = time.perf_counter()
    chi2_thr = float(stats.chi2.ppf(0.995, df=spec["obs_dim"] - spec["ndim"]))
    n_draws = 512
    sm_rej = 0
    bsm_rej = 0
    mode_hits = 0
    best_chi2s = []
    for start in range(0, n_trials, chunk_size):
        end = min(n_trials, start + chunk_size)
        B = end - start
        th_batch = np.zeros((B, spec["ndim"]), dtype=np.float64)
        x_batch = np.zeros((B, spec["obs_dim"]), dtype=np.float64)
        z_batch = np.empty((B, n_draws, spec["ndim"]), dtype=np.float32)
        strata = []
        for bi, idx in enumerate(range(start, end)):
            tseed = base_seed + idx
            rng_d = np.random.default_rng(tseed)
            if idx < sm_trials:
                strata.append("sm_null")
                th_i = np.zeros(spec["ndim"], dtype=np.float64)
            else:
                strata.append("bsm_prior")
                th_i = rng_d.normal(0.0, 0.85, size=spec["ndim"])
            x_i = forward_mean_np(th_i[None, :], spec)[0] + rng_d.normal(size=spec["obs_dim"]) @ spec["chol"].T
            th_batch[bi] = th_i
            x_batch[bi] = x_i
            rng_p = np.random.default_rng(tseed + POSTERIOR_LATENT_OFFSET)
            z_batch[bi] = rng_p.standard_normal((n_draws, spec["ndim"])).astype(np.float32)
        x_norm = torch.tensor((x_batch - x_mean) / x_std, dtype=torch.float32, device=device)
        draws_np = cfm.sample_from_z(x_norm, torch.tensor(z_batch, device=device), steps=24).cpu().numpy()
        for bi in range(B):
            ll_cands = exact_loglik_np(draws_np[bi], x_batch[bi], spec)
            ll_true = float(exact_loglik_np(th_batch[bi : bi + 1], x_batch[bi], spec)[0])
            best_ll = float(np.max(ll_cands))
            best_chi2 = -2.0 * best_ll
            best_chi2s.append(best_chi2)
            if (-2.0 * (best_ll - ll_true)) <= 4.0:
                mode_hits += 1
            if best_chi2 > chi2_thr:
                if strata[bi] == "sm_null":
                    sm_rej += 1
                else:
                    bsm_rej += 1
    return {{
        "eval_elapsed_s": round(time.perf_counter() - t0, 3),
        "statistics": compute_exact_stats(sm_rej + bsm_rej, n_trials),
        "strata": {{
            "sm_null": compute_exact_stats(sm_rej, sm_trials),
            "bsm_prior": compute_exact_stats(bsm_rej, n_trials - sm_trials),
        }},
        "exact_ll_mode_recall": round(mode_hits / float(n_trials), 6),
        "best_chi2_quantiles": {{
            "q50": round(float(np.quantile(best_chi2s, 0.50)), 5),
            "q90": round(float(np.quantile(best_chi2s, 0.90)), 5),
            "q95": round(float(np.quantile(best_chi2s, 0.95)), 5),
            "q99": round(float(np.quantile(best_chi2s, 0.99)), 5),
            "max": round(float(np.max(best_chi2s)), 5),
        }},
    }}


def evaluate_ood_check(sampler_fn, spec, x_mean, x_std, n_ood, base_seed, device, chunk_size=250):
    chi2_thr = float(stats.chi2.ppf(0.995, df=spec["obs_dim"] - spec["ndim"]))
    chi2s = []
    for start in range(0, n_ood, chunk_size):
        end = min(n_ood, start + chunk_size)
        B = end - start
        x_ood = np.zeros((B, spec["obs_dim"]), dtype=np.float64)
        for bi, idx in enumerate(range(start, end)):
            rng_d = np.random.default_rng(base_seed + idx)
            th_i = rng_d.normal(0.0, 0.85, size=spec["ndim"])
            nd = spec["null_basis"] @ rng_d.normal(size=spec["null_basis"].shape[1])
            nd = nd / np.linalg.norm(nd)
            x_ood[bi] = forward_mean_np(th_i[None, :], spec)[0] + rng_d.normal(size=spec["obs_dim"]) @ spec["chol"].T + (6.5 * 0.30 * nd)
        x_norm = torch.tensor((x_ood - x_mean) / x_std, dtype=torch.float32, device=device)
        draws_np = sampler_fn(x_norm).cpu().numpy()
        for bi in range(B):
            chi2s.append(float(-2.0 * np.max(exact_loglik_np(draws_np[bi], x_ood[bi], spec))))
    n_rej = int(sum(1 for c in chi2s if c > chi2_thr))
    return {{
        "n_ood_trials": n_ood,
        "n_ood_rejected": n_rej,
        "ood_exact_ll_rejection_rate": round(n_rej / float(n_ood), 6),
        "ood_median_chi2": round(float(np.median(chi2s)), 4),
    }}


def evaluate_original_n150_repro(members, spec, x_mean, x_std, device):
    """Exact original wave2/sbi_flow_boed_18d.py seed-77 N=150 path as sanity check."""
    rng = np.random.default_rng(77)
    ndim, obs_dim = spec["ndim"], spec["obs_dim"]
    # Advance rng identically to SBC+TARP block before N=150 recall/ID-FPR draw
    _ = rng.normal(0.0, 0.85, size=(300, ndim))
    _ = rng.normal(size=(300, obs_dim))
    _ = rng.normal(0.0, 1.0, size=(300, 1, ndim))
    th_rec = np.vstack([np.zeros((30, ndim)), rng.normal(0.0, 0.85, size=(120, ndim))])
    x_rec = forward_mean_np(th_rec, spec) + rng.normal(size=(150, obs_dim)) @ spec["chol"].T
    xr_norm = torch.tensor((x_rec - x_mean) / x_std, dtype=torch.float32, device=device)
    torch.manual_seed(77)
    per = 512 // len(members)
    parts = [m.sample(xr_norm, per) for m in members]
    d_rec = torch.cat(parts, dim=1).cpu().numpy()
    chi2_thr = float(stats.chi2.ppf(0.995, df=obs_dim - ndim))
    id_chi2s = [float(-2.0 * np.max(exact_loglik_np(d_rec[i], x_rec[i], spec))) for i in range(150)]
    n_rej = int(sum(1 for c in id_chi2s if c > chi2_thr))
    return {{
        "n_trials": 150,
        "n_rejected": n_rej,
        "empirical_fpr": round(n_rej / 150.0, 6),
        "id_median_chi2": round(float(np.median(id_chi2s)), 4),
    }}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log_prog(2, 100, "GPU8_Calibrate_18D_Flavio", f"device={{gpu_name}}")
    spec = calibrate_real_physics_jacobian()

    # Experiment 1: Primary repeat (N=5,000, exact original seeds)
    log_prog(10, 100, "GPU8_Train_Primary_Affine5x", "seeds=1000..1004")
    th_p, x_p, xm_p, xs_p = make_training_bank(spec, int(PROTOCOL["primary_train_data_seed"]), device)
    primary_members, primary_train_s = train_affine_ensemble(
        th_p, x_p, PROTOCOL["primary_member_seeds"], device
    )
    log_prog(25, 100, "GPU8_Eval_Primary_N5000", f"train={{primary_train_s}}s")
    primary_eval = evaluate_seeded_trials_affine(
        primary_members,
        spec,
        xm_p,
        xs_p,
        int(PROTOCOL["primary_n_trials"]),
        int(PROTOCOL["primary_sm_trials"]),
        int(PROTOCOL["primary_base_seed"]),
        device,
    )
    primary_n150 = evaluate_original_n150_repro(primary_members, spec, xm_p, xs_p, device)
    primary_ood = evaluate_ood_check(
        lambda ctx: torch.cat([m.sample(ctx, 512 // len(primary_members)) for m in primary_members], dim=1),
        spec,
        xm_p,
        xs_p,
        int(PROTOCOL["ood_n_trials"]),
        int(PROTOCOL["ood_base_seed"]),
        device,
    )
    primary_block = {{
        "replicate_id": "primary",
        "train_data_seed": int(PROTOCOL["primary_train_data_seed"]),
        "member_seeds": list(PROTOCOL["primary_member_seeds"]),
        "train_elapsed_s": primary_train_s,
        **primary_eval,
        "original_n150_repro_check": primary_n150,
        "ood_check": primary_ood,
    }}

    # Experiment 3: Secondary CFM reference on identical N=5,000 trials
    log_prog(35, 100, "GPU8_Train_CFM_Reference", "seed=2026")
    cfm_model, cfm_train_s = train_cfm(th_p, x_p, device)
    cfm_eval = evaluate_seeded_trials_cfm(
        cfm_model,
        spec,
        xm_p,
        xs_p,
        int(PROTOCOL["primary_n_trials"]),
        int(PROTOCOL["primary_sm_trials"]),
        int(PROTOCOL["primary_base_seed"]),
        device,
    )
    cfm_ood = evaluate_ood_check(
        lambda ctx: cfm_model.sample_from_z(ctx, torch.randn((ctx.shape[0], 512, 18), device=device), steps=24),
        spec,
        xm_p,
        xs_p,
        int(PROTOCOL["ood_n_trials"]),
        int(PROTOCOL["ood_base_seed"]),
        device,
    )
    cfm_reference = {{
        "estimator": "cfm_flow_matching",
        "train_data_seed": int(PROTOCOL["primary_train_data_seed"]),
        "cfm_seed": 2026,
        "train_elapsed_s": cfm_train_s,
        **cfm_eval,
        "ood_check": cfm_ood,
    }}

    # Experiment 2: 4 independent full retraining replicates (4 x 1,000 trials)
    rep_blocks = []
    for r_idx, rep in enumerate(REPLICATES):
        log_prog(45 + r_idx * 12, 100, f"GPU8_Replicate_{{rep['replicate_id']}}", f"seed={{rep['train_data_seed']}}")
        th_r, x_r, xm_r, xs_r = make_training_bank(spec, int(rep["train_data_seed"]), device)
        r_members, r_train_s = train_affine_ensemble(th_r, x_r, rep["member_seeds"], device)
        r_eval = evaluate_seeded_trials_affine(
            r_members,
            spec,
            xm_r,
            xs_r,
            int(rep["n_trials"]),
            int(rep["sm_trials"]),
            int(rep["base_seed"]),
            device,
        )
        rep_blocks.append({{
            "replicate_id": rep["replicate_id"],
            "train_data_seed": int(rep["train_data_seed"]),
            "member_seeds": list(rep["member_seeds"]),
            "train_elapsed_s": r_train_s,
            **r_eval,
        }})

    # Write combined JSONL trial log (all 9,000 affine_ensemble_5x trials)
    all_affine_blocks = [primary_block] + rep_blocks
    trial_path = pathlib.Path(TRIAL_JSONL)
    trial_path.parent.mkdir(parents=True, exist_ok=True)
    with trial_path.open("w", encoding="utf-8") as fh:
        for blk in all_affine_blocks:
            rid = blk["replicate_id"]
            for row in blk["trials"]:
                fh.write(json.dumps({{"replicate_id": rid, **row}}, sort_keys=True, separators=(",", ":")) + "\\n")

    pooled_k = sum(int(b["statistics"]["n_rejected"]) for b in all_affine_blocks)
    pooled_n = sum(int(b["statistics"]["n_trials"]) for b in all_affine_blocks)
    rep_fprs = [float(b["statistics"]["empirical_fpr"]) for b in all_affine_blocks]
    pooled_stats = compute_exact_stats(pooled_k, pooled_n)
    pooled_stats["ensemble_count"] = len(all_affine_blocks)
    pooled_stats["per_ensemble_fpr_min"] = round(min(rep_fprs), 8)
    pooled_stats["per_ensemble_fpr_median"] = round(float(np.median(rep_fprs)), 8)
    pooled_stats["per_ensemble_fpr_max"] = round(max(rep_fprs), 8)
    pooled_stats["per_ensemble_fpr_sd"] = round(float(np.std(rep_fprs, ddof=1)), 8)

    report = {{
        "schema": {SCHEMA_GPU8_REPEAT!r},
        "trust_tier": {REQUIRED_CLASS_C_TRUST_TIER!r},
        "epistemic_class": {EPISTEMIC_CLASS_C_QUARANTINED!r},
        "kernel_authority": {KERNEL_AUTHORITY_FORGE!r},
        "computed_not_proved": True,
        "compute_target": COMPUTE_TARGET,
        "compute_pool": COMPUTE_POOL,
        "gpu_name": gpu_name,
        "versions": {{
            "python": platform.python_version(),
            "numpy": getattr(np, "__version__", "unknown"),
            "scipy": getattr(scipy, "__version__", "unknown"),
            "torch": getattr(torch, "__version__", "unknown"),
            "cuda": str(torch.version.cuda),
            "flavio": spec["flavio_version"],
            "wilson": spec["wilson_version"],
        }},
        "flavio_live_anchored": True,
        "flavio_anchored_obs": int(spec["flavio_obs"]),
        "protocol": PROTOCOL,
        "primary_repeat": primary_block,
        "retraining_replicates": rep_blocks,
        "pooled_affine_ensemble_5x": pooled_stats,
        "cfm_reference": cfm_reference,
        "first_unjustified_step": (
            "Off-kernel Class-C empirical calibration measurement of 18D affine_ensemble_5x "
            "neural posterior estimator on a linear-quadratic simulator (6/28 observables "
            "anchored via flavio, 22/28 from seeded random matrices); computed, not formally "
            "verified in the Lean 4 or nanoda_lib kernel."
        ),
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }}
    out_p = pathlib.Path(OUTPUT_JSON)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    log_prog(
        100,
        100,
        "GPU8_COMPLETE",
        f"primary={{primary_block['statistics']['n_rejected']}}/{{primary_block['statistics']['n_trials']}} "
        f"({{primary_block['statistics']['empirical_fpr']:.5f}}, {{primary_block['statistics']['calibration_verdict']}}) "
        f"pooled={{pooled_k}}/{{pooled_n}} elapsed={{report['total_elapsed_s']}}s",
    )


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Deterministic Zero-CU Smoke Fixtures (Honest PASS & Honest FAIL Modes)
# ---------------------------------------------------------------------------
def _make_smoke_block(
    *,
    replicate_id: str,
    train_data_seed: int,
    member_seeds: Sequence[int],
    n_trials: int,
    sm_trials: int,
    base_seed: int,
    sm_rejects: int,
    bsm_rejects: int,
) -> Dict[str, Any]:
    trials: List[Dict[str, Any]] = []
    bsm_trials = n_trials - sm_trials
    for idx in range(n_trials):
        is_sm = idx < sm_trials
        if is_sm:
            rej = idx < sm_rejects
            stratum = "sm_null"
        else:
            rej = (idx - sm_trials) < bsm_rejects
            stratum = "bsm_prior"
        best_chi2 = round(LOCKED_CHI2_THRESHOLD + 2.5 + (idx % 7) * 0.1, 6) if rej else round(14.5 + (idx % 11) * 0.2, 6)
        trials.append(
            {
                "trial_index": idx,
                "trial_seed": base_seed + idx,
                "stratum": stratum,
                "best_chi2": best_chi2,
                "true_chi2": round(27.5 + (idx % 5) * 0.3, 6),
                "delta_chi2_mode": 0.8,
                "rejected": rej,
            }
        )
    total_rej = sm_rejects + bsm_rejects
    return {
        "replicate_id": replicate_id,
        "train_data_seed": train_data_seed,
        "member_seeds": list(member_seeds),
        "train_elapsed_s": 0.0,
        "eval_elapsed_s": 0.0,
        "trial_log_sha256": compute_trial_log_sha256(trials),
        "statistics": compute_calibration_statistics(total_rej, n_trials, alpha=LOCKED_ID_FPR_ALPHA),
        "strata": {
            "sm_null": compute_calibration_statistics(sm_rejects, sm_trials, alpha=LOCKED_ID_FPR_ALPHA),
            "bsm_prior": compute_calibration_statistics(bsm_rejects, bsm_trials, alpha=LOCKED_ID_FPR_ALPHA),
        },
        "exact_ll_mode_recall": 1.0,
        "best_chi2_quantiles": compute_quantiles([t["best_chi2"] for t in trials]),
        "trials": trials,
    }


def build_smoke_gpu8_repeat_report(*, primary_rejects: int = 330) -> Dict[str, Any]:
    """Build deterministic zero-CU smoke report covering full 9,000-trial structure.

    Defaults to `primary_rejects=330` (`6.60%`, honest `GATE_FAIL` / `EXCEEDS_5PCT_CONFIRMED`)
    so tests verify the validator accepts honest failing calibration measurements without bias.
    """
    sm_rej_p = min(PRIMARY_SM_TRIALS, primary_rejects // 5)
    bsm_rej_p = primary_rejects - sm_rej_p
    primary = _make_smoke_block(
        replicate_id="primary",
        train_data_seed=PRIMARY_TRAIN_DATA_SEED,
        member_seeds=PRIMARY_MEMBER_SEEDS,
        n_trials=PRIMARY_N_TRIALS,
        sm_trials=PRIMARY_SM_TRIALS,
        base_seed=PRIMARY_BASE_SEED,
        sm_rejects=sm_rej_p,
        bsm_rejects=bsm_rej_p,
    )
    rep_rate = float(primary_rejects) / float(PRIMARY_N_TRIALS)
    replicates: List[Dict[str, Any]] = []
    for r in PRE_REGISTERED_REPLICATES:
        r_rej = int(round(rep_rate * r.n_trials))
        r_sm_rej = min(r.sm_trials, r_rej // 5)
        r_bsm_rej = r_rej - r_sm_rej
        replicates.append(
            _make_smoke_block(
                replicate_id=r.replicate_id,
                train_data_seed=r.train_data_seed,
                member_seeds=r.member_seeds,
                n_trials=r.n_trials,
                sm_trials=r.sm_trials,
                base_seed=r.base_seed,
                sm_rejects=r_sm_rej,
                bsm_rejects=r_bsm_rej,
            )
        )
    all_blocks = [primary] + replicates
    pooled_k = sum(int(b["statistics"]["n_rejected"]) for b in all_blocks)
    pooled_n = sum(int(b["statistics"]["n_trials"]) for b in all_blocks)
    pooled = compute_calibration_statistics(pooled_k, pooled_n, alpha=LOCKED_ID_FPR_ALPHA)
    pooled["ensemble_count"] = len(all_blocks)

    report: Dict[str, Any] = {
        "synthetic_smoke_fixture": True,
        "schema": SCHEMA_GPU8_REPEAT,
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "epistemic_class": EPISTEMIC_CLASS_C_QUARANTINED,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "computed_not_proved": True,
        "compute_target": "smoke_fixture",
        "compute_pool": "LOCAL",
        "gpu_name": "synthetic_smoke",
        "flavio_live_anchored": True,
        "flavio_anchored_obs": LOCKED_FLAVIO_ANCHORED_OBS,
        "protocol": dict(LOCKED_PROTOCOL_MANIFEST),
        "primary_repeat": primary,
        "retraining_replicates": replicates,
        "pooled_affine_ensemble_5x": pooled,
        "first_unjustified_step": (
            "Synthetic zero-CU smoke fixture testing GPU-8 validator and exact binomial/Clopper-Pearson "
            "statistics; no empirical measurement was run in smoke mode."
        ),
        "total_elapsed_s": 0.0,
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="gpu8_smoke_report")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GPU-8 18D affine_ensemble_5x High-N Calibration Repeat Runner & Fail-Closed Validator"
    )
    parser.add_argument("--show-protocol", action="store_true", help="Print the locked protocol manifest JSON.")
    parser.add_argument("--smoke", action="store_true", help="Validate synthetic zero-CU smoke reports.")
    parser.add_argument("--validate", default="", help="Validate a recorded GPU-8 repeat JSON report fail-closed.")
    parser.add_argument("--emit-worker", default="", help="Write the self-contained GPU worker script to PATH.")
    parser.add_argument("--out-json", default="gpu8_repeat_report.json", help="Worker output report JSON path.")
    parser.add_argument("--out-jsonl", default="gpu8_repeat_trials.jsonl", help="Worker per-trial JSONL path.")
    parser.add_argument("--compute-target", default="local_gpu", help="Worker compute target label.")
    parser.add_argument("--compute-pool", default="LOCAL", help="Worker compute pool label (LOCAL|U1|U2|U3).")
    parser.add_argument("--analyze", nargs=2, type=int, metavar=("K", "N"), help="Compute exact binomial + CP CIs for K/N vs 0.05.")
    args = parser.parse_args(argv)

    if args.show_protocol:
        print(json.dumps(LOCKED_PROTOCOL_MANIFEST, indent=2, sort_keys=True))
        return 0
    if args.analyze:
        k, n = args.analyze
        print(json.dumps(compute_calibration_statistics(k, n, alpha=LOCKED_ID_FPR_ALPHA), indent=2, sort_keys=True))
        return 0
    if args.emit_worker:
        src = build_gpu8_worker_script(
            output_json_path=args.out_json,
            trial_jsonl_path=args.out_jsonl,
            compute_target=args.compute_target,
            compute_pool=args.compute_pool,
        )
        p = Path(args.emit_worker)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
        print(json.dumps({"ok": True, "emitted": str(p), "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest()}))
        return 0
    if args.smoke:
        rep_fail = build_smoke_gpu8_repeat_report(primary_rejects=330)
        ok_f, errs_f = validate_gpu8_repeat_report(rep_fail)
        rep_pass = build_smoke_gpu8_repeat_report(primary_rejects=195)
        ok_p, errs_p = validate_gpu8_repeat_report(rep_pass)
        summary = {
            "ok": ok_f and ok_p,
            "honest_fail_smoke_valid": ok_f,
            "honest_fail_verdict": rep_fail["primary_repeat"]["statistics"]["calibration_verdict"],
            "honest_pass_smoke_valid": ok_p,
            "honest_pass_verdict": rep_pass["primary_repeat"]["statistics"]["calibration_verdict"],
            "errors": errs_f + errs_p,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["ok"] else 1
    if args.validate:
        data = json.loads(Path(args.validate).read_text(encoding="utf-8"))
        ok, errs = validate_gpu8_repeat_report(data)
        print(json.dumps({"ok": ok, "errors": errs}, indent=2, sort_keys=True))
        return 0 if ok else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
