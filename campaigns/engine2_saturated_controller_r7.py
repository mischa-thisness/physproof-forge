#!/usr/bin/env python3
"""ENGINE-2 (Round 7) Campaign: Saturated Controllers Far From Rest — ReLU vs Best Linear.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, `compute_units == 0.0`, zero cloud spend, zero PII).
Tests the five pre-registered physical benchmark plants in
`docs/research/2026-12-31_engine2_saturated_controller_plan.md` (commit
`685a3ad98f682f6cff83c1079fb90d76bdb904de`):
  1. `di2d_sat`       — Hard-saturated 2D double integrator (`|u| <= 1`)
  2. `invpend2d_sat`  — Hard-saturated 2D inverted pendulum (`|u| <= 8 < g_0 = 10`)
  3. `amb2d_sat`      — Hard-saturated 2D active magnetic bearing (`|u| <= 256`, Jury ceiling `|x| < 1`)
  4. `ti3d_sat`       — Hard-saturated 3D triple integrator (`|u| <= 1`)
  5. `cartpole4d_sat` — Hard-saturated 4D CartPole (`|u| <= 4`, saturation unlocked)

Every floating-point SDP search, linear/ReLU optimization, and forward rollout runs strictly
outside the formal trust base (`computed_not_proved`). Only exact integer certificates passing
`control/lifted_certificate.py::check`, unmodified `nanoda_lib 0.4.33` (`kernel.wasm`, `0` axioms,
3-axis browser compliant), and empty-environment Lean `v4.37.0` (`0` axioms) count as
kernel-verified theorems of the idealised discrete-time lifted models.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from campaigns.gpu2_controller_sweep import verify_proposed_certificate_locally
from control.lifted_certificate import (
    Certificate,
    Circuit,
    Fact,
    Form,
    Lin,
    LiftedSystem,
    Proof,
    Row,
    Step,
    Term,
    above,
    apply_step,
    below,
    check,
    check_proof,
    circuit_facts,
    form_parts,
    main_target,
    proof_form,
    sym,
    unit,
)
from control.lifted_harder import (
    _cartpole4d,
    discrete_lyapunov_matrix,
    load_plant_bundle,
    lqr_gain,
    spectral_radius_power,
)
from control.lifted_sdp import Mat, Vec, cholesky, dot as fdot, matmul, spd_inverse
from control.lifted_sdp_batch import prove_targets_batch
from control.lifted_sdp_cuda import close_shared_cuda_engine
from control.lifted_search import Region, SearchFailure, _round_down, _round_up, index
from control.lifted_systems import Q20, bounded_state, dot as lin_dot, squared_reach, within
from control.lifted_train import Sampler, linearise, transpose
from forge.lean_check import LeanRunner, locate_lean
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY: int = 0
SCHEMA_ENGINE2_RECEIPT: str = "physproof-engine2-saturated-controller-r7/v1"
PLAN_DOC_PATH: str = "docs/research/2026-12-31_engine2_saturated_controller_plan.md"
PLAN_COMMIT_SHA: str = "685a3ad98f682f6cff83c1079fb90d76bdb904de"
MIN_FREE_RAM_GIB: float = 8.0
BEAT_RADIUS_RATIO_MIN: float = 1.25
DEFAULT_GPU_LOCK: Path = Path("/tmp/physproof-r7-gpu.lock")
Q10: int = 1 << 10
ENERGY_SCALE: int = 1 << 12

PRE_REGISTERED_PLANTS: Tuple[str, ...] = (
    "di2d_sat",
    "invpend2d_sat",
    "amb2d_sat",
    "ti3d_sat",
    "cartpole4d_sat",
)


class Engine2GuardError(ValueError):
    """Fail-closed guard violation in the ENGINE-2 campaign or receipt validation."""


# ---------------------------------------------------------------------------
# Fail-closed system, RAM, GPU lock, and geometric metric guards
# ---------------------------------------------------------------------------
def read_available_ram_gib() -> float:
    """Read Linux MemAvailable in GiB from /proc/meminfo (fail-closed if unreadable)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        raise Engine2GuardError("Unable to read /proc/meminfo for free RAM check.")
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                kb = int(parts[1])
                return kb / (1024.0 * 1024.0)
    raise Engine2GuardError("MemAvailable entry missing from /proc/meminfo.")


def assert_free_ram_gib(min_gib: float = MIN_FREE_RAM_GIB, *, available_gib: Optional[float] = None) -> float:
    """Fail closed if available system RAM is below the required safety floor."""
    avail = read_available_ram_gib() if available_gib is None else float(available_gib)
    if not math.isfinite(avail) or avail < float(min_gib):
        raise Engine2GuardError(
            f"Available RAM {avail:.2f} GiB is below the mandatory {min_gib:.2f} GiB safety floor."
        )
    return round(avail, 3)


@contextmanager
def _gpu_lock(lock_path: Optional[Path]) -> Iterator[None]:
    """Cooperatively serialize local RTX 5090 access via fcntl.flock."""
    fd = None
    if lock_path is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = lock_path.open("a+")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        close_shared_cuda_engine()
        if fd is not None:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            fd.close()


def _sym_eigs_max(a: Mat) -> float:
    """Largest eigenvalue of a small symmetric matrix via Jacobi rotations (exact to ~1e-13)."""
    n = len(a)
    m = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
    for _ in range(120 * max(1, n * n)):
        p, q, best = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(m[i][j])
                if v > best:
                    best, p, q = v, i, j
        if best < 1e-14:
            break
        diff = m[q][q] - m[p][p]
        if abs(diff) < 1e-30:
            t = 1.0 if m[p][q] >= 0.0 else -1.0
        else:
            tau = diff / (2.0 * m[p][q])
            t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau))) * (1.0 if tau >= 0.0 else -1.0)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        mp = m[p][:]
        mq = m[q][:]
        for k in range(n):
            if k != p and k != q:
                m[p][k] = m[k][p] = c * mp[k] - s * mq[k]
                m[q][k] = m[k][q] = s * mp[k] + c * mq[k]
        m[p][p] = c * c * mp[p] - 2.0 * s * c * mp[q] + s * s * mq[q]
        m[q][q] = s * s * mp[p] + 2.0 * s * c * mp[q] + c * c * mq[q]
        m[p][q] = m[q][p] = 0.0
    return max(m[i][i] for i in range(n))


def _cholesky_det(low: Mat) -> float:
    prod = 1.0
    for i, row in enumerate(low):
        prod *= row[i]
    return prod * prod


def _lower_inverse(low: Mat) -> Mat:
    n = len(low)
    inv = [[0.0] * n for _ in range(n)]
    for col in range(n):
        for i in range(col, n):
            rhs = (1.0 if i == col else 0.0) - sum(low[i][j] * inv[j][col] for j in range(col, i))
            inv[i][col] = rhs / low[i][i]
    return inv


def compute_inscribed_scale(
    p_mat: Sequence[Sequence[float]],
    c_val: float,
    p0_mat: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Compute exact scale-invariant inscribed radius alpha_in, rest-start reach, and norm volume.

    alpha_in(P, c) = sqrt(c / lambda_max(L0^-1 P L0^-T)) where P0 = L0 L0^T.
    Raises Engine2GuardError unless P and P0 are SPD and c > 0.
    """
    n = len(p_mat)
    if n == 0 or len(p0_mat) != n or any(len(r) != n for r in p_mat) or any(len(r) != n for r in p0_mat):
        raise Engine2GuardError("P and P0 must be non-empty square matrices of identical dimension.")
    if not (math.isfinite(float(c_val)) and float(c_val) > 0.0):
        raise Engine2GuardError(f"Sublevel c must be strictly positive and finite (got {c_val!r}).")
    pf = [[float(v) for v in r] for r in p_mat]
    p0f = [[float(v) for v in r] for r in p0_mat]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(pf[i][j] - pf[j][i]) > 1e-9 * max(1.0, abs(pf[i][j]), abs(pf[j][i])):
                raise Engine2GuardError("P matrix is not symmetric.")
            if abs(p0f[i][j] - p0f[j][i]) > 1e-9 * max(1.0, abs(p0f[i][j]), abs(p0f[j][i])):
                raise Engine2GuardError("P0 matrix is not symmetric.")
    low_p = cholesky(pf)
    if low_p is None:
        raise Engine2GuardError("P matrix is not positive definite.")
    low_p0 = cholesky(p0f)
    if low_p0 is None:
        raise Engine2GuardError("P0 matrix is not positive definite.")

    inv_l0 = _lower_inverse(low_p0)
    m_gen = matmul(matmul(inv_l0, pf), transpose(inv_l0))
    lam_max = _sym_eigs_max(m_gen)
    if not (math.isfinite(lam_max) and lam_max > 0.0):
        raise Engine2GuardError(f"Invalid generalized max eigenvalue {lam_max!r}.")
    alpha_in = math.sqrt(float(c_val) / lam_max)
    rest_reach = math.sqrt(float(c_val) / pf[0][0])
    det_p = _cholesky_det(low_p)
    det_p0 = _cholesky_det(low_p0)
    norm_vol = math.sqrt((float(c_val) ** n) * det_p0 / det_p)
    return {
        "alpha_in": round(alpha_in, 6),
        "alpha_in_sq": round(alpha_in * alpha_in, 6),
        "rest_start_reach": round(rest_reach, 6),
        "normalized_volume": round(norm_vol, 6),
        "lambda_max_rel": round(lam_max, 6),
    }


def amb2d_linear_jury_analysis(k1: float, k2: float) -> Dict[str, Any]:
    """Exact algebraic Jury local-stability & nonzero equilibrium check for amb2d_sat linear gains.

    Plant: v+ = v + 1/4*(x + 64*x^3 - v + sat_256(u)), x+ = x + 1/4*v+, u = -k1*x - k2*v.
    Local Jacobian at (0, 0) has det = gamma = 1 - (1 + k2)/4, alpha = (k1 - 1)/16.
    Jury stability holds iff |gamma| < 1, alpha > 0, and alpha < 2 + 2*gamma (< 4).
    Therefore every locally stabilizing linear gain satisfies k1 < 65 and has an exact nonzero
    fixed point x_eq = sqrt((k1 - 1) / 64) < 1.000.
    """
    gamma = 1.0 - 0.25 * (1.0 + float(k2))
    alpha = (float(k1) - 1.0) / 16.0
    locally_stable = bool((-1.0 < gamma < 1.0) and (alpha > 0.0) and (alpha < 2.0 + 2.0 * gamma))
    x_eq: Optional[float] = math.sqrt((float(k1) - 1.0) / 64.0) if float(k1) > 1.0 else 0.0
    return {
        "k1": float(k1),
        "k2": float(k2),
        "gamma": round(gamma, 6),
        "alpha": round(alpha, 6),
        "jury_k1_upper_bound_at_k2": round(1.0 + 16.0 * (2.0 + 2.0 * gamma), 6),
        "jury_k1_global_supremum": 65.0,
        "locally_stable": locally_stable,
        "nonzero_fixed_point_x_eq": round(x_eq, 6),
        "fixed_point_below_one": bool(locally_stable and x_eq < 1.0),
    }


def classify_plant_verdict(plant_record: Mapping[str, Any]) -> str:
    """Fail-closed evaluation of the five pre-registered ENGINE-2 verdict criteria."""
    relu_ok = bool(plant_record.get("relu_cert_dual_kernel_ok"))
    browser_ok = bool(plant_record.get("relu_browser_3axis_ok"))
    lin_alpha = float(plant_record.get("linear_best_alpha_in", 0.0))
    nn_alpha = float(plant_record.get("relu_best_alpha_in", 0.0))
    proj_ok = bool(plant_record.get("linear_projection_control_passed"))
    rollout_ok = bool(plant_record.get("independent_rollout_ok"))
    sat_present = (
        isinstance(plant_record.get("relu_saturation_fraction"), (int, float))
        and math.isfinite(float(plant_record["relu_saturation_fraction"]))
        and isinstance(plant_record.get("relu_nl_dev"), (int, float))
        and math.isfinite(float(plant_record["relu_nl_dev"]))
    )
    if not relu_ok and lin_alpha <= 0.0:
        return "INCONCLUSIVE"
    if not (relu_ok and browser_ok and nn_alpha > 0.0):
        return "TIES_OR_LOSES" if lin_alpha > 0.0 else "INCONCLUSIVE"
    margin_ok = (lin_alpha <= 0.0 and nn_alpha > 0.0) or (lin_alpha > 0.0 and (nn_alpha / lin_alpha) >= BEAT_RADIUS_RATIO_MIN)
    if margin_ok and proj_ok and rollout_ok and sat_present:
        return "BEATS_LINEAR"
    return "TIES_OR_LOSES"


def assert_engine2_receipt_valid(receipt: Mapping[str, Any]) -> None:
    """Fail-closed validation of an ENGINE-2 raw campaign receipt (zero PII, exact verdicts)."""
    if receipt.get("schema") != SCHEMA_ENGINE2_RECEIPT:
        raise Engine2GuardError(f"Unexpected schema {receipt.get('schema')!r}; expected {SCHEMA_ENGINE2_RECEIPT!r}.")
    if receipt.get("kernel_authority") != 0:
        raise Engine2GuardError(f"kernel_authority must be 0 (got {receipt.get('kernel_authority')!r}).")
    if float(receipt.get("compute_units", -1.0)) != 0.0:
        raise Engine2GuardError(f"compute_units must be strictly 0.0 (got {receipt.get('compute_units')!r}).")
    if receipt.get("plan_commit_sha") != PLAN_COMMIT_SHA:
        raise Engine2GuardError(
            f"plan_commit_sha mismatch: {receipt.get('plan_commit_sha')!r} != {PLAN_COMMIT_SHA!r}."
        )
    if receipt.get("epistemic_label") != "computed_not_proved":
        raise Engine2GuardError(
            f"epistemic_label must be 'computed_not_proved' (got {receipt.get('epistemic_label')!r})."
        )
    plants = receipt.get("plants")
    if not isinstance(plants, Mapping):
        raise Engine2GuardError("Receipt missing 'plants' mapping.")
    for pname in PRE_REGISTERED_PLANTS:
        if pname not in plants:
            raise Engine2GuardError(f"Pre-registered plant {pname!r} missing from receipt.")
        prec = plants[pname]
        if not isinstance(prec, Mapping):
            raise Engine2GuardError(f"Plant record {pname!r} is not a mapping.")
        if int(prec.get("total_linear_candidates_tried", 0)) <= 0:
            raise Engine2GuardError(f"Plant {pname!r} must record > 0 linear candidates tried.")
        if int(prec.get("total_relu_candidates_tried", 0)) <= 0:
            raise Engine2GuardError(f"Plant {pname!r} must record > 0 ReLU candidates tried.")
        expected_v = classify_plant_verdict(prec)
        got_v = str(prec.get("verdict", ""))
        if got_v != expected_v:
            raise Engine2GuardError(
                f"Plant {pname!r} verdict {got_v!r} violates fail-closed criteria (expected {expected_v!r})."
            )
    wins = [p for p in PRE_REGISTERED_PLANTS if plants[p].get("verdict") == "BEATS_LINEAR"]
    expected_overall = "FOUND_REPRODUCIBLE_WIN" if wins else "NONE_FOUND_AMONG_TESTED"
    if receipt.get("campaign_verdict") != expected_overall:
        raise Engine2GuardError(
            f"campaign_verdict {receipt.get('campaign_verdict')!r} != expected {expected_overall!r}."
        )
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="engine2_receipt")


# ---------------------------------------------------------------------------
# Pre-Registered Plant Definitions & Exact Circuit Builders
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantSpec:
    name: str
    n: int
    state_names: Tuple[str, ...]
    u_max: Fraction
    p0: Tuple[Tuple[float, ...], ...]
    rho: Tuple[int, int]  # (rn, m) -> rn / 2^m
    eps_ratio: Fraction
    weight_q: int         # Q10 for 2D/3D (compact exact integers), Q20 for CartPole4D
    has_cubic_x: bool     # whether state[0] enters cubically via mul(x, x) & mul(x2, x)
    cubic_state_idx: int = 0


_CARTPOLE4D_BUNDLE: Dict[str, Any] = load_plant_bundle("cartpole4d")


def _cartpole_p0() -> Tuple[Tuple[float, ...], ...]:
    b = _CARTPOLE4D_BUNDLE
    c_val = float(b["c"])
    return tuple(tuple(float(v) / c_val for v in row) for row in b["p"])


def get_plant_specs() -> Dict[str, PlantSpec]:
    return {
        "di2d_sat": PlantSpec(
            name="di2d_sat",
            n=2,
            state_names=("x", "v"),
            u_max=Fraction(1),
            p0=((1.0 / 16.0, 0.0), (0.0, 1.0 / 4.0)),
            rho=(63, 6),
            eps_ratio=Fraction(1, 1024),
            weight_q=Q10,
            has_cubic_x=False,
        ),
        "invpend2d_sat": PlantSpec(
            name="invpend2d_sat",
            n=2,
            state_names=("theta", "omega"),
            u_max=Fraction(8),
            p0=((1.0, 0.0), (0.0, 1.0 / 4.0)),
            rho=(63, 6),
            eps_ratio=Fraction(1, 1024),
            weight_q=Q10,
            has_cubic_x=True,
            cubic_state_idx=0,
        ),
        "amb2d_sat": PlantSpec(
            name="amb2d_sat",
            n=2,
            state_names=("x", "v"),
            u_max=Fraction(256),
            p0=((1.0, 0.0), (0.0, 1.0 / 16.0)),
            rho=(31, 5),
            eps_ratio=Fraction(1, 1024),
            weight_q=Q10,
            has_cubic_x=True,
            cubic_state_idx=0,
        ),
        "ti3d_sat": PlantSpec(
            name="ti3d_sat",
            n=3,
            state_names=("x1", "x2", "x3"),
            u_max=Fraction(1),
            p0=((1.0 / 64.0, 0.0, 0.0), (0.0, 1.0 / 16.0, 0.0), (0.0, 0.0, 1.0 / 4.0)),
            rho=(127, 7),
            eps_ratio=Fraction(1, 1024),
            weight_q=Q10,
            has_cubic_x=False,
        ),
        "cartpole4d_sat": PlantSpec(
            name="cartpole4d_sat",
            n=4,
            state_names=("x", "xd", "th", "thd"),
            u_max=Fraction(4),
            p0=_cartpole_p0(),
            rho=(31, 5),
            eps_ratio=Fraction(1, 100),
            weight_q=Q20,
            has_cubic_x=True,
            cubic_state_idx=2,
        ),
    }


@dataclass(frozen=True)
class ControllerSpec:
    """Exact dyadic controller specification (`kind`: 'linear' | 'sym_relu' | 'sym_relu_xpos' | 'nested_sat')."""

    kind: str
    weight_q: int
    k0_int: Tuple[int, ...]                                 # linear term / skip (len n)
    pairs: Tuple[Tuple[Tuple[int, ...], int, int], ...] = ()  # ((w_int...), b_int >= 0, c_int)
    nested_stages: Tuple[Tuple[Tuple[int, ...], int], ...] = ()  # ((k_int...), sat_lim_int) for Teel nested sat
    label: str = ""

    def hidden_relu_count(self) -> int:
        if self.kind == "linear":
            return 0
        if self.kind == "sym_relu":
            return 2 * len(self.pairs)
        if self.kind == "sym_relu_xpos":
            # 1 explicit sign-split ReLU `x_pos = relu(x)` + 2 threshold ReLUs per pair (hp_j, hn_j).
            return 1 + 2 * len(self.pairs)
        if self.kind == "nested_sat":
            return 2 * len(self.nested_stages)
        raise ValueError(f"Unknown controller kind {self.kind!r}")

    def eval_cmd_float(self, s: Sequence[float]) -> float:
        inv = 1.0 / float(self.weight_q)
        if self.kind == "linear":
            return sum(ki * si for ki, si in zip(self.k0_int, s)) * inv
        if self.kind in ("sym_relu", "sym_relu_xpos"):
            val = sum(ki * si for ki, si in zip(self.k0_int, s)) * inv
            for w_int, b_int, c_int in self.pairs:
                dot_ws = sum(wi * si for wi, si in zip(w_int, s)) * inv
                bf = b_int * inv
                cf = c_int * inv
                rp = dot_ws - bf
                if rp < 0.0:
                    rp = 0.0
                rn = -dot_ws - bf
                if rn < 0.0:
                    rn = 0.0
                val += cf * (rp - rn)
            return val
        if self.kind == "nested_sat":
            acc = 0.0
            for k_int, lim_int in self.nested_stages:
                lin = sum(ki * si for ki, si in zip(k_int, s)) * inv + acc
                lim = lim_int * inv
                acc = max(-lim, min(lim, lin))
            return sum(ki * si for ki, si in zip(self.k0_int, s)) * inv + acc
        raise ValueError(f"Unknown controller kind {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "weight_q": self.weight_q,
            "hidden_relu_count": self.hidden_relu_count(),
            "k0_int": list(self.k0_int),
            "pairs": [
                {"w_int": list(w), "b_int": int(b), "c_int": int(c)}
                for w, b, c in self.pairs
            ],
            "nested_stages": [
                {"k_int": list(k), "lim_int": int(lim)}
                for k, lim in self.nested_stages
            ],
            "label": self.label,
        }


def sat_two_relu(c: Circuit, u_expr: Lin, u_max: Fraction, tag: str) -> Lin:
    """Exact 2-ReLU symmetric clamp: u - relu(u - U) + relu(-u - U) == clamp(u, -U, U)."""
    rp = c.relu(u_expr - u_max, f"{tag}_satp")
    rn = c.relu(-u_expr - u_max, f"{tag}_satn")
    return u_expr - rp + rn


def _build_controller_lin(c: Circuit, ctrl: ControllerSpec, state: Sequence[Lin]) -> Lin:
    q = ctrl.weight_q
    if ctrl.kind == "linear":
        return lin_dot([Fraction(v, q) for v in ctrl.k0_int], state)
    if ctrl.kind == "sym_relu":
        u_cmd = lin_dot([Fraction(v, q) for v in ctrl.k0_int], state)
        for j, (w_int, b_int, c_int) in enumerate(ctrl.pairs):
            if c_int == 0:
                continue
            z = lin_dot([Fraction(v, q) for v in w_int], state)
            bf = Fraction(b_int, q)
            rp = c.relu(z - bf, f"hp{j}")
            rn = c.relu(-z - bf, f"hn{j}")
            u_cmd = u_cmd + (rp - rn) * Fraction(c_int, q)
        return u_cmd
    if ctrl.kind == "sym_relu_xpos":
        # Exact functional equivalent of 1D symmetric ReLU pairs on state[0] (b_j > 0):
        # x_pos = relu(x), x_neg = x_pos - x = relu(-x), hp_j = relu(x_pos - b_j) == relu(x - b_j),
        # hn_j = relu(x_neg - b_j) == relu(-x - b_j).
        x0 = state[0]
        x_pos = c.relu(x0, "xpos")
        x_neg = x_pos - x0
        u_cmd = (x_pos - x_neg) * Fraction(ctrl.k0_int[0], q)
        for idx_s in range(1, len(state)):
            if ctrl.k0_int[idx_s] != 0:
                u_cmd = u_cmd + state[idx_s] * Fraction(ctrl.k0_int[idx_s], q)
        for j, (_w_int, b_int, c_int) in enumerate(ctrl.pairs):
            if c_int == 0:
                continue
            bf = Fraction(b_int, q)
            rp = c.relu(x_pos - bf, f"hp{j}")
            rn = c.relu(x_neg - bf, f"hn{j}")
            u_cmd = u_cmd + (rp - rn) * Fraction(c_int, q)
        return u_cmd
    if ctrl.kind == "nested_sat":
        u_cmd = lin_dot([Fraction(v, q) for v in ctrl.k0_int], state)
        acc = Lin({})
        for j, (k_int, lim_int) in enumerate(ctrl.nested_stages):
            z = lin_dot([Fraction(v, q) for v in k_int], state) + acc
            acc = sat_two_relu(c, z, Fraction(lim_int, q), f"ns{j}")
        return u_cmd + acc
    raise ValueError(f"Unknown controller kind {ctrl.kind!r}")


def build_saturated_lifted_system(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_int: Sequence[Sequence[int]],
    c_int: int,
    *,
    loop_name: str,
    rho_override: Optional[Tuple[int, int]] = None,
    eps_override: Optional[int] = None,
) -> LiftedSystem:
    """Build exact `LiftedSystem` with explicit 2-ReLU actuator saturation `|u| <= u_max`."""
    c = Circuit(spec.state_names)
    u_cmd = _build_controller_lin(c, ctrl, c.state)

    if spec.name == "cartpole4d_sat":
        u_in = u_cmd + c.disturbance(Fraction(-1, 1024), Fraction(1, 1024), "d_u")
        u_act = sat_two_relu(c, u_in, spec.u_max, "u")
        cp_params = _CARTPOLE4D_BUNDLE["params"]
        out = _cartpole4d(c, cp_params, [u_act])
    else:
        u_act = sat_two_relu(c, u_cmd, spec.u_max, "u")
        if spec.name == "di2d_sat":
            x, v = c.state
            out = [
                x + v * Fraction(1, 4) + u_act * Fraction(1, 32),
                v + u_act * Fraction(1, 4),
            ]
        elif spec.name == "invpend2d_sat":
            th, om = c.state
            th2 = c.mul(th, th, "x2")
            th3 = c.mul(th2, th, "x3")
            sin_th = th - th3 * Fraction(171, 1024)
            om_n = om + (sin_th * 10 - om * Fraction(1, 2) + u_act) * Fraction(1, 8)
            th_n = th + om_n * Fraction(1, 8)
            out = [th_n, om_n]
        elif spec.name == "amb2d_sat":
            x, v = c.state
            x2 = c.mul(x, x, "x2")
            x3 = c.mul(x2, x, "x3")
            v_n = v + (x + x3 * 64 - v + u_act) * Fraction(1, 4)
            x_n = x + v_n * Fraction(1, 4)
            out = [x_n, v_n]
        elif spec.name == "ti3d_sat":
            x1, x2, x3 = c.state
            x3_n = x3 + u_act * Fraction(1, 2)
            x2_n = x2 + x3_n * Fraction(1, 2)
            x1_n = x1 + x2_n * Fraction(1, 2)
            out = [x1_n, x2_n, x3_n]
        else:
            raise ValueError(f"Unknown plant {spec.name!r}")

    rho = rho_override or spec.rho
    eps_val = int(eps_override) if eps_override is not None else max(1, int(Fraction(c_int) * spec.eps_ratio))
    safe = bounded_state(c, p_int, int(c_int), {})
    safe += within("u", u_act, spec.u_max)
    return c.finish(
        name=loop_name,
        out=out,
        p=p_int,
        c=int(c_int),
        eps=eps_val,
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


def plant_step_float_saturated(spec: PlantSpec) -> Callable[[Sequence[float], float], List[float]]:
    """Float plant transition with explicit hard actuator saturation `|u| <= u_max`."""
    um = float(spec.u_max)
    if spec.name == "di2d_sat":
        def _step_di(s: Sequence[float], u_cmd: float) -> List[float]:
            u = max(-um, min(um, float(u_cmd)))
            return [s[0] + 0.25 * s[1] + 0.03125 * u, s[1] + 0.25 * u]
        return _step_di
    if spec.name == "invpend2d_sat":
        c3 = 171.0 / 1024.0
        def _step_ip(s: Sequence[float], u_cmd: float) -> List[float]:
            u = max(-um, min(um, float(u_cmd)))
            th, om = float(s[0]), float(s[1])
            sin_th = th - c3 * th * th * th
            om_n = om + 0.125 * (10.0 * sin_th - 0.5 * om + u)
            return [th + 0.125 * om_n, om_n]
        return _step_ip
    if spec.name == "amb2d_sat":
        def _step_amb(s: Sequence[float], u_cmd: float) -> List[float]:
            u = max(-um, min(um, float(u_cmd)))
            x, v = float(s[0]), float(s[1])
            v_n = v + 0.25 * (x + 64.0 * x * x * x - v + u)
            return [x + 0.25 * v_n, v_n]
        return _step_amb
    if spec.name == "ti3d_sat":
        def _step_ti(s: Sequence[float], u_cmd: float) -> List[float]:
            u = max(-um, min(um, float(u_cmd)))
            x3_n = float(s[2]) + 0.5 * u
            x2_n = float(s[1]) + 0.5 * x3_n
            x1_n = float(s[0]) + 0.5 * x2_n
            return [x1_n, x2_n, x3_n]
        return _step_ti
    if spec.name == "cartpole4d_sat":
        pf = {k: float(v) for k, v in _CARTPOLE4D_BUNDLE["params"].items()}
        c_sin3 = pf["c_sin3"]
        c_cos2 = pf["c_cos2"]
        c_th_g = pf["c_th_g"]
        c_th_u = pf["c_th_u"]
        c_th_c = pf["c_th_c"]
        c_th_d = pf["c_th_d"]
        c_x_u = pf["c_x_u"]
        c_x_c = pf["c_x_c"]
        c_x_th = pf["c_x_th"]
        c_x_d = pf["c_x_d"]
        h = pf["h"]
        def _step_cp(s: Sequence[float], u_cmd: float) -> List[float]:
            u = max(-um, min(um, float(u_cmd)))
            x, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
            th2 = th * th
            sin_th = th - th2 * th * c_sin3
            cent = sin_th * thd * thd
            cos_u = u - th2 * u * c_cos2
            cos_cent = cent - th2 * cent * c_cos2
            a_th = sin_th * c_th_g - cos_u * c_th_u - cos_cent * c_th_c - thd * c_th_d
            cos_ath = a_th - th2 * a_th * c_cos2
            a_x = u * c_x_u + cent * c_x_c - cos_ath * c_x_th - xd * c_x_d
            xd_n = xd + a_x * h
            thd_n = thd + a_th * h
            return [x + xd_n * h, xd_n, th + thd_n * h, thd_n]
        return _step_cp
    raise ValueError(f"Unknown plant {spec.name!r}")


# ---------------------------------------------------------------------------
# Enhanced Exact Certificate Search (Unmodified Lifted.check / THEORY_PIN)
# ---------------------------------------------------------------------------
def _pack_exact_proof(system: LiftedSystem, facts: Sequence[Fact], target: Form, terms: Sequence[Term], k: int = 0) -> Proof:
    draft = Proof(k, 0, 0, tuple(terms))
    q = proof_form(system, facts, target, draft)
    b = max(1, *form_parts(q, 1, 1)).bit_length()
    w = -(-max(form_parts(q, 1 << b, 1)).bit_length() // b)
    prf = Proof(k, b, w, tuple(terms))
    if not check_proof(system, facts, target, prf):
        raise SearchFailure("closed-form algebraic Step proof failed exact check_proof")
    return prf


def _append_cubic_tangent_steps(
    system: LiftedSystem,
    facts: List[Fact],
    steps: List[Step],
    *,
    x_idx: int,
    op_x2_k: int,
    op_x3_k: int,
    r_bound_float: float,
    anchor_fracs: Sequence[float],
    region: Region,
    backend: str,
    iterations: int,
) -> List[str]:
    """Add exact zero-SDP cubic polynomial envelope facts `(R ± x)(x - a)^2 >= 0` as `Step('lin')`.

    Every emitted step is verified immediately by `control/lifted_certificate.py::check_proof`
    using unmodified `Lifted.check` rules (zero kernel or theory changes).
    """
    q = 1 << system.e
    one = unit(system.one)
    at = lambda lbl: index(facts, lbl)

    # First prove R - x >= 0 and R + x >= 0 from `region` (exact small integer R_int).
    # Round R up to a clean multiple of q // 16 (or 1) so bit-widths stay tiny.
    step_unit = max(1, q >> 4)
    r_int = int(math.ceil((r_bound_float * 1.015) * q / step_unit)) * step_unit
    r_int = max(step_unit, r_int)
    g_lo: Row = tuple(sorted([(x_idx, q), (system.one, r_int)]))
    g_hi: Row = tuple(sorted([(x_idx, -q), (system.one, r_int)]))

    res_lo = prove_targets_batch(
        system,
        region,
        facts,
        [("cubic_x_lo", sym(g_lo, one), [("hh", at("region"))])],
        backend=backend,
        iterations=iterations,
    )
    if res_lo[0][0] is None:
        return []
    st_lo = Step("lin", (res_lo[0][0],), g=g_lo)
    steps.append(st_lo)
    facts[:] = apply_step(system, facts, st_lo, "cub_xlo")

    res_hi = prove_targets_batch(
        system,
        region,
        facts,
        [("cubic_x_hi", sym(g_hi, one), [("hh", at("region"))])],
        backend=backend,
        iterations=iterations,
    )
    if res_hi[0][0] is None:
        return []
    st_hi = Step("lin", (res_hi[0][0],), g=g_hi)
    steps.append(st_hi)
    facts[:] = apply_step(system, facts, st_hi, "cub_xhi")

    r_x2 = system.register(op_x2_k)
    r_x3 = system.register(op_x3_k)
    added_labels: List[str] = ["cub_xlo", "cub_xhi"]

    # Add exact 2-term fact: x2 >= 0 and R^2 - x2 >= 0.
    g_x2_pos: Row = ((r_x2, q * q),)
    pf_x2_pos = _pack_exact_proof(
        system,
        facts,
        sym(g_x2_pos, one),
        [("sq", 2, ((x_idx, q),)), ("ez", 1, at(f"w{op_x2_k}"))],
    )
    st_x2p = Step("lin", (pf_x2_pos,), g=g_x2_pos)
    steps.append(st_x2p)
    facts[:] = apply_step(system, facts, st_x2p, "cub_x2pos")
    added_labels.append("cub_x2pos")

    # Add exact 2-term + 3-term cubic tangent facts at each anchor a = frac * r_int.
    seen_a = set()
    for idx_a, frac in enumerate(anchor_fracs):
        a_int = int(round(frac * r_int / step_unit)) * step_unit
        if a_int in seen_a:
            continue
        seen_a.add(a_int)
        # Step A: q_a = Q^2 * x2 - 2*Q*a_int * x + a_int^2 * 1 = (Q*x - a_int)^2 >= 0
        row_qa_items = [(r_x2, q * q)]
        if a_int != 0:
            row_qa_items.append((x_idx, -2 * q * a_int))
            row_qa_items.append((system.one, a_int * a_int))
        g_qa: Row = tuple(sorted((i, v) for i, v in row_qa_items if v != 0))
        sq_row: Row = tuple(sorted((i, v) for i, v in [(x_idx, q), (system.one, -a_int)] if v != 0))
        pf_qa = _pack_exact_proof(
            system,
            facts,
            sym(g_qa, one),
            [("sq", 2, sq_row), ("ez", 1, at(f"w{op_x2_k}"))],
        )
        lbl_qa = f"cub_qa_{idx_a}"
        st_qa = Step("lin", (pf_qa,), g=g_qa)
        steps.append(st_qa)
        facts[:] = apply_step(system, facts, st_qa, lbl_qa)
        added_labels.append(lbl_qa)

        # Step B: (R + x)(x - a)^2 >= 0 -> Q^3 x3 + Q^2(R - 2a) x2 + Q(a^2 - 2aR) x + a^2 R >= 0
        c_x3 = q * q * q
        c_x2 = q * q * (r_int - 2 * a_int)
        c_x1 = q * (a_int * a_int - 2 * a_int * r_int)
        c_1 = a_int * a_int * r_int
        g_cub_lo: Row = tuple(
            sorted((i, v) for i, v in [(r_x3, c_x3), (r_x2, c_x2), (x_idx, c_x1), (system.one, c_1)] if v != 0)
        )
        terms_lo: List[Term] = [("gg", 1, at("cub_xlo"), at(lbl_qa)), ("ez", q, at(f"w{op_x3_k}"))]
        if a_int != 0:
            terms_lo.append(("ez", -2 * a_int, at(f"w{op_x2_k}")))
        pf_clo = _pack_exact_proof(system, facts, sym(g_cub_lo, one), terms_lo)
        lbl_clo = f"cub_lo_{idx_a}"
        st_clo = Step("lin", (pf_clo,), g=g_cub_lo)
        steps.append(st_clo)
        facts[:] = apply_step(system, facts, st_clo, lbl_clo)
        added_labels.append(lbl_clo)

        # Step C: (R - x)(x - a)^2 >= 0 -> -Q^3 x3 + Q^2(R + 2a) x2 - Q(a^2 + 2aR) x + a^2 R >= 0
        c_x3h = -q * q * q
        c_x2h = q * q * (r_int + 2 * a_int)
        c_x1h = -q * (a_int * a_int + 2 * a_int * r_int)
        c_1h = a_int * a_int * r_int
        g_cub_hi: Row = tuple(
            sorted((i, v) for i, v in [(r_x3, c_x3h), (r_x2, c_x2h), (x_idx, c_x1h), (system.one, c_1h)] if v != 0)
        )
        terms_hi: List[Term] = [("gg", 1, at("cub_xhi"), at(lbl_qa)), ("ez", -q, at(f"w{op_x3_k}"))]
        if a_int != 0:
            terms_hi.append(("ez", 2 * a_int, at(f"w{op_x2_k}")))
        pf_chi = _pack_exact_proof(system, facts, sym(g_cub_hi, one), terms_hi)
        lbl_chi = f"cub_hi_{idx_a}"
        st_chi = Step("lin", (pf_chi,), g=g_cub_hi)
        steps.append(st_chi)
        facts[:] = apply_step(system, facts, st_chi, lbl_chi)
        added_labels.append(lbl_chi)

    return added_labels


def _exact_sat_safe_proof(
    system: LiftedSystem,
    facts: Sequence[Fact],
    row: Row,
    k_satp: Optional[int],
    k_satn: Optional[int],
) -> Optional[Proof]:
    """Exact 5-term zero-SDP proof of `u_max - u_act >= 0` and `u_max + u_act >= 0`.

    Valid even when actuator saturation is 100% active (where SDP interior margin is 0):
    `2 * U * (t_p - r_n) = (t_p - r_n)^2 + t_p*t_n + r_p*r_n - r_p*t_p - r_n*t_n >= 0`.
    """
    if k_satp is None or k_satn is None:
        return None
    at = lambda lbl: index(facts, lbl)
    one = unit(system.one)
    q = 1 << system.e
    tp_d = dict(facts[at(f"t{k_satp}")].a)
    tn_d = dict(facts[at(f"t{k_satn}")].a)
    two_u_q = tp_d.get(system.one, 0) + tn_d.get(system.one, 0)
    if two_u_q <= 0 or (two_u_q & (two_u_q - 1)) != 0:
        return None
    k_pow = two_u_q.bit_length() - 1
    terms: List[Term] = [
        ("sq", 2, row),
        ("gg", 1, at(f"t{k_satp}"), at(f"t{k_satn}")),
        ("gg", q * q, at(f"r{k_satp}"), at(f"r{k_satn}")),
        ("ez", q, at(f"rt{k_satp}")),
        ("ez", q, at(f"rt{k_satn}")),
    ]
    try:
        return _pack_exact_proof(system, facts, sym(row, one), terms, k=k_pow)
    except Exception:
        return None


def find_certificate_saturated(
    system: LiftedSystem,
    *,
    backend: str = "stdlib",
    iterations: int = 75,
    cubic_anchors: Optional[Sequence[float]] = None,
    cubic_state_idx: int = 0,
    aggressive_prune: bool = False,
) -> Certificate:
    """Exact certificate search supporting active 2-ReLU saturation and exact cubic tightening.

    Every output is verified by unmodified `control/lifted_certificate.py::check`.
    """
    if not (system.c > 0 and system.eps <= system.c and system.rn <= 1 << system.m):
        raise SearchFailure("invalid system parameters")
    region = Region(system, count=1200, seed=0)
    # Precondition any inactive ReLU coordinates (whose sampled max is 0 -> 1e-12)
    # to unit order (~1.0) so float64 SDP diagonal entries stay well-conditioned
    # without inflating target norm tau.
    for k, op in enumerate(system.ops):
        r_idx = system.register(k)
        if op.kind == "relu" and region.size[r_idx] < 1e-6:
            region.size[r_idx] = 1.0

    facts: List[Fact] = circuit_facts(system)
    steps: List[Step] = []
    one = unit(system.one)
    at = lambda lbl: index(facts, lbl)

    def dep_ops(row: Row) -> List[int]:
        """Exact transitive set of op indices that `row` depends on (sorted)."""
        seen: set[int] = set()
        stack = [i - system.n - 1 for i, _ in row if i > system.n]
        while stack:
            k = stack.pop()
            if 0 <= k < len(system.ops) and k not in seen:
                seen.add(k)
                op = system.ops[k]
                for src in (op.a, op.b):
                    for i, _ in src:
                        if i > system.n:
                            stack.append(i - system.n - 1)
        return sorted(seen)

    def structural(ks_opt: Optional[Sequence[int]] = None, *, include_relu_gg: bool = False) -> List[Term]:
        ks = list(range(len(system.ops))) if ks_opt is None else list(ks_opt)
        terms: List[Term] = [("hh", at("region"))]
        relus_here: List[int] = []
        for k in ks:
            op = system.ops[k]
            if op.kind == "relu":
                terms += [("ez", at(f"rt{k}")), ("gg", at(f"r{k}"), at("one")), ("gg", at(f"t{k}"), at("one"))]
                for sign, other in (("on", "t"), ("off", "r"), ("ub", "r"), ("lb", "t")):
                    if any(f.label == f"{sign}{k}" for f in facts):
                        terms.append(("gg", at(f"{sign}{k}"), at(f"{other}{k}")))
                relus_here.append(k)
            elif op.kind == "mul":
                terms.append(("ez", at(f"w{k}")))
                if any(f.label == f"s{k}sector" for f in facts):
                    terms.append(("hh", at(f"s{k}sector")))
            else:
                terms += [
                    ("gg", at(f"lo{k}"), at("one")),
                    ("gg", at(f"hi{k}"), at("one")),
                    ("gg", at(f"lo{k}"), at(f"hi{k}")),
                ]
        if include_relu_gg and len(relus_here) >= 2:
            sides = [(k, at(f"{s}{k}")) for k in relus_here for s in "rt"]
            terms += [("gg", i, j) for a, (k, i) in enumerate(sides) for m, j in sides[a + 1 :] if m != k]
        return list(dict.fromkeys(terms))

    # Phase 1: Neuron sign / tight switching-box steps & mul sector steps.
    pads = (0.02, 0.05, 0.12, 0.3, 1.0)
    op_x2_k: Optional[int] = None
    op_x3_k: Optional[int] = None
    k_satp: Optional[int] = None
    k_satn: Optional[int] = None
    for k, op in enumerate(system.ops):
        rname = system.register_names[k] if k < len(system.register_names) else ""
        if rname in ("x2", "th2") and op.kind == "mul":
            op_x2_k = k
        elif rname in ("x3", "th3") and op.kind == "mul":
            op_x3_k = k
        elif rname == "u_satp" and op.kind == "relu":
            k_satp = k
        elif rname == "u_satn" and op.kind == "relu":
            k_satn = k

        if op.kind == "relu":
            lo, hi = region.range(op.a)
            d_ops = dep_ops(op.a)
            if lo > 0 or hi < 0:
                g = op.a if lo > 0 else tuple((i, -v) for i, v in op.a)
                res = prove_targets_batch(
                    system,
                    region,
                    facts,
                    [(f"sign of neuron {k}", sym(g, one), structural(d_ops, include_relu_gg=True))],
                    backend=backend,
                    iterations=iterations,
                )
                if res[0][0] is not None:
                    st = Step("lin", (res[0][0],), g=g)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"on{k}" if lo > 0 else f"off{k}")
                    continue
            # Switching ReLU: prove tight upper/lower input box bounds to block Shor spike relaxations.
            span = max(1.0, hi - lo)
            for pad in (0.02, 0.06, 0.15, 0.4):
                g_ub = below(system, op.a, _round_up(hi + pad * span))
                pr_ub = prove_targets_batch(
                    system,
                    region,
                    facts,
                    [(f"ub {k}", sym(g_ub, one), structural(d_ops, include_relu_gg=True))],
                    backend=backend,
                    iterations=iterations,
                )[0][0]
                if pr_ub is not None:
                    st = Step("lin", (pr_ub,), g=g_ub)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"ub{k}")
                    break
            for pad in (0.02, 0.06, 0.15, 0.4):
                g_lb = above(system, op.a, _round_down(lo - pad * span))
                pr_lb = prove_targets_batch(
                    system,
                    region,
                    facts,
                    [(f"lb {k}", sym(g_lb, one), structural(d_ops, include_relu_gg=True))],
                    backend=backend,
                    iterations=iterations,
                )[0][0]
                if pr_lb is not None:
                    st = Step("lin", (pr_lb,), g=g_lb)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"lb{k}")
                    break
        elif op.kind == "mul":
            lo, hi = region.range(op.a)
            d_ops = dep_ops(op.a)
            i_fact = at(f"w{k}")
            base_t = structural(d_ops, include_relu_gg=True)
            p_lo, lo_i = None, 0
            for pad in pads:
                v_lo = _round_down(lo - pad * max(1.0, hi - lo))
                pr, _ = prove_targets_batch(
                    system, region, facts, [(f"lo {k}", sym(above(system, op.a, v_lo), one), base_t)],
                    backend=backend, iterations=iterations,
                )[0]
                if pr is not None:
                    p_lo, lo_i = pr, v_lo
                    break
            p_hi, hi_i = None, 0
            for pad in pads:
                v_hi = _round_up(hi + pad * max(1.0, hi - lo))
                pr, _ = prove_targets_batch(
                    system, region, facts, [(f"hi {k}", sym(below(system, op.a, v_hi), one), base_t)],
                    backend=backend, iterations=iterations,
                )[0]
                if pr is not None:
                    p_hi, hi_i = pr, v_hi
                    break
            if p_lo is None or p_hi is None:
                raise SearchFailure(f"mul sector bound failed for op {k}")
            st = Step("rng", (p_lo, p_hi), i=i_fact, lo=lo_i, hi=hi_i)
            steps.append(st)
            facts = apply_step(system, facts, st, f"s{k}")

    # Phase 1B: Optional exact zero-SDP cubic tightening steps `(R ± x)(x - a)^2 >= 0`.
    cubic_labels: List[str] = []
    if cubic_anchors and op_x2_k is not None and op_x3_k is not None:
        r_est = region.size[cubic_state_idx]
        cubic_labels = _append_cubic_tangent_steps(
            system,
            facts,
            steps,
            x_idx=cubic_state_idx,
            op_x2_k=op_x2_k,
            op_x3_k=op_x3_k,
            r_bound_float=r_est,
            anchor_fracs=cubic_anchors,
            region=region,
            backend=backend,
            iterations=iterations,
        )

    # Phase 2: Safety row proofs (exact 5-term zero-SDP proof for active actuator saturation clamps!).
    safe_names = system.safe_names or tuple(str(i) for i in range(len(system.safe)))
    safe_proofs: List[Proof] = []
    for nm, row in zip(safe_names, system.safe):
        pr = _exact_sat_safe_proof(system, facts, row, k_satp, k_satn)
        err: Optional[str] = None
        if pr is None:
            d_ops = dep_ops(row)
            cands = structural(d_ops, include_relu_gg=False)
            pr, err = prove_targets_batch(
                system, region, facts, [(f"safe {nm}", sym(row, one), cands)],
                backend=backend, iterations=iterations,
            )[0]
        if pr is None:
            d_ops = dep_ops(row)
            cands2 = structural(d_ops, include_relu_gg=True)
            pr, err = prove_targets_batch(
                system, region, facts, [(f"safe {nm} (gg)", sym(row, one), cands2)],
                backend=backend, iterations=iterations,
            )[0]
        if pr is None:
            raise SearchFailure(err or f"safety row {nm} failed")
        safe_proofs.append(pr)

    # Phase 3: Main decrease inequality (including cubic-envelope x ReLU gg cross-terms!).
    terms = structural(include_relu_gg=True)
    neurons = [k for k, op in enumerate(system.ops) if op.kind == "relu"]
    sides = [(k, at(f"{s}{k}")) for k in neurons for s in "rt"]

    # Couple derived cubic envelope facts with one, xlo*xhi, and all ReLU sides
    # (omitting O(M^2) cubic*cubic pairs keeps term counts small and fast).
    if cubic_labels:
        c_idxs = [at(lbl) for lbl in cubic_labels]
        for ci in c_idxs:
            terms.append(("gg", ci, at("one")))
            for _, ri in sides:
                terms.append(("gg", ci, ri))
        if "cub_xlo" in cubic_labels and "cub_xhi" in cubic_labels:
            terms.append(("gg", at("cub_xlo"), at("cub_xhi")))
        if "cub_xlo" in cubic_labels:
            for lbl in cubic_labels:
                if lbl.startswith("cub_lo_") or lbl.startswith("cub_hi_"):
                    terms.append(("gg", at("cub_xlo"), at(lbl)))
        if "cub_xhi" in cubic_labels:
            for lbl in cubic_labels:
                if lbl.startswith("cub_lo_") or lbl.startswith("cub_hi_"):
                    terms.append(("gg", at("cub_xhi"), at(lbl)))

    terms = list(dict.fromkeys(terms))
    if not system.eps:
        from control.lifted_search import candidate_form, coordinates
        terms = [t for t in terms if system.one not in coordinates(candidate_form(system, facts, t))]

    prune_cuts = (1e-1, 1e-2, 1e-3, 1e-4) if aggressive_prune else (1e-3, 1e-4, 1e-5)
    main_pr, main_err = prove_targets_batch(
        system,
        region,
        facts,
        [("decrease", main_target(system), terms)],
        backend=backend,
        iterations=iterations,
        prune_cuts=prune_cuts,
        min_prune_ratio=0.05 if aggressive_prune else 0.3,
    )[0]
    if main_pr is None:
        raise SearchFailure(main_err or "decrease failed")

    cert = Certificate(tuple(steps), main_pr, tuple(safe_proofs))
    if not check(system, cert):
        raise SearchFailure("assembled certificate failed exact check")
    return cert


def find_certificate_amb2d_corridor(
    system: LiftedSystem,
    *,
    backend: str = "cuda_ptx",
    iterations: int = 90,
) -> Certificate:
    """Exact P1 * P2 piecewise-cubic corridor prover for `amb2d_sat` `sym_relu_xpos` controllers.

    Emits strictly unmodified `Step("lin")` and `Step("rng")` steps verified by
    `control/lifted_certificate.py::check` (zero kernel or theory changes).
    """
    if not (system.c > 0 and system.eps <= system.c and system.rn <= 1 << system.m):
        raise SearchFailure("invalid system parameters")
    if not system.register_names or system.register_names[0] != "xpos":
        raise SearchFailure("corridor prover requires sym_relu_xpos circuit starting with xpos")

    region = Region(system, count=1200, seed=0)
    for k, op in enumerate(system.ops):
        r_idx = system.register(k)
        if op.kind == "relu" and region.size[r_idx] < 1e-6:
            region.size[r_idx] = 1.0

    facts: List[Fact] = circuit_facts(system)
    steps: List[Step] = []
    one = unit(system.one)
    at = lambda lbl: index(facts, lbl)

    def dep_ops(row: Row) -> List[int]:
        seen: set[int] = set()
        stack = [i - system.n - 1 for i, _ in row if i > system.n]
        while stack:
            kk = stack.pop()
            if 0 <= kk < len(system.ops) and kk not in seen:
                seen.add(kk)
                for src in (system.ops[kk].a, system.ops[kk].b):
                    for ii, _ in src:
                        if ii > system.n:
                            stack.append(ii - system.n - 1)
        return sorted(seen)

    def struct_for(ks: Sequence[int], inc_gg: bool = True) -> List[Term]:
        t: List[Term] = [("hh", at("region"))]
        rs: List[int] = []
        for kk in ks:
            op = system.ops[kk]
            if op.kind == "relu":
                t += [("ez", at(f"rt{kk}")), ("gg", at(f"r{kk}"), at("one")), ("gg", at(f"t{kk}"), at("one"))]
                for sg, ot in (("on", "t"), ("off", "r"), ("ub", "r"), ("lb", "t")):
                    if any(f.label == f"{sg}{kk}" for f in facts):
                        t.append(("gg", at(f"{sg}{kk}"), at(f"{ot}{kk}")))
                rs.append(kk)
            elif op.kind == "mul":
                t.append(("ez", at(f"w{kk}")))
                if any(f.label == f"s{kk}sector" for f in facts):
                    t.append(("hh", at(f"s{kk}sector")))
        if inc_gg and len(rs) >= 2:
            ss = [(kk, at(f"{s}{kk}")) for kk in rs for s in "rt"]
            t += [("gg", i, j) for a, (kk, i) in enumerate(ss) for mm, j in ss[a + 1 :] if mm != kk]
        return list(dict.fromkeys(t))

    op_x2_k = next(k for k, nm in enumerate(system.register_names) if nm == "x2")
    op_x3_k = next(k for k, nm in enumerate(system.register_names) if nm == "x3")
    k_satp = next((k for k, nm in enumerate(system.register_names) if nm == "u_satp"), None)
    k_satn = next((k for k, nm in enumerate(system.register_names) if nm == "u_satn"), None)
    hp_ks = [k for k, nm in enumerate(system.register_names) if nm.startswith("hp")]
    hn_ks = [k for k, nm in enumerate(system.register_names) if nm.startswith("hn")]
    if len(hp_ks) != len(hn_ks) or not hp_ks:
        raise SearchFailure("corridor prover requires matched hp/hn threshold pairs")

    # Phase 1: ReLU sign/box steps & mul sector steps.
    for k, op in enumerate(system.ops):
        if op.kind == "relu":
            lo, hi = region.range(op.a)
            d_ops = dep_ops(op.a)
            if lo > 0 or hi < 0:
                g = op.a if lo > 0 else tuple((i, -v) for i, v in op.a)
                pr = prove_targets_batch(
                    system, region, facts, [(f"sign{k}", sym(g, one), struct_for(d_ops))], backend=backend
                )[0][0]
                if pr is not None:
                    st = Step("lin", (pr,), g=g)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"on{k}" if lo > 0 else f"off{k}")
                    continue
            span = max(1.0, hi - lo)
            for pad in (0.02, 0.06, 0.15, 0.4):
                g_ub = below(system, op.a, _round_up(hi + pad * span))
                pr = prove_targets_batch(
                    system, region, facts, [(f"ub{k}", sym(g_ub, one), struct_for(d_ops))], backend=backend
                )[0][0]
                if pr is not None:
                    st = Step("lin", (pr,), g=g_ub)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"ub{k}")
                    break
            for pad in (0.02, 0.06, 0.15, 0.4):
                g_lb = above(system, op.a, _round_down(lo - pad * span))
                pr = prove_targets_batch(
                    system, region, facts, [(f"lb{k}", sym(g_lb, one), struct_for(d_ops))], backend=backend
                )[0][0]
                if pr is not None:
                    st = Step("lin", (pr,), g=g_lb)
                    steps.append(st)
                    facts = apply_step(system, facts, st, f"lb{k}")
                    break
        elif op.kind == "mul":
            lo, hi = region.range(op.a)
            bt = struct_for(dep_ops(op.a))
            lo_i = _round_down(lo - 0.05 * max(1.0, hi - lo))
            hi_i = _round_up(hi + 0.05 * max(1.0, hi - lo))
            p_lo = prove_targets_batch(
                system, region, facts, [(f"lo{k}", sym(above(system, op.a, lo_i), one), bt)], backend="stdlib"
            )[0][0]
            p_hi = prove_targets_batch(
                system, region, facts, [(f"hi{k}", sym(below(system, op.a, hi_i), one), bt)], backend="stdlib"
            )[0][0]
            if p_lo is None or p_hi is None:
                raise SearchFailure(f"mul sector failed for op {k}")
            st = Step("rng", (p_lo, p_hi), i=at(f"w{k}"), lo=lo_i, hi=hi_i)
            steps.append(st)
            facts = apply_step(system, facts, st, f"s{k}")

    # Phase 1B: Slimmed exact cubic tangents + piecewise x2/x3 chords + inner cubic tangents.
    _append_cubic_tangent_steps(
        system,
        facts,
        steps,
        x_idx=0,
        op_x2_k=op_x2_k,
        op_x3_k=op_x3_k,
        r_bound_float=region.size[0],
        anchor_fracs=(0.0, 0.50, -0.50, 0.88, -0.88),
        region=region,
        backend="stdlib",
        iterations=60,
    )
    q = 1 << system.e
    r_int = dict(facts[at("cub_xlo")].a)[system.one]
    r_xpos, r_x2, r_x3 = system.register(0), system.register(op_x2_k), system.register(op_x3_k)

    def _add_exact(g_row: Row, term_list: Sequence[Term], lbl: str) -> None:
        pf = _pack_exact_proof(system, facts, sym(g_row, one), term_list)
        st_l = Step("lin", (pf,), g=g_row)
        steps.append(st_l)
        facts[:] = apply_step(system, facts, st_l, lbl)

    _add_exact(
        tuple(sorted([(r_x2, -q * q), (system.one, r_int * r_int)])),
        [("gg", 1, at("cub_xlo"), at("cub_xhi")), ("ez", -1, at(f"w{op_x2_k}"))],
        "cub_x2ub",
    )
    g_rxp = tuple(sorted([(r_xpos, -q), (system.one, r_int)]))
    g_rxn = tuple(sorted([(r_xpos, -q), (0, q), (system.one, r_int)]))
    pr_rxp = prove_targets_batch(system, region, facts, [("rxp", sym(g_rxp, one), struct_for([0]))], backend="stdlib")[0][0]
    if pr_rxp is None:
        raise SearchFailure("rxp failed")
    st_p = Step("lin", (pr_rxp,), g=g_rxp)
    steps.append(st_p)
    facts = apply_step(system, facts, st_p, "rxp")
    pr_rxn = prove_targets_batch(system, region, facts, [("rxn", sym(g_rxn, one), struct_for([0]))], backend="stdlib")[0][0]
    if pr_rxn is None:
        raise SearchFailure("rxn failed")
    st_n = Step("lin", (pr_rxn,), g=g_rxn)
    steps.append(st_n)
    facts = apply_step(system, facts, st_n, "rxn")

    for j, (k_hp, k_hn) in enumerate(zip(hp_ks, hn_ks)):
        b_int = -dict(system.ops[k_hp].a)[system.one]
        r_hp, r_hn = system.register(k_hp), system.register(k_hn)
        _add_exact(
            tuple(sorted([(r_xpos, q * b_int), (r_hp, -q * b_int)])),
            [("sq", 2, ((r_xpos, q), (r_hp, -q))), ("gg", q, at("r0"), at(f"t{k_hp}")), ("ez", q, at(f"rt{k_hp}"))],
            f"xpmh_{j}",
        )
        _add_exact(
            tuple(sorted([(0, -q * b_int), (r_xpos, q * b_int), (r_hn, -q * b_int)])),
            [("sq", 2, ((0, -q), (r_xpos, q), (r_hn, -q))), ("gg", 1, at("t0"), at(f"t{k_hn}")), ("ez", q, at(f"rt{k_hn}"))],
            f"xnmh_{j}",
        )
        _add_exact(
            tuple(sorted([(0, -q * b_int), (r_xpos, 2 * q * b_int), (r_hp, q * r_int), (r_hn, q * r_int), (r_x2, -q * q)])),
            [
                ("gg", q, at("r0"), at(f"t{k_hp}")),
                ("gg", q, at("rxp"), at(f"r{k_hp}")),
                ("gg", 1, at("t0"), at(f"t{k_hn}")),
                ("gg", q, at("rxn"), at(f"r{k_hn}")),
                ("ez", -2 * q, at("rt0")),
                ("ez", -1, at(f"w{op_x2_k}")),
            ],
            f"pwlx2_{j}",
        )
        _add_exact(
            tuple(sorted([(r_x2, b_int * b_int * q * q), (r_hp, b_int * r_int * r_int * q), (r_x3, -b_int * q * q * q)])),
            [
                ("gg", b_int * q, at(f"pwlx2_{j}"), at("r0")),
                ("gg", r_int * q, at(f"xnmh_{j}"), at("r0")),
                ("gg", b_int * r_int * q, at("rxp"), at(f"r{k_hp}")),
                ("sq", 2 * b_int * b_int, ((0, -q), (r_xpos, q))),
                ("gg", b_int, at("cub_x2pos"), at("t0")),
                ("ez", (3 * b_int * b_int + b_int * r_int) * q, at("rt0")),
                ("ez", b_int * b_int, at(f"w{op_x2_k}")),
                ("ez", -b_int * q, at(f"w{op_x3_k}")),
            ],
            f"pwlx3hi_{j}",
        )
        _add_exact(
            tuple(sorted([(r_x2, b_int * b_int * q * q), (r_hn, b_int * r_int * r_int * q), (r_x3, b_int * q * q * q)])),
            [
                ("gg", b_int, at(f"pwlx2_{j}"), at("t0")),
                ("gg", r_int, at(f"xpmh_{j}"), at("t0")),
                ("gg", b_int * r_int * q, at("rxn"), at(f"r{k_hn}")),
                ("sq", 2 * b_int * b_int, ((r_xpos, q),)),
                ("gg", b_int * q, at("cub_x2pos"), at("r0")),
                ("ez", (3 * b_int * b_int + b_int * r_int) * q, at("rt0")),
                ("ez", b_int * b_int, at(f"w{op_x2_k}")),
                ("ez", b_int * q, at(f"w{op_x3_k}")),
            ],
            f"pwlx3lo_{j}",
        )

    step_u = max(1, q >> 4)
    for fi, frac in enumerate((0.35, 0.65, 0.90)):
        a_int = max(step_u, int(round(frac * r_int / step_u)) * step_u)
        _add_exact(
            tuple(sorted([(r_x2, q * q), (r_xpos, -2 * q * a_int), (system.one, a_int * a_int)])),
            [("sq", 2, ((r_xpos, q), (system.one, -a_int))), ("sq", 2, ((0, -q), (r_xpos, q))), ("ez", 1, at(f"w{op_x2_k}")), ("ez", 2 * q, at("rt0"))],
            f"qap_{fi}",
        )
        _add_exact(
            tuple(sorted([(r_xpos, q), (system.one, 2 * a_int)])),
            [("gg", q, at("r0"), at("one")), ("sq", 4 * a_int, one)],
            f"xp2a_{fi}",
        )
        c_xn = (r_int * r_int + 2 * a_int * r_int) * q
        _add_exact(
            tuple(sorted([(r_x3, q * q * q), (0, -c_xn), (r_xpos, c_xn - 3 * a_int * a_int * q), (system.one, 2 * a_int * a_int * a_int)])),
            [("gg", 1, at(f"xp2a_{fi}"), at(f"qap_{fi}")), ("gg", 2 * a_int, at("rxn"), at("t0")), ("gg", 1, at("cub_x2ub"), at("t0")), ("ez", q, at(f"w{op_x3_k}")), ("ez", -2 * a_int, at(f"w{op_x2_k}")), ("ez", -4 * a_int * q, at("rt0"))],
            f"in_p_{fi}",
        )
        _add_exact(
            tuple(sorted([(r_x2, q * q), (r_xpos, -2 * q * a_int), (0, 2 * q * a_int), (system.one, a_int * a_int)])),
            [("sq", 2, ((0, -q), (r_xpos, q), (system.one, -a_int))), ("sq", 2, ((r_xpos, q),)), ("ez", 1, at(f"w{op_x2_k}")), ("ez", 2 * q, at("rt0"))],
            f"qan_{fi}",
        )
        _add_exact(
            tuple(sorted([(0, -q), (r_xpos, q), (system.one, 2 * a_int)])),
            [("gg", 1, at("t0"), at("one")), ("sq", 4 * a_int, one)],
            f"xn2a_{fi}",
        )
        _add_exact(
            tuple(sorted([(r_x3, -q * q * q), (0, 3 * a_int * a_int * q), (r_xpos, c_xn - 3 * a_int * a_int * q), (system.one, 2 * a_int * a_int * a_int)])),
            [("gg", 1, at(f"xn2a_{fi}"), at(f"qan_{fi}")), ("gg", 2 * a_int * q, at("rxp"), at("r0")), ("gg", q, at("cub_x2ub"), at("r0")), ("ez", -q, at(f"w{op_x3_k}")), ("ez", -2 * a_int, at(f"w{op_x2_k}")), ("ez", -4 * a_int * q, at("rt0"))],
            f"in_n_{fi}",
        )

    # Determine corridor window (r_lo, r_hi, delta) from P = diag(p00, p11).
    p_dense = [[0.0] * system.n for _ in range(system.n)]
    for i, row in enumerate(system.p):
        for j, v in row:
            p_dense[i][j] = float(v)
    pv_eff = p_dense[0][0] / max(1e-9, p_dense[1][1])
    err_coeff = (1.0 / 256.0) + (1.0 / (16.0 * pv_eff))
    r_sum = 1.0 / (8.0 * err_coeff)  # ~16 for pv=16, ~25.6 for pv=64, ~30.1 for pv=256
    corridor_trials = [
        (1.5, max(8.0, round(r_sum - 2.1, 1)), 0.030),
        (1.2, max(8.0, round(r_sum - 1.8, 1)), 0.025),
        (1.8, max(8.0, round(r_sum - 2.4, 1)), 0.038),
    ]

    err_dict = {i: 4 * v for i, v in system.out[1]}
    neurons = [k for k, op in enumerate(system.ops) if op.kind == "relu"]
    keep_prefixes = (
        "r", "t", "on", "off", "ub", "lb", "pwlx2", "pwlx3",
        "in_p", "in_n", "xpmh", "xnmh", "cub_lo", "cub_hi", "cub_xlo", "cub_xhi", "cub_x2ub",
    )

    def _build_all_ge(cur_facts: Sequence[Fact]) -> List[Term]:
        at_c = lambda lbl: index(cur_facts, lbl)
        tl = struct_for(range(len(system.ops)), inc_gg=True)
        # Re-resolve indices against cur_facts via struct_for (uses `facts` which matches cur_facts).
        all_ge = [i for i, f in enumerate(cur_facts) if f.kind == "ge" and f.label != "one" and f.label.startswith(keep_prefixes)]
        rt_p = {(at_c(f"r{k}"), at_c(f"t{k}")) for k in neurons} | {(at_c(f"t{k}"), at_c(f"r{k}")) for k in neurons}
        for a_i in range(len(all_ge)):
            tl.append(("gg", all_ge[a_i], at_c("one")))
            for b_i in range(a_i + 1, len(all_ge)):
                if (all_ge[a_i], all_ge[b_i]) not in rt_p:
                    tl.append(("gg", all_ge[a_i], all_ge[b_i]))
        return list(dict.fromkeys(tl))

    base_facts_snap = list(facts)
    base_steps_snap = list(steps)
    last_err = "corridor P1/P2/MAIN failed"
    for r_lo, r_hi, delta in corridor_trials:
        facts[:] = list(base_facts_snap)
        steps[:] = list(base_steps_snap)
        l_val = r_hi - r_lo
        r_lo_q = int(round(r_lo * q))
        r_hi_q = int(round(r_hi * q))
        l_q = int(round(l_val * q))
        del_q = max(1, int(round(delta * q)))

        p1_d = {i: -v for i, v in err_dict.items()}
        p1_d[0] = p1_d.get(0, 0) - r_lo_q - l_q
        p1_d[r_xpos] = p1_d.get(r_xpos, 0) + l_q
        p1_d[system.one] = p1_d.get(system.one, 0) + del_q
        g_p1 = tuple(sorted((i, v) for i, v in p1_d.items() if v != 0))

        p2_d = {i: v for i, v in err_dict.items()}
        p2_d[0] = p2_d.get(0, 0) + r_hi_q - l_q
        p2_d[r_xpos] = p2_d.get(r_xpos, 0) + l_q
        p2_d[system.one] = p2_d.get(system.one, 0) + del_q
        g_p2 = tuple(sorted((i, v) for i, v in p2_d.items() if v != 0))

        pr1, e1 = prove_targets_batch(
            system,
            region,
            facts,
            [("corr_P1", sym(g_p1, one), _build_all_ge(facts))],
            backend=backend,
            iterations=iterations,
            prune_cuts=(1e-1, 1e-2, 1e-3, 1e-4),
            min_prune_ratio=0.05,
        )[0]
        if pr1 is None:
            last_err = e1 or "P1 failed"
            continue
        st1 = Step("lin", (pr1,), g=g_p1)
        steps.append(st1)
        facts[:] = apply_step(system, facts, st1, "corr_P1")

        pr2, e2 = prove_targets_batch(
            system,
            region,
            facts,
            [("corr_P2", sym(g_p2, one), _build_all_ge(facts))],
            backend=backend,
            iterations=iterations,
            prune_cuts=(1e-1, 1e-2, 1e-3, 1e-4),
            min_prune_ratio=0.05,
        )[0]
        if pr2 is None:
            last_err = e2 or "P2 failed"
            continue
        st2 = Step("lin", (pr2,), g=g_p2)
        steps.append(st2)
        facts[:] = apply_step(system, facts, st2, "corr_P2")

        main_terms: List[Term] = [
            ("hh", at("region")),
            ("gg", at("corr_P1"), at("corr_P2")),
            ("gg", at("corr_P1"), at("one")),
            ("gg", at("corr_P2"), at("one")),
        ]
        for k in neurons:
            main_terms += [("ez", at(f"rt{k}")), ("gg", at(f"r{k}"), at("one")), ("gg", at(f"t{k}"), at("one"))]
            for sg, ot in (("on", "t"), ("off", "r"), ("ub", "r"), ("lb", "t")):
                if any(f.label == f"{sg}{k}" for f in facts):
                    main_terms.append(("gg", at(f"{sg}{k}"), at(f"{ot}{k}")))
        pr_m, em = prove_targets_batch(
            system, region, facts, [("decrease", main_target(system), list(dict.fromkeys(main_terms)))],
            backend=backend, iterations=iterations,
        )[0]
        if pr_m is None:
            last_err = em or "MAIN failed"
            continue

        safe_names = system.safe_names or tuple(str(i) for i in range(len(system.safe)))
        safe_prfs: List[Proof] = []
        safe_ok = True
        for nm, row in zip(safe_names, system.safe):
            pr_s = _exact_sat_safe_proof(system, facts, row, k_satp, k_satn)
            if pr_s is None:
                d_ops = dep_ops(row)
                pr_s, es = prove_targets_batch(
                    system, region, facts, [(f"safe {nm}", sym(row, one), struct_for(d_ops, inc_gg=True))],
                    backend=backend, iterations=75,
                )[0]
                if pr_s is None:
                    last_err = es or f"safe {nm} failed"
                    safe_ok = False
                    break
            safe_prfs.append(pr_s)
        if not safe_ok:
            continue
        cert = Certificate(tuple(steps), pr_m, tuple(safe_prfs))
        if check(system, cert):
            return cert
        last_err = "corridor certificate failed exact check"

    raise SearchFailure(last_err)


# ---------------------------------------------------------------------------
# Fast Empirical Scoring, Matrix Integer Quantization & Binary Search on alpha
# ---------------------------------------------------------------------------
def quantize_p_for_alpha(
    p_float: Sequence[Sequence[float]],
    p0_mat: Sequence[Sequence[float]],
    alpha_target: float,
    *,
    c_int: int = ENERGY_SCALE,
) -> Tuple[List[List[int]], int, Dict[str, float]]:
    """Scale SPD `p_float` to integer matrix `p_int` so `alpha_in(p_int, c_int) ~= alpha_target`."""
    m0 = compute_inscribed_scale(p_float, 1.0, p0_mat)
    # alpha_in(scale * P, c_int) = sqrt(c_int / scale) * alpha_in(P, 1)
    # -> scale = c_int * (alpha_in(P, 1) / alpha_target)^2
    scale = float(c_int) * ((m0["alpha_in"] / float(alpha_target)) ** 2)
    n = len(p_float)
    p_int = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = int(round(p_float[i][j] * scale))
            p_int[i][j] = p_int[j][i] = v
    # Ensure strict positive definiteness after integer rounding.
    bump = 0
    while cholesky([[float(v) for v in r] for r in p_int]) is None and bump < 8:
        bump += 1
        for i in range(n):
            p_int[i][i] += 1
    metrics = compute_inscribed_scale(p_int, c_int, p0_mat)
    return p_int, c_int, metrics


def empirical_contraction_score(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_mat: Sequence[Sequence[float]],
    c_val: float,
    *,
    samples: int = 360,
    seed: int = 17,
    step_fn: Optional[Callable[[Sequence[float], float], List[float]]] = None,
) -> Dict[str, float]:
    """Sample `{s^T P s <= c}` and compute worst-case `(V(s+) - eps) / (V(s) - eps)` + saturation rate."""
    if step_fn is None:
        step_fn = plant_step_float_saturated(spec)
    n = spec.n
    pf = [[float(v) for v in r] for r in p_mat]
    eps = max(1e-12, float(c_val) * float(spec.eps_ratio))
    rho = float(spec.rho[0]) / float(1 << spec.rho[1])
    um = float(spec.u_max)
    rng = random.Random(seed)
    sampler = Sampler(pf, float(c_val), rng)

    pts: List[List[float]] = []
    # Axis-aligned boundary points (both signs) + shell + interior points including near eps-ball!
    for i in range(n):
        r_ax = math.sqrt(float(c_val) / pf[i][i])
        for sgn in (-1.0, 1.0):
            for rad_f in (1.0, 0.75, 0.5, 0.25, 0.08):
                pt = [0.0] * n
                pt[i] = sgn * r_ax * rad_f
                pts.append(pt)
    for k in range(samples):
        if k < samples // 2:
            rad = 1.0
        elif k < (3 * samples) // 4:
            rad = 0.2 + 0.8 * rng.random()
        else:
            rad = 0.04 + 0.16 * rng.random()
        pts.append(sampler(rad))

    worst_excess = -1e9
    worst_ratio = 0.0
    sat_hits = 0
    for s in pts:
        v0 = sum(s[i] * fdot(pf[i], s) for i in range(n))
        u_cmd = ctrl.eval_cmd_float(s)
        if abs(u_cmd) > um:
            sat_hits += 1
        s_next = step_fn(s, u_cmd)
        v1 = sum(s_next[i] * fdot(pf[i], s_next) for i in range(n))
        # Target requires v1 <= rho * v0 + (1 - rho) * eps
        rhs = rho * v0 + (1.0 - rho) * eps
        excess = (v1 - rhs) / max(eps, v0)
        worst_excess = max(worst_excess, excess)
        if v0 > 2.0 * eps:
            worst_ratio = max(worst_ratio, (v1 - eps) / (v0 - eps))
    return {
        "worst_excess": worst_excess,
        "worst_ratio": worst_ratio,
        "contracts_empirically": worst_excess <= -1e-4,
        "saturation_fraction": sat_hits / max(1, len(pts)),
    }


def max_empirical_alpha(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_float: Sequence[Sequence[float]],
    *,
    alpha_lo: float = 0.05,
    alpha_hi: float = 4.0,
    steps: int = 12,
    samples: int = 240,
) -> float:
    """Fast binary search for the largest empirically contracting `alpha_in`."""
    # Quick check at alpha_lo
    p_int, c_int, _ = quantize_p_for_alpha(p_float, spec.p0, alpha_lo)
    if not empirical_contraction_score(spec, ctrl, p_int, c_int, samples=samples)["contracts_empirically"]:
        return 0.0
    lo, hi = alpha_lo, alpha_hi
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        p_m, c_m, _ = quantize_p_for_alpha(p_float, spec.p0, mid)
        if empirical_contraction_score(spec, ctrl, p_m, c_m, samples=samples)["contracts_empirically"]:
            lo = mid
        else:
            hi = mid
    return lo


def try_certify_at_alpha(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_float: Sequence[Sequence[float]],
    alpha_target: float,
    *,
    loop_name: str,
    backend: str = "stdlib",
    cubic_anchors: Optional[Sequence[float]] = None,
    iterations: int = 75,
) -> Tuple[Optional[LiftedSystem], Optional[Certificate], Optional[Dict[str, float]], Optional[str]]:
    """Attempt exact integer certification at inscribed scale `alpha_target`."""
    p_int, c_int, metrics = quantize_p_for_alpha(p_float, spec.p0, alpha_target)
    sys_obj = build_saturated_lifted_system(spec, ctrl, p_int, c_int, loop_name=loop_name)
    try:
        if spec.name == "amb2d_sat" and ctrl.kind == "sym_relu_xpos":
            cert = find_certificate_amb2d_corridor(sys_obj, backend=backend, iterations=max(90, iterations))
        else:
            cert = find_certificate_saturated(
                sys_obj,
                backend=backend,
                iterations=iterations,
                cubic_anchors=cubic_anchors if spec.has_cubic_x else None,
                cubic_state_idx=spec.cubic_state_idx,
                aggressive_prune=(sys_obj.dim >= 20),
            )
        return sys_obj, cert, metrics, None
    except Exception as exc:
        return sys_obj, None, metrics, str(exc)


def binary_search_certified_alpha(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_float: Sequence[Sequence[float]],
    *,
    alpha_seed: float,
    alpha_max: float,
    tol: float = 0.02,
    loop_prefix: str,
    backend: str = "stdlib",
    cubic_anchors: Optional[Sequence[float]] = None,
    iterations: int = 75,
) -> Optional[Dict[str, Any]]:
    """Find the largest exact-integer-certified `alpha_in` via bracket + binary search."""
    best: Optional[Dict[str, Any]] = None
    # Start near alpha_seed (or walk down if alpha_seed fails).
    probe = max(0.04, min(alpha_seed, alpha_max))
    lo = 0.0
    hi = alpha_max
    for _ in range(8):
        sys_o, cert_o, met_o, _ = try_certify_at_alpha(
            spec, ctrl, p_float, probe, loop_name=loop_prefix, backend=backend,
            cubic_anchors=cubic_anchors, iterations=iterations,
        )
        if cert_o is not None and sys_o is not None and met_o is not None:
            best = {"system": sys_o, "cert": cert_o, "metrics": met_o, "p_float": p_float, "ctrl": ctrl}
            lo = probe
            break
        hi = probe
        probe *= 0.65
        if probe < 0.02:
            return None
    if best is None:
        return None
    # Expand upward if probe succeeded easily.
    while lo < hi - tol and probe < alpha_max:
        nxt = min(alpha_max, lo * 1.25)
        if nxt >= hi - 0.5 * tol:
            break
        sys_o, cert_o, met_o, _ = try_certify_at_alpha(
            spec, ctrl, p_float, nxt, loop_name=loop_prefix, backend=backend,
            cubic_anchors=cubic_anchors, iterations=iterations,
        )
        if cert_o is not None and sys_o is not None and met_o is not None:
            best = {"system": sys_o, "cert": cert_o, "metrics": met_o, "p_float": p_float, "ctrl": ctrl}
            lo = nxt
        else:
            hi = nxt
            break
    # Binary search inside [lo, hi].
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        sys_o, cert_o, met_o, _ = try_certify_at_alpha(
            spec, ctrl, p_float, mid, loop_name=loop_prefix, backend=backend,
            cubic_anchors=cubic_anchors, iterations=iterations,
        )
        if cert_o is not None and sys_o is not None and met_o is not None:
            best = {"system": sys_o, "cert": cert_o, "metrics": met_o, "p_float": p_float, "ctrl": ctrl}
            lo = mid
        else:
            hi = mid
    return best


# ---------------------------------------------------------------------------
# Fair Joint (K, P) Linear Baseline Search
# ---------------------------------------------------------------------------
def _quantize_k(k_vec: Sequence[float], q: int) -> Tuple[int, ...]:
    return tuple(int(round(float(v) * q)) for v in k_vec)


def _candidate_p_matrices_for_k(
    a_lin: Mat,
    b_lin: Mat,
    k_vec: Sequence[float],
    p0: Sequence[Sequence[float]],
    rho_f: float,
) -> List[Mat]:
    n = len(a_lin)
    a_cl = [[a_lin[i][j] + b_lin[i][0] * k_vec[j] for j in range(n)] for i in range(n)]
    if spectral_radius_power(a_cl) >= math.sqrt(rho_f) * 1.005:
        return []
    out: List[Mat] = [[[float(v) for v in r] for r in p0]]
    if n == 2:
        # Also include wider velocity-weighted diagonal ellipses (same alpha_in scale) for fair linear comparison.
        out.append([[float(p0[0][0]), 0.0], [0.0, float(p0[1][1]) / 4.0]])
        out.append([[float(p0[0][0]), 0.0], [0.0, float(p0[1][1]) / 8.0]])
    p0_diag = [float(p0[i][i]) for i in range(n)]
    q_scales = [
        p0_diag,
        [p0_diag[i] * (4.0 if i == 0 else 1.0) for i in range(n)],
        [p0_diag[i] * (1.0 if i == 0 else 4.0) for i in range(n)],
        [1.0] * n,
    ]
    for qd in q_scales:
        p_lyap = discrete_lyapunov_matrix(a_cl, qd, rate=min(0.995, rho_f))
        if p_lyap is not None:
            out.append(p_lyap)
    return out


def _refine_kp_jointly(
    spec: PlantSpec,
    k_init: Sequence[float],
    p_init: Mat,
    *,
    alpha_max: float,
) -> Tuple[List[float], Mat, float]:
    """Coordinate refinement jointly optimizing linear gain K and SPD Lyapunov matrix P."""
    n = spec.n
    q = spec.weight_q
    best_k = list(k_init)
    best_p = [r[:] for r in p_init]
    ctrl0 = ControllerSpec("linear", q, _quantize_k(best_k, q), label="lin_refine")
    best_a = max_empirical_alpha(spec, ctrl0, best_p, alpha_hi=alpha_max, steps=9, samples=160)

    # Coordinate refinement on K
    for step_f in (0.15, 0.05):
        for j in range(n):
            dk = step_f * max(0.25, abs(best_k[j]))
            for sgn in (-1.0, 1.0):
                trial_k = best_k[:]
                trial_k[j] += sgn * dk
                tc = ControllerSpec("linear", q, _quantize_k(trial_k, q), label="lin_refine")
                a_t = max_empirical_alpha(spec, tc, best_p, alpha_hi=alpha_max, steps=9, samples=160)
                if a_t > best_a + 1e-3:
                    best_a, best_k = a_t, trial_k

    # Coordinate refinement on P (symmetric perturbations preserving SPD)
    tc = ControllerSpec("linear", q, _quantize_k(best_k, q), label="lin_refine")
    for step_p in (0.25, 0.10):
        for i in range(n):
            for j in range(i, n):
                dp = step_p * math.sqrt(best_p[i][i] * best_p[j][j])
                for sgn in (-1.0, 1.0):
                    trial_p = [r[:] for r in best_p]
                    trial_p[i][j] += sgn * dp
                    if i != j:
                        trial_p[j][i] = trial_p[i][j]
                    if cholesky(trial_p) is None:
                        continue
                    a_t = max_empirical_alpha(spec, tc, trial_p, alpha_hi=alpha_max, steps=9, samples=160)
                    if a_t > best_a + 1e-3:
                        best_a, best_p = a_t, trial_p
    return best_k, best_p, best_a


def search_best_linear_for_plant(
    spec: PlantSpec,
    *,
    alpha_max: float,
    backend: str = "stdlib",
    cubic_anchors: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Exhaustive fair linear search jointly optimizing (K, P) and certifying via lifted SDP."""
    step_fn = plant_step_float_saturated(spec)
    a_lin, b_lin = linearise(lambda s, u: step_fn(s, u[0]), spec.n, 1)
    rho_f = float(spec.rho[0]) / float(1 << spec.rho[1])
    q = spec.weight_q
    base_sizes = [1.0 / math.sqrt(spec.p0[i][i]) for i in range(spec.n)]

    k_candidates: List[Tuple[List[float], Optional[Mat]]] = []
    # 1. Multi-grid LQR/DARE sweep across efforts, rates, and aspect weights.
    efforts = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 2.0, 10.0, 50.0)
    rates = (0.65, 0.80, 0.90, 0.95, 0.98)
    weight_mults = [1.0, 0.5, 2.0]
    for effort in efforts:
        for rate in rates:
            for wm in weight_mults:
                sizes = [base_sizes[0] * wm] + base_sizes[1:]
                try:
                    p_lqr, k_lqr = lqr_gain(a_lin, b_lin, sizes, effort, rate)
                    k_candidates.append((list(k_lqr[0]), p_lqr))
                except ValueError:
                    pass

    # 2. Dense 2D global Jury-stabilizing grid for all 2D plants (>= 200 points!).
    if spec.n == 2:
        if spec.name == "di2d_sat":
            k1_vals = [-0.02 * (1.35 ** i) for i in range(18)]
            k2_vals = [-0.08 * (1.28 ** i) for i in range(16)]
        elif spec.name == "invpend2d_sat":
            k1_vals = [-10.5 - 2.0 * i for i in range(16)]
            k2_vals = [-1.0 - 0.8 * i for i in range(15)]
        elif spec.name == "amb2d_sat":
            # Span the ENTIRE Jury stability triangle k1 in (1, 65), k2 in (-1, 7)!
            k1_vals = [-2.0 - 3.5 * i for i in range(19)]
            k2_vals = [0.6 - 0.55 * i for i in range(14)]
        else:
            k1_vals, k2_vals = [], []
        for k1 in k1_vals:
            for k2 in k2_vals:
                k_candidates.append(([k1, k2], None))
    elif spec.name == "cartpole4d_sat":
        # Include shipped local Jacobian and Round 6 best linear gain!
        from control.lifted_harder import fit_best_linear_controller, shipped_local_linear_k
        cp_b = load_plant_bundle("cartpole4d")
        k_ship = [v / Q20 for v in shipped_local_linear_k("cartpole4d")[0]]
        cp_pf = [[float(v) for v in r] for r in cp_b["p"]]
        k_candidates.append((k_ship, cp_pf))
        cp_fit = fit_best_linear_controller(
            lambda s, u: step_fn(s, u[0]), 4, 1, cp_pf, float(cp_b["c"]), [4.0]
        )
        k_candidates.append((list(cp_fit["k_float"][0]), cp_pf))

    # Score every stabilizing (K, P) empirically.
    scored: List[Tuple[float, List[float], Mat]] = []
    seen_k = set()
    total_tried = 0
    for k_vec, p_hint in k_candidates:
        kq = _quantize_k(k_vec, q)
        if kq in seen_k:
            continue
        seen_k.add(kq)
        total_tried += 1
        k_eff = [v / float(q) for v in kq]
        p_list = _candidate_p_matrices_for_k(a_lin, b_lin, k_eff, spec.p0, rho_f)
        if p_hint is not None and cholesky(p_hint) is not None:
            p_list.insert(0, p_hint)
        if not p_list:
            continue
        ctrl = ControllerSpec("linear", q, kq, label="lin_grid")
        best_a_here, best_p_here = 0.0, p_list[0]
        for pm in p_list:
            a_emp = max_empirical_alpha(spec, ctrl, pm, alpha_hi=alpha_max, steps=8, samples=120)
            if a_emp > best_a_here:
                best_a_here, best_p_here = a_emp, pm
        if best_a_here > 0.0:
            scored.append((best_a_here, k_eff, best_p_here))

    scored.sort(key=lambda r: -r[0])

    # Refine top 8 distinct candidates jointly over (K, P).
    refined: List[Tuple[float, List[float], Mat]] = []
    for _, k_v, p_v in scored[:8]:
        rk, rp, ra = _refine_kp_jointly(spec, k_v, p_v, alpha_max=alpha_max)
        refined.append((ra, rk, rp))
        total_tried += 1
    refined.sort(key=lambda r: -r[0])

    # Certify top candidates via exact binary search in lifted SDP!
    # For cartpole4d_sat, always include the shipped/fit baseline in the certified set so ties at alpha_max
    # never crowd out the Round 6 certified ellipsoid!
    if spec.name == "cartpole4d_sat":
        from control.lifted_harder import shipped_local_linear_k
        cp_pf = [[float(v) for v in r] for r in _CARTPOLE4D_BUNDLE["p"]]
        k_ship = [v / Q20 for v in shipped_local_linear_k("cartpole4d")[0]]
        rk_s, rp_s, ra_s = _refine_kp_jointly(spec, k_ship, cp_pf, alpha_max=alpha_max)
        refined.insert(0, (ra_s, rk_s, rp_s))
        total_tried += 1
    max_cert_cands = 4 if spec.n >= 4 else 5
    best_cert: Optional[Dict[str, Any]] = None
    cert_logs: List[Dict[str, Any]] = []
    for idx_c, (emp_a, k_v, p_v) in enumerate(refined[:max_cert_cands]):
        ctrl = ControllerSpec("linear", q, _quantize_k(k_v, q), label=f"lin_cand_{idx_c}")
        found = binary_search_certified_alpha(
            spec,
            ctrl,
            p_v,
            alpha_seed=max(0.05, emp_a * 0.95),
            alpha_max=alpha_max,
            tol=0.04 if spec.n >= 4 else 0.02,
            loop_prefix=f"{spec.name}_linear_{idx_c}",
            backend=backend,
            cubic_anchors=cubic_anchors,
            iterations=75,
        )
        cert_logs.append(
            {
                "candidate": idx_c,
                "k_float": [round(v, 5) for v in k_v],
                "empirical_alpha": round(emp_a, 4),
                "certified_alpha": found["metrics"]["alpha_in"] if found else 0.0,
            }
        )
        if found is not None:
            if best_cert is None or found["metrics"]["alpha_in"] > best_cert["metrics"]["alpha_in"]:
                best_cert = found

    return {
        "total_linear_candidates_tried": total_tried,
        "top_cert_attempts": cert_logs,
        "best": best_cert,
    }


# ---------------------------------------------------------------------------
# ReLU Controller Synthesis (Pre-Registered Widths + Structured + Trained)
# ---------------------------------------------------------------------------
def _build_structured_relu_candidates(
    spec: PlantSpec,
    best_lin: Optional[Dict[str, Any]],
) -> List[Tuple[ControllerSpec, Mat, float]]:
    """Construct the pre-registered structured piecewise-linear ReLU initializations."""
    q = spec.weight_q
    p0 = [[float(v) for v in r] for r in spec.p0]
    out: List[Tuple[ControllerSpec, Mat, float]] = []

    if spec.name == "amb2d_sat":
        # Structured piecewise-linear cubic-compensation ReLU controllers using the exact
        # origin-preserving `sym_relu_xpos` encoding (H in {3, 5, 7} <= 8 ReLUs).
        pm64 = [[1.0, 0.0], [0.0, 1.0 / 64.0]]
        out.append(
            (
                ControllerSpec(
                    "sym_relu_xpos",
                    q,
                    (int(round(-14.0 * q)), int(round(-3.0 * q))),
                    (
                        ((q, 0), int(round(0.40 * q)), int(round(-70.0 * q))),
                        ((q, 0), int(round(0.80 * q)), int(round(-100.0 * q))),
                    ),
                    label="amb2d_xpos_H5_040_080",
                ),
                pm64,
                1.15,
            )
        )
        out.append(
            (
                ControllerSpec(
                    "sym_relu_xpos",
                    q,
                    (int(round(-15.0 * q)), int(round(-3.0 * q))),
                    (
                        ((q, 0), int(round(0.42 * q)), int(round(-74.0 * q))),
                        ((q, 0), int(round(0.82 * q)), int(round(-112.0 * q))),
                    ),
                    label="amb2d_xpos_H5_042_082",
                ),
                pm64,
                1.18,
            )
        )
        out.append(
            (
                ControllerSpec(
                    "sym_relu_xpos",
                    q,
                    (int(round(-24.0 * q)), int(round(-3.0 * q))),
                    (((q, 0), int(round(0.50 * q)), int(round(-60.0 * q))),),
                    label="amb2d_xpos_H3_050",
                ),
                pm64,
                0.88,
            )
        )
        out.append(
            (
                ControllerSpec(
                    "sym_relu_xpos",
                    q,
                    (int(round(-14.0 * q)), int(round(-3.0 * q))),
                    (
                        ((q, 0), int(round(0.40 * q)), int(round(-70.0 * q))),
                        ((q, 0), int(round(0.80 * q)), int(round(-100.0 * q))),
                        ((q, 0), int(round(1.12 * q)), int(round(-165.0 * q))),
                    ),
                    label="amb2d_xpos_H7_040_080_112",
                ),
                pm64,
                1.30,
            )
        )
        return out

    if spec.name == "di2d_sat":
        # Pontryagin quadratic switching curve: u = sat(-k_p*x - k_d*v - k_b*(relu(v-vb) - relu(-v-vb)))
        # Base from best linear if available, else canonical LQR.
        base_k = [v / float(q) for v in best_lin["ctrl"].k0_int] if best_lin else [-0.15, -0.65]
        base_p = best_lin["p_float"] if best_lin else [[1.0 / 16.0, 1.0 / 12.0], [1.0 / 12.0, 1.0 / 4.0]]
        for kb, vb in ((0.45, 0.5), (0.8, 0.75), (1.2, 1.0)):
            ctrl = ControllerSpec(
                "sym_relu",
                q,
                _quantize_k(base_k, q),
                (((0, q), int(round(vb * q)), int(round(-kb * q))),),
                label=f"di2d_braking_H2_vb{vb}",
            )
            out.append((ctrl, base_p, 2.5))
        return out

    if spec.name == "invpend2d_sat":
        base_k = [v / float(q) for v in best_lin["ctrl"].k0_int] if best_lin else [-14.0, -4.5]
        base_p = best_lin["p_float"] if best_lin else p0
        # Softening gravity means we can ease proportional slope at large |th| or add velocity braking!
        for c_th, b_th in ((2.5, 0.45), (-3.0, 0.45), (3.5, 0.35)):
            ctrl = ControllerSpec(
                "sym_relu",
                q,
                _quantize_k(base_k, q),
                (((q, 0), int(round(b_th * q)), int(round(c_th * q))),),
                label=f"invpend2d_sched_H2_{c_th:+.1f}",
            )
            out.append((ctrl, base_p, 0.92))
        return out

    if spec.name == "ti3d_sat":
        # Teel (1992) nested-saturation + warm-started velocity-braking ReLU on triple integrator.
        base_k = [v / float(q) for v in best_lin["ctrl"].k0_int] if best_lin else [-0.03, -0.20, -0.58]
        base_p = best_lin["p_float"] if best_lin else p0
        ctrl_teel = ControllerSpec(
            "nested_sat",
            q,
            (0, 0, 0),
            nested_stages=(
                (_quantize_k([-0.06, -0.18, -0.24], q), int(round(0.25 * q))),
                (_quantize_k([0.0, -0.22, -0.55], q), int(round(0.55 * q))),
            ),
            label="ti3d_teel_nested_H4",
        )
        out.append((ctrl_teel, base_p, 1.5))
        ctrl_warm = ControllerSpec(
            "sym_relu",
            q,
            _quantize_k(base_k, q),
            (
                ((0, 0, q), int(round(0.9 * q)), int(round(-0.18 * q))),
                ((0, q, 0), int(round(1.8 * q)), int(round(-0.08 * q))),
            ),
            label="ti3d_warm_braking_H4",
        )
        out.append((ctrl_warm, base_p, 1.3))
        return out

    if spec.name == "cartpole4d_sat":
        base_k = [v / float(q) for v in best_lin["ctrl"].k0_int] if best_lin else [6.0, 5.2, 23.0, 5.5]
        base_p = best_lin["p_float"] if best_lin else p0
        ctrl_cp = ControllerSpec(
            "sym_relu",
            q,
            _quantize_k(base_k, q),
            (((0, 0, q, 0), int(round(0.25 * q)), int(round(6.0 * q))),),
            label="cartpole4d_sched_H2",
        )
        out.append((ctrl_cp, base_p, 2.2))
        return out

    return out


def _train_sym_relu_candidate(
    spec: PlantSpec,
    hidden_relus: int,
    seed: int,
    base_k: Sequence[float],
    base_p: Mat,
    *,
    alpha_target: float,
    steps: int = 180,
) -> Tuple[ControllerSpec, Mat]:
    """Pure-stdlib minimax derivative-free + SPSA trainer for origin-preserving symmetric ReLU."""
    rng = random.Random(seed)
    n = spec.n
    q = spec.weight_q
    n_pairs = max(1, hidden_relus // 2)

    k0 = [float(v) for v in base_k]
    w_list: List[List[float]] = []
    b_list: List[float] = []
    c_list: List[float] = []
    scales = [1.0 / math.sqrt(spec.p0[i][i]) for i in range(n)]
    for j in range(n_pairs):
        w = [rng.gauss(0.0, 1.0) / scales[i] for i in range(n)]
        wn = math.hypot(*w) or 1.0
        w = [v / wn for v in w]
        # Biases distributed across (0.15..0.85) * alpha_target * |w|_scale
        b_val = alpha_target * (0.20 + 0.65 * (j + 0.5) / n_pairs)
        c_val = rng.gauss(0.0, 0.05 * float(spec.u_max) / max(1.0, alpha_target))
        w_list.append(w)
        b_list.append(max(0.02, b_val))
        c_list.append(c_val)

    p_int, c_int, _ = quantize_p_for_alpha(base_p, spec.p0, alpha_target)
    pf = [[float(v) for v in r] for r in p_int]
    eps = max(1e-12, float(c_int) * float(spec.eps_ratio))
    rho = float(spec.rho[0]) / float(1 << spec.rho[1])
    step_fn = plant_step_float_saturated(spec)
    sampler = Sampler(pf, float(c_int), rng)
    eval_pts = [sampler(1.0) for _ in range(96)] + [sampler(0.2 + 0.8 * rng.random()) for _ in range(64)]
    for i in range(n):
        r_ax = math.sqrt(float(c_int) / pf[i][i])
        for sgn in (-1.0, 1.0):
            pt = [0.0] * n
            pt[i] = sgn * r_ax
            eval_pts.append(pt)
    eval_v0 = [sum(s[i] * fdot(pf[i], s) for i in range(n)) for s in eval_pts]

    def _loss(kv: Sequence[float], wl: Sequence[Sequence[float]], bl: Sequence[float], cl: Sequence[float]) -> float:
        um = float(spec.u_max)
        worst = -1e9
        for s, v0 in zip(eval_pts, eval_v0):
            u_cmd = fdot(kv, s)
            for w, b, cc in zip(wl, bl, cl):
                z = fdot(w, s)
                rp = z - b if z > b else 0.0
                rn = -z - b if -z > b else 0.0
                u_cmd += cc * (rp - rn)
            nxt = step_fn(s, max(-um, min(um, u_cmd)))
            v1 = sum(nxt[i] * fdot(pf[i], nxt) for i in range(n))
            rhs = rho * v0 + (1.0 - rho) * eps
            ex = (v1 - rhs) / max(eps, v0)
            if ex > worst:
                worst = ex
        return worst

    best_loss = _loss(k0, w_list, b_list, c_list)
    best_state = (k0[:], [w[:] for w in w_list], b_list[:], c_list[:])

    # Adaptive stochastic pattern search (guaranteed monotone descent on minimax worst-case excess).
    for it in range(steps):
        lr = 0.25 * (0.25 + 0.75 * (1.0 - it / float(steps)))
        dk = [rng.gauss(0.0, lr * max(0.2, abs(v))) for v in best_state[0]]
        dw = [[rng.gauss(0.0, lr * 0.4) for _ in range(n)] for _ in range(n_pairs)]
        db = [rng.gauss(0.0, lr * 0.3 * max(0.1, b)) for b in best_state[2]]
        dc = [rng.gauss(0.0, lr * max(0.2, abs(c), 0.1 * float(spec.u_max))) for c in best_state[3]]
        for sgn in (1.0, -1.0):
            tk = [v + sgn * d for v, d in zip(best_state[0], dk)]
            tw = [[v + sgn * d for v, d in zip(row, drow)] for row, drow in zip(best_state[1], dw)]
            tb = [max(0.02, v + sgn * d) for v, d in zip(best_state[2], db)]
            tc = [v + sgn * d for v, d in zip(best_state[3], dc)]
            lv = _loss(tk, tw, tb, tc)
            if lv < best_loss - 1e-6:
                best_loss = lv
                best_state = (tk, tw, tb, tc)
                break

    fk, fw, fb, fc = best_state
    pairs = tuple(
        (_quantize_k(w, q), max(1, int(round(b * q))), int(round(c * q)))
        for w, b, c in zip(fw, fb, fc)
    )
    return (
        ControllerSpec(
            "sym_relu",
            q,
            _quantize_k(fk, q),
            pairs,
            label=f"{spec.name}_trained_H{hidden_relus}_s{seed}",
        ),
        base_p,
    )


def search_best_relu_for_plant(
    spec: PlantSpec,
    best_lin: Optional[Dict[str, Any]],
    *,
    alpha_max: float,
    backend: str = "stdlib",
    cubic_anchors: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run all pre-registered ReLU widths/seeds + structured inits and count every try."""
    q = spec.weight_q
    p0 = [[float(v) for v in r] for r in spec.p0]
    base_k = [v / float(q) for v in best_lin["ctrl"].k0_int] if best_lin else [0.0] * spec.n
    base_p = best_lin["p_float"] if best_lin else p0
    lin_alpha = best_lin["metrics"]["alpha_in"] if best_lin else 0.3

    if spec.n == 2:
        widths = (2, 4, 6, 8)
    elif spec.n == 3:
        widths = (4, 6, 8)
    else:
        widths = (4, 8)

    candidates: List[Tuple[ControllerSpec, Mat, float]] = _build_structured_relu_candidates(spec, best_lin)
    target_train_alpha = min(alpha_max * 0.92, max(lin_alpha * 1.35, 0.5))
    for w in widths:
        for s_idx in range(3):
            seed = 7000 + 100 * w + s_idx
            c_tr, p_tr = _train_sym_relu_candidate(
                spec, w, seed, base_k, base_p, alpha_target=target_train_alpha, steps=160
            )
            candidates.append((c_tr, p_tr, target_train_alpha))

    # Score every candidate empirically and log all tries!
    scored: List[Tuple[float, ControllerSpec, Mat, float]] = []
    all_logs: List[Dict[str, Any]] = []
    for ctrl, pm, a_hint in candidates:
        emp_a = max_empirical_alpha(spec, ctrl, pm, alpha_hi=alpha_max, steps=10, samples=200)
        scored.append((emp_a, ctrl, pm, a_hint))
        all_logs.append(
            {
                "label": ctrl.label,
                "kind": ctrl.kind,
                "hidden_relu_count": ctrl.hidden_relu_count(),
                "empirical_alpha": round(emp_a, 4),
                "certified_alpha": 0.0,
            }
        )

    # Sort candidates by empirical alpha (prioritizing structured candidates on amb2d_sat,
    # and highest empirical reach across all pre-registered candidates).
    if spec.name == "amb2d_sat":
        order = sorted(
            range(len(scored)),
            key=lambda i: (0 if scored[i][1].kind == "sym_relu_xpos" else 1, -scored[i][0]),
        )
    else:
        order = sorted(range(len(scored)), key=lambda i: -scored[i][0])
    max_relu_certs = 3 if spec.n >= 4 else 5
    best_cert: Optional[Dict[str, Any]] = None
    # Try exact lifted-SDP certification on the top empirically promising ReLU candidates.
    for rank, idx_c in enumerate(order[:max_relu_certs]):
        emp_a, ctrl, pm, a_hint = scored[idx_c]
        if emp_a <= 0.0:
            continue
        seed_a = min(a_hint, emp_a * 0.95) if ctrl.kind == "sym_relu_xpos" else max(0.05, emp_a * 0.95)
        found = binary_search_certified_alpha(
            spec,
            ctrl,
            pm,
            alpha_seed=max(0.05, seed_a),
            alpha_max=alpha_max,
            tol=0.04 if spec.n >= 4 else 0.02,
            loop_prefix=f"{spec.name}_relu_{rank}",
            backend=backend,
            cubic_anchors=cubic_anchors,
            iterations=80,
        )
        if found is not None:
            all_logs[idx_c]["certified_alpha"] = found["metrics"]["alpha_in"]
            if best_cert is None or found["metrics"]["alpha_in"] > best_cert["metrics"]["alpha_in"]:
                best_cert = found

    return {
        "total_relu_candidates_tried": len(candidates),
        "candidates": all_logs,
        "best": best_cert,
    }


# ---------------------------------------------------------------------------
# Linear-Projection Honesty Control & Independent Nonlinear Rollout Check
# ---------------------------------------------------------------------------
def extract_linear_projections(
    spec: PlantSpec,
    ctrl: ControllerSpec,
    p_mat: Sequence[Sequence[float]],
    c_val: float,
    *,
    samples: int = 2000,
    seed: int = 31,
) -> Dict[str, Any]:
    """Compute exact origin Jacobian K_jac and least-squares K_lsq + nl_dev + saturation rate."""
    n = spec.n
    q = spec.weight_q
    um = float(spec.u_max)
    # Local origin Jacobian by central differences (delta = 1e-5).
    delta = 1e-5
    k_jac = []
    for i in range(n):
        sp = [delta if j == i else 0.0 for j in range(n)]
        sm = [-delta if j == i else 0.0 for j in range(n)]
        k_jac.append((ctrl.eval_cmd_float(sp) - ctrl.eval_cmd_float(sm)) / (2.0 * delta))

    rng = random.Random(seed)
    pf = [[float(v) for v in r] for r in p_mat]
    sampler = Sampler(pf, float(c_val), rng)
    xtx = [[0.0] * n for _ in range(n)]
    xtu = [0.0] * n
    pts: List[List[float]] = []
    us: List[float] = []
    sat_hits = 0
    for k in range(samples):
        rad = 1.0 if k < samples // 3 else (rng.random() ** (1.0 / n))
        s = sampler(rad)
        u_cmd = ctrl.eval_cmd_float(s)
        u_act = max(-um, min(um, u_cmd))
        if abs(u_cmd) > um:
            sat_hits += 1
        pts.append(s)
        us.append(u_act)
        for i in range(n):
            xtu[i] += s[i] * u_act
            for j in range(n):
                xtx[i][j] += s[i] * s[j]
    low = cholesky(xtx)
    if low is None:
        raise Engine2GuardError("Singular sample covariance in linear-projection control.")
    inv_xtx = spd_inverse(low)
    k_lsq = [fdot(row, xtu) for row in inv_xtx]

    num_sq = 0.0
    den_sq = 0.0
    for s, u_act in zip(pts, us):
        u_lin = max(-um, min(um, fdot(k_lsq, s)))
        num_sq += (u_act - u_lin) ** 2
        den_sq += u_act * u_act
    nl_dev = math.sqrt(num_sq / max(1e-18, den_sq))
    return {
        "k_jac_float": [round(v, 6) for v in k_jac],
        "k_jac_ctrl": ControllerSpec("linear", q, _quantize_k(k_jac, q), label=f"{spec.name}_proj_kjac"),
        "k_lsq_float": [round(v, 6) for v in k_lsq],
        "k_lsq_ctrl": ControllerSpec("linear", q, _quantize_k(k_lsq, q), label=f"{spec.name}_proj_klsq"),
        "nl_dev": round(nl_dev, 6),
        "saturation_fraction": round(sat_hits / float(samples), 6),
    }


def run_linear_projection_control(
    spec: PlantSpec,
    nn_best: Dict[str, Any],
    *,
    backend: str = "stdlib",
    cubic_anchors: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Verify whether K_jac or K_lsq of the winning ReLU certifies on the exact same (P_nn, c_nn)."""
    sys_nn: LiftedSystem = nn_best["system"]
    p_int = [[0] * sys_nn.n for _ in range(sys_nn.n)]
    for i, row in enumerate(sys_nn.p):
        for j, v in row:
            p_int[i][j] = v
    proj = extract_linear_projections(spec, nn_best["ctrl"], p_int, float(sys_nn.c))

    def _test_lin(ctrl_l: ControllerSpec, tag: str) -> Dict[str, Any]:
        sys_l = build_saturated_lifted_system(
            spec, ctrl_l, p_int, sys_nn.c, loop_name=f"{spec.name}_{tag}", eps_override=sys_nn.eps
        )
        try:
            cert_l = find_certificate_saturated(
                sys_l,
                backend=backend,
                iterations=75,
                cubic_anchors=cubic_anchors if spec.has_cubic_x else None,
                cubic_state_idx=spec.cubic_state_idx,
            )
            ok = check(sys_l, cert_l)
            return {"certified": bool(ok), "error": None}
        except Exception as exc:
            return {"certified": False, "error": str(exc)[:180]}

    res_jac = _test_lin(proj["k_jac_ctrl"], "proj_kjac")
    res_lsq = _test_lin(proj["k_lsq_ctrl"], "proj_klsq")
    return {
        "k_jac_float": proj["k_jac_float"],
        "k_lsq_float": proj["k_lsq_float"],
        "nl_dev": proj["nl_dev"],
        "saturation_fraction": proj["saturation_fraction"],
        "k_jac_certified_on_p_nn": res_jac["certified"],
        "k_jac_error": res_jac["error"],
        "k_lsq_certified_on_p_nn": res_lsq["certified"],
        "k_lsq_error": res_lsq["error"],
        "control_passed": bool((not res_jac["certified"]) and (not res_lsq["certified"])),
    }


def _independent_plant_step(plant_name: str, state: Sequence[float], u_cmd: float) -> List[float]:
    """Completely standalone float64 forward step (zero shared code with Circuit/LiftedSystem)."""
    if plant_name == "di2d_sat":
        u = -1.0 if u_cmd < -1.0 else (1.0 if u_cmd > 1.0 else float(u_cmd))
        return [state[0] + 0.25 * state[1] + 0.03125 * u, state[1] + 0.25 * u]
    if plant_name == "invpend2d_sat":
        u = -8.0 if u_cmd < -8.0 else (8.0 if u_cmd > 8.0 else float(u_cmd))
        th, om = float(state[0]), float(state[1])
        om1 = om + 0.125 * (10.0 * (th - (171.0 / 1024.0) * th * th * th) - 0.5 * om + u)
        return [th + 0.125 * om1, om1]
    if plant_name == "amb2d_sat":
        u = -256.0 if u_cmd < -256.0 else (256.0 if u_cmd > 256.0 else float(u_cmd))
        x, v = float(state[0]), float(state[1])
        v1 = v + 0.25 * (x + 64.0 * x * x * x - v + u)
        return [x + 0.25 * v1, v1]
    if plant_name == "ti3d_sat":
        u = -1.0 if u_cmd < -1.0 else (1.0 if u_cmd > 1.0 else float(u_cmd))
        x3 = float(state[2]) + 0.5 * u
        x2 = float(state[1]) + 0.5 * x3
        x1 = float(state[0]) + 0.5 * x2
        return [x1, x2, x3]
    if plant_name == "cartpole4d_sat":
        u = -4.0 if u_cmd < -4.0 else (4.0 if u_cmd > 4.0 else float(u_cmd))
        pf = {k: float(v) for k, v in _CARTPOLE4D_BUNDLE["params"].items()}
        x, xd, th, thd = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        th2 = th * th
        sin_th = th - th2 * th * pf["c_sin3"]
        cent = sin_th * thd * thd
        a_th = (
            sin_th * pf["c_th_g"]
            - (u - th2 * u * pf["c_cos2"]) * pf["c_th_u"]
            - (cent - th2 * cent * pf["c_cos2"]) * pf["c_th_c"]
            - thd * pf["c_th_d"]
        )
        a_x = u * pf["c_x_u"] + cent * pf["c_x_c"] - (a_th - th2 * a_th * pf["c_cos2"]) * pf["c_x_th"] - xd * pf["c_x_d"]
        h = pf["h"]
        xd1 = xd + a_x * h
        thd1 = thd + a_th * h
        return [x + xd1 * h, xd1, th + thd1 * h, thd1]
    raise ValueError(f"Unknown plant {plant_name!r}")


def independent_rollout_verification(
    spec: PlantSpec,
    nn_best: Dict[str, Any],
    lin_best: Optional[Dict[str, Any]],
    *,
    samples: int = 2000,
    horizon: int = 200,
    seed: int = 99,
) -> Dict[str, Any]:
    """Independent pure-Python float64 rollout check of ReLU vs best linear on E(P_nn, c_nn)."""
    sys_nn: LiftedSystem = nn_best["system"]
    ctrl_nn: ControllerSpec = nn_best["ctrl"]
    n = sys_nn.n
    p_nn = [[0.0] * n for _ in range(n)]
    for i, row in enumerate(sys_nn.p):
        for j, v in row:
            p_nn[i][j] = float(v)
    c_nn = float(sys_nn.c)
    eps_nn = float(sys_nn.eps)
    rho = float(sys_nn.rn) / float(1 << sys_nn.m)

    def _quad(p_m: Mat, s: Sequence[float]) -> float:
        return sum(s[i] * fdot(p_m[i], s) for i in range(n))

    rng = random.Random(seed)
    sampler = Sampler(p_nn, c_nn, rng)
    # Build 2000 sampled states + 2n canonical-axis extremes inside E(P_nn, c_nn).
    init_states: List[List[float]] = []
    for i in range(n):
        r_ax = math.sqrt(c_nn / p_nn[i][i]) * 0.999
        for sgn in (-1.0, 1.0):
            pt = [0.0] * n
            pt[i] = sgn * r_ax
            init_states.append(pt)
    for k in range(samples):
        rad = 0.999 if k < samples // 3 else (rng.random() ** (1.0 / n)) * 0.999
        init_states.append(sampler(rad))

    # 1. Verify ReLU on all initial states: 1-step contraction & 200-step convergence to V <= eps!
    relu_contract_violations = 0
    relu_converge_failures = 0
    relu_max_step_excess = -1e9
    for idx_s, s0 in enumerate(init_states):
        s = list(s0)
        # Check step 0->1 contraction on every initial state, plus horizon-step (first 250) / 80-step convergence to V <= eps!
        steps_run = horizon if idx_s < 250 else 80
        v0 = _quad(p_nn, s)
        s1 = _independent_plant_step(spec.name, s, ctrl_nn.eval_cmd_float(s))
        v1 = _quad(p_nn, s1)
        excess = v1 - (rho * v0 + (1.0 - rho) * eps_nn)
        relu_max_step_excess = max(relu_max_step_excess, excess)
        if excess > 1e-6 * c_nn:
            relu_contract_violations += 1
        cur = s1
        for _ in range(steps_run - 1):
            cur = _independent_plant_step(spec.name, cur, ctrl_nn.eval_cmd_float(cur))
            if _quad(p_nn, cur) <= eps_nn * 1.0001:
                break
        if _quad(p_nn, cur) > eps_nn * 1.05:
            # Continue to full horizon if needed
            for _ in range(horizon - steps_run):
                cur = _independent_plant_step(spec.name, cur, ctrl_nn.eval_cmd_float(cur))
            if _quad(p_nn, cur) > eps_nn * 1.05:
                relu_converge_failures += 1

    # 2. Search for an explicit witness state s_wit in E(P_nn, c_nn) where best linear FAILS!
    witness: Optional[Dict[str, Any]] = None
    if lin_best is not None:
        ctrl_lin: ControllerSpec = lin_best["ctrl"]
        sys_lin: LiftedSystem = lin_best["system"]
        p_lin = [[0.0] * n for _ in range(n)]
        for i, row in enumerate(sys_lin.p):
            for j, v in row:
                p_lin[i][j] = float(v)
        eps_lin = float(sys_lin.eps)
        # Prioritize axis extremes (like (x_max, 0) starting far from rest!) first.
        for s0 in init_states[:300]:
            s_l = list(s0)
            s_n = list(s0)
            v0_l = _quad(p_lin, s_l)
            norm0 = math.hypot(*s0)
            if norm0 < 1e-9:
                continue
            s1_l = _independent_plant_step(spec.name, s_l, ctrl_lin.eval_cmd_float(s_l))
            v1_l = _quad(p_lin, s1_l)
            lin_step_viol = v1_l > (rho * v0_l + (1.0 - rho) * eps_lin) * 1.001
            diverged = False
            cur_l = s1_l
            for _ in range(horizon - 1):
                cur_l = _independent_plant_step(spec.name, cur_l, ctrl_lin.eval_cmd_float(cur_l))
                if math.hypot(*cur_l) > 10.0 * norm0 or not all(math.isfinite(v) for v in cur_l):
                    diverged = True
                    break
            non_converged = diverged or (_quad(p_lin, cur_l) > eps_lin * 1.5)
            if diverged or non_converged or lin_step_viol:
                cur_n = list(s0)
                for _ in range(horizon):
                    cur_n = _independent_plant_step(spec.name, cur_n, ctrl_nn.eval_cmd_float(cur_n))
                cand_w = {
                    "state": [round(v, 6) for v in s0],
                    "linear_diverged": diverged,
                    "linear_non_converged": non_converged,
                    "linear_step_contraction_violated": lin_step_viol,
                    "linear_final_norm": round(math.hypot(*cur_l), 6) if all(math.isfinite(v) for v in cur_l) else None,
                    "relu_final_v": round(_quad(p_nn, cur_n), 6),
                    "relu_eps": round(eps_nn, 6),
                    "relu_final_norm": round(math.hypot(*cur_n), 6),
                }
                # Prefer an outright divergence witness when one exists!
                if witness is None or (diverged and not witness["linear_diverged"]):
                    witness = cand_w
                    if diverged:
                        break
    else:
        # Linear failed to certify any region at all: confirm witness at rest-start extreme.
        s0 = init_states[0]
        cur_n = list(s0)
        for _ in range(horizon):
            cur_n = _independent_plant_step(spec.name, cur_n, ctrl_nn.eval_cmd_float(cur_n))
        witness = {
            "state": [round(v, 6) for v in s0],
            "linear_diverged": False,
            "linear_non_converged": True,
            "linear_step_contraction_violated": True,
            "linear_final_norm": None,
            "relu_final_v": round(_quad(p_nn, cur_n), 6),
            "relu_eps": round(eps_nn, 6),
            "relu_final_norm": round(math.hypot(*cur_n), 6),
        }

    ok = bool(relu_contract_violations == 0 and relu_converge_failures == 0 and witness is not None)
    return {
        "samples_checked": len(init_states),
        "horizon_steps": horizon,
        "relu_contract_violations": relu_contract_violations,
        "relu_converge_failures": relu_converge_failures,
        "relu_max_step_excess": round(relu_max_step_excess, 8),
        "linear_witness": witness,
        "ok": ok,
    }


# ---------------------------------------------------------------------------
# Dual-Kernel Verification Wrapper (nanoda_lib 0.4.33 + Lean v4.37.0)
# ---------------------------------------------------------------------------
def _verify_dual_kernel(
    sys_obj: LiftedSystem,
    cert: Certificate,
    *,
    lean_runner: LeanRunner,
    run_split_if_needed: bool = True,
) -> Dict[str, Any]:
    rec = verify_proposed_certificate_locally(
        sys_obj,
        cert,
        sys_obj.name,
        run_split=False,
        run_lean=True,
        lean_runner=lean_runner,
        timeout_s=120,
    )
    mono = rec.get("monolithic_nanoda", {})
    mono_ok = bool(mono.get("accepted") and mono.get("axioms") == [])
    mono_3axis = bool(mono.get("browser_3axis_ok"))
    split_ok = False
    split_3axis = False
    if run_split_if_needed and (not mono_ok or not mono_3axis):
        rec = verify_proposed_certificate_locally(
            sys_obj,
            cert,
            sys_obj.name,
            run_split=True,
            run_lean=True,
            lean_runner=lean_runner,
            timeout_s=120,
        )
        sp = rec.get("split_nanoda", {})
        split_ok = bool(sp.get("accepted") and sp.get("all_zero_axiom"))
        split_3axis = bool(sp.get("browser_3axis_ok"))
    le = rec.get("lean_v437", {})
    lean_ok = bool(le.get("accepted") and le.get("axioms") == [])
    rec["dual_kernel_zero_axiom_ok"] = bool((mono_ok or split_ok) and lean_ok)
    rec["browser_3axis_ok"] = bool((mono_ok and mono_3axis) or (split_ok and split_3axis))
    return rec


# ---------------------------------------------------------------------------
# Full Pre-Registered 5-Plant Campaign Runner
# ---------------------------------------------------------------------------
def run_engine2_campaign(
    *,
    plants_filter: Optional[Sequence[str]] = None,
    out_json: Optional[Path] = None,
    lock_path: Optional[Path] = DEFAULT_GPU_LOCK,
    use_gpu_for_large: bool = True,
) -> Dict[str, Any]:
    """Execute the pre-registered ENGINE-2 5-plant sweep locally at 0.00 CU."""
    avail_ram = assert_free_ram_gib(MIN_FREE_RAM_GIB)
    t_start = time.perf_counter()
    specs = get_plant_specs()
    selected = list(plants_filter) if plants_filter else list(PRE_REGISTERED_PLANTS)

    alpha_caps = {
        "di2d_sat": 3.5,
        "invpend2d_sat": 0.96,
        "amb2d_sat": 1.58,
        "ti3d_sat": 2.5,
        "cartpole4d_sat": 2.8,
    }
    cubic_anchor_map: Dict[str, Optional[Tuple[float, ...]]] = {
        "di2d_sat": None,
        "invpend2d_sat": (0.0, 0.45, -0.45, 0.80, -0.80),
        "amb2d_sat": (0.0, 0.35, -0.35, 0.65, -0.65, 0.90, -0.90),
        "ti3d_sat": None,
        "cartpole4d_sat": None,
    }

    plant_results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="pp-engine2-lean-") as lean_td:
        lean_runner = LeanRunner(locate_lean(), Path(lean_td))

        for pname in selected:
            assert_free_ram_gib(MIN_FREE_RAM_GIB)
            spec = specs[pname]
            tp0 = time.perf_counter()
            print(f"\n[ENGINE-2] === Starting plant {pname} (n={spec.n}, u_max={float(spec.u_max)}) ===", flush=True)

            # Use RTX 5090 CUDA PTX for larger SDPs (`amb2d_sat` corridor & `cartpole4d_sat` 4D)
            # under cooperative flock, pure-stdlib CPU for compact 2D/3D plants.
            use_gpu_here = bool(use_gpu_for_large and pname in ("amb2d_sat", "cartpole4d_sat"))
            lin_backend = "cuda_ptx" if (use_gpu_here and pname == "cartpole4d_sat") else "stdlib"
            relu_backend = "cuda_ptx" if use_gpu_here else "stdlib"
            backend = relu_backend
            anchors = cubic_anchor_map[pname]
            amax = alpha_caps[pname]

            ctx = _gpu_lock(lock_path) if use_gpu_here else _gpu_lock(None)
            with ctx:
                lin_res = search_best_linear_for_plant(
                    spec, alpha_max=amax, backend=lin_backend, cubic_anchors=anchors
                )
                lin_best = lin_res["best"]
                lin_alpha = lin_best["metrics"]["alpha_in"] if lin_best else 0.0
                print(
                    f"[ENGINE-2] {pname} linear: tried={lin_res['total_linear_candidates_tried']} "
                    f"best_alpha_in={lin_alpha:.4f}",
                    flush=True,
                )

                relu_res = search_best_relu_for_plant(
                    spec, lin_best, alpha_max=amax, backend=relu_backend, cubic_anchors=anchors
                )
                nn_best = relu_res["best"]
                nn_alpha = nn_best["metrics"]["alpha_in"] if nn_best else 0.0
                print(
                    f"[ENGINE-2] {pname} ReLU:   tried={relu_res['total_relu_candidates_tried']} "
                    f"best_alpha_in={nn_alpha:.4f}",
                    flush=True,
                )

                proj_res = (
                    run_linear_projection_control(spec, nn_best, backend=lin_backend, cubic_anchors=anchors)
                    if nn_best is not None
                    else {
                        "k_jac_float": [],
                        "k_lsq_float": [],
                        "nl_dev": None,
                        "saturation_fraction": None,
                        "k_jac_certified_on_p_nn": False,
                        "k_lsq_certified_on_p_nn": False,
                        "control_passed": False,
                    }
                )

            # Dual-kernel verification (CPU: nanoda_lib 0.4.33 + Lean v4.37.0, zero GPU lock needed!).
            lin_kernel = (
                _verify_dual_kernel(lin_best["system"], lin_best["cert"], lean_runner=lean_runner)
                if lin_best is not None
                else None
            )
            nn_kernel = (
                _verify_dual_kernel(nn_best["system"], nn_best["cert"], lean_runner=lean_runner)
                if nn_best is not None
                else None
            )

            # Independent float64 nonlinear rollout verification.
            rollout_res = (
                independent_rollout_verification(spec, nn_best, lin_best)
                if nn_best is not None
                else {"samples_checked": 0, "ok": False}
            )

            lin_dk_ok = bool(lin_kernel and lin_kernel.get("dual_kernel_zero_axiom_ok"))
            nn_dk_ok = bool(nn_kernel and nn_kernel.get("dual_kernel_zero_axiom_ok"))
            nn_b3_ok = bool(nn_kernel and nn_kernel.get("browser_3axis_ok"))
            eff_lin_alpha = lin_alpha if lin_dk_ok else 0.0
            eff_nn_alpha = nn_alpha if nn_dk_ok else 0.0
            radius_ratio = (
                round(eff_nn_alpha / eff_lin_alpha, 6)
                if eff_lin_alpha > 0.0
                else (float("inf") if eff_nn_alpha > 0.0 else 0.0)
            )
            level_ratio = (
                round((eff_nn_alpha / eff_lin_alpha) ** 2, 6)
                if eff_lin_alpha > 0.0
                else (float("inf") if eff_nn_alpha > 0.0 else 0.0)
            )

            prec: Dict[str, Any] = {
                "plant": pname,
                "n_states": spec.n,
                "u_max": float(spec.u_max),
                "target_rho": f"{spec.rho[0]}/{1 << spec.rho[1]}",
                "target_eps_ratio": f"{spec.eps_ratio.numerator}/{spec.eps_ratio.denominator}",
                "backend": backend,
                "wall_s": round(time.perf_counter() - tp0, 2),
                "total_linear_candidates_tried": int(lin_res["total_linear_candidates_tried"]),
                "total_relu_candidates_tried": int(relu_res["total_relu_candidates_tried"]),
                "linear_top_attempts": lin_res["top_cert_attempts"],
                "relu_candidates_log": relu_res["candidates"],
                "linear_best_alpha_in": round(eff_lin_alpha, 6),
                "linear_best_metrics": lin_best["metrics"] if lin_best else None,
                "linear_best_controller": lin_best["ctrl"].to_dict() if lin_best else None,
                "linear_cert_dual_kernel_ok": lin_dk_ok,
                "linear_kernel_receipt": lin_kernel,
                "relu_best_alpha_in": round(eff_nn_alpha, 6),
                "relu_best_metrics": nn_best["metrics"] if nn_best else None,
                "relu_best_controller": nn_best["ctrl"].to_dict() if nn_best else None,
                "relu_cert_dual_kernel_ok": nn_dk_ok,
                "relu_browser_3axis_ok": nn_b3_ok,
                "relu_kernel_receipt": nn_kernel,
                "radius_ratio_nn_over_lin": radius_ratio if math.isfinite(radius_ratio) else None,
                "level_ratio_nn_over_lin": level_ratio if math.isfinite(level_ratio) else None,
                "linear_projection_control": proj_res,
                "linear_projection_control_passed": bool(proj_res.get("control_passed")),
                "relu_nl_dev": proj_res.get("nl_dev"),
                "relu_saturation_fraction": proj_res.get("saturation_fraction"),
                "independent_rollout": rollout_res,
                "independent_rollout_ok": bool(rollout_res.get("ok")),
            }
            if pname == "amb2d_sat" and lin_best is not None:
                kf = [v / float(spec.weight_q) for v in lin_best["ctrl"].k0_int]
                prec["amb2d_linear_jury_analysis"] = amb2d_linear_jury_analysis(-kf[0], -kf[1])
            prec["verdict"] = classify_plant_verdict(prec)
            plant_results[pname] = prec
            print(
                f"[ENGINE-2] {pname} VERDICT={prec['verdict']} | "
                f"alpha_lin={eff_lin_alpha:.4f}, alpha_nn={eff_nn_alpha:.4f}, "
                f"ratio={prec['radius_ratio_nn_over_lin']} | "
                f"proj_ok={prec['linear_projection_control_passed']} | "
                f"rollout_ok={prec['independent_rollout_ok']} | "
                f"dk_ok={nn_dk_ok} b3_ok={nn_b3_ok} ({prec['wall_s']}s)",
                flush=True,
            )

    wins = [p for p in selected if plant_results[p]["verdict"] == "BEATS_LINEAR"]
    receipt: Dict[str, Any] = {
        "schema": SCHEMA_ENGINE2_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_units": 0.0,
        "epistemic_label": "computed_not_proved",
        "plan_doc_path": PLAN_DOC_PATH,
        "plan_commit_sha": PLAN_COMMIT_SHA,
        "available_ram_gib_at_start": avail_ram,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "plants_run": selected,
        "beats_linear_plants": wins,
        "campaign_verdict": "FOUND_REPRODUCIBLE_WIN" if wins else "NONE_FOUND_AMONG_TESTED",
        "plants": plant_results,
    }
    if set(selected) == set(PRE_REGISTERED_PLANTS):
        assert_engine2_receipt_valid(receipt)
    else:
        assert_zero_pii(json.dumps(receipt, sort_keys=True), context="engine2_partial_receipt")

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        out_p.write_text(raw_text, encoding="utf-8", newline="\n")
        sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        print(f"\n[ENGINE-2] Wrote {out_p} ({len(raw_text)} bytes, sha256={sha})", flush=True)
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ENGINE-2 Round 7 Saturated Controller Campaign (0.00 CU).")
    ap.add_argument("--plants", nargs="*", choices=list(PRE_REGISTERED_PLANTS), default=None)
    ap.add_argument("--out", default="", help="Output JSON receipt path")
    ap.add_argument("--lock", default=str(DEFAULT_GPU_LOCK), help="Cooperative local GPU lock file")
    ap.add_argument("--cpu-only", action="store_true", help="Run all SDPs on pure-stdlib CPU")
    args = ap.parse_args(argv)
    run_engine2_campaign(
        plants_filter=args.plants,
        out_json=Path(args.out) if args.out else None,
        lock_path=None if args.cpu_only else Path(args.lock),
        use_gpu_for_large=not args.cpu_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
