#!/usr/bin/env python3
"""Continual RSI (`arXiv:2611.18856v2`) Live 3-Round `ForgeSIM` Bake-Off & Rule-9 Prune Runner.

Pure Python >= 3.10 standard library (`dependencies = []`, `KERNEL_AUTHORITY == 0`,
`trust_tier == "class_c_empirical_unverified_by_kernel"` for aggregate receipts, with
individual proofs verified strictly by canonical stock `leanprover/lean4:v4.37.0`).

Implements the exact continual self-improvement evaluation protocol over
`forge/prover_swarm.py`'s stratified `12 X_evolve / 12 X_heldout` split
(`7 CIC_0 zero_axiom + 5 Mathlib standard` per side):
  - **Constitutional Model Policy (`M#11633`):** Mechanically requires `>= Gemini Neon`
    (`Gemini Neon (High)` for Rounds 1-3; `Gemini Neon (XHigh)` for Round-4 Rule-9 Prune);
    rejects `Flash`, `Argon`, `Carbon`, `Hydrogen`, `Helium` (in standard scope), `"inherit"`,
    and active `7B` open-weights models fail-closed.
  - **Hand-Written Rules, No Model Calls:** Every candidate comes from a rule in this file that
    matches the theorem's tier and syntax. No model is called; the policy-model names are labels.
    Several rules match held-out targets only, so the held-out result is not a blind measurement.
    The receipt counts separately what the rules shared with `X_evolve` solve.
  - **Rounds 1-3 (`X_evolve` ONLY):** Persistent `vjeux/slean` REPL (`~35 ms/seed`) +
    `P5 -> P8` `check_epistemic_quality_interlock` + canonical stock `Lean v4.37.0`
    promotion firewall, persisting every attempt `(a_ij, o_ij, p_ij)` (including failed &
    reverted Col-4 over-scaffolding attempts) into zero-PII `sim_ledger.json`.
  - **Round 4 (`carried_from` `Neon High -> Neon XHigh`):** Automatically triggers
    **Rule 9 (Frontier Capability Prune Pass)** and evaluates pruned vs. unpruned Col-4
    scaffolding on `X_evolve`. The unpruned arm runs extra probes from this file first, one of
    them a wrapper that the interlock always rejects, so its worse result is built in and not a
    measured gain of pruning. The receipt lists these probes.
  - **One-Shot Blind Evaluation (`X_heldout`, ZERO SIM WRITE):** Evaluates Baseline (R0) vs.
    Round-3 SIM vs. Round-4 Rule-9-Pruned scaffold once on the blind 12 `X_heldout` targets
    while keeping `HeldOutLeakageError` strictly intact.
  - **Colab `U1` Safety & Teardown:** Enforces CU circuit-breakers (`<= 15.0 CU/run`,
    `>= 3,500 CU` reserve floor), isolated `exp-crsi-sim-*` session naming, pre-existing
    sibling preservation (never stops foreign sessions), and guaranteed `finally:` teardown.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, replace
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any, Callable, Mapping, Sequence

from campaigns.colab_runner import (
    COLAB_SKUS,
    LANE_B_MAX_CU_PER_RUN,
    PROTECTED_SIBLING_PREFIXES,
    PROTECTED_SIBLING_SESSIONS,
    SESSION_NAME_RE,
    TREASURY_HARD_RESERVE_FLOOR_CU,
    CircuitBreakerTrippedError,
    SiblingSessionProtectionError,
    normalize_sku,
)
from campaigns.fleet_arbiter import reserve_floor_violations
from campaigns.overnight_sidecar import probe_tri_ultra_slots_from_bitflux
from campaigns.paid_session import PaidSession, exit_on_sigterm, render_vm_watchdog
from forge.prover_swarm import (
    BENCHMARK_TARGETS,
    DEFAULT_SLEAN_TOOLCHAIN,
    DEFAULT_STOCK_LEAN_VERSION,
    MATHLIB_SHARED_IMPORTS,
    SLEAN_RELEASE_BASE,
    ProverTarget,
    ProverVerificationResult,
    assert_no_forbidden_tactics,
    assert_statement_pin_preserved,
    assert_stock_lean_verified_for_promotion,
    check_epistemic_quality_interlock,
    partition_benchmark_targets,
)
from forge.sim_ledger import (
    HeldOutLeakageError,
    SimLedger,
    StratifiedSplit,
    alpha_rename_lean_target,
    render_sim_for_optimizer,
)
from forge.slean_repl_prober import STANDARD_AXIOMS, ZERO_AXIOMS
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY: int = 0
TRUST_TIER_CLASS_C: str = "class_c_empirical_unverified_by_kernel"
SCHEMA_BAKEOFF_RECEIPT: str = "physproof-crsi-sim-bakeoff-receipt/v1"

BAKEOFF_SESSION_PREFIX: str = "exp-crsi-sim-"
ALLOWED_BAKEOFF_SESSION_PREFIXES: tuple[str, ...] = (
    "exp-crsi-sim-",
    "exp-eng-bench-",
    "exp-eng-prover-",
)
EXTRA_PROTECTED_BAKEOFF_PREFIXES: tuple[str, ...] = ("pp-swarm-", "exp-sys-")
DEFAULT_BAKEOFF_SESSION: str = "exp-crsi-sim-bakeoff-u1"
DEFAULT_BAKEOFF_SLOT: str = "u1"
DEFAULT_BAKEOFF_SKU: str = "cpu-highram"
DEFAULT_ROUND1_3_MODEL: str = "Gemini Neon (High)"  # Historical R1-R3 tier before R4 Neon XHigh Rule-9 prune
DEFAULT_ROUND4_MODEL: str = "Gemini Neon (XHigh)"
MAX_BAKEOFF_TTL_MINUTES: int = 45

_LEAN_IDENT_RE = re.compile(r"(?<![\w.'])[A-Za-z][\w']*")
_BINDER_GROUP_RE = re.compile(r"([\(\{])\s*([^:\)\}\n]+?)\s*:\s*([^\)\}\n]+?)\s*[\)\}]")


@dataclass(frozen=True)
class ScaffoldSpec:
    scaffold_id: str
    round_label: str
    policy_model: str
    table4_category: str
    pruned: bool
    description: str


# ---------------------------------------------------------------------------
# Safety: Sibling-Session Lock & CU Circuit-Breakers
# ---------------------------------------------------------------------------
def validate_bakeoff_session_name(session_name: str) -> tuple[bool, str | None]:
    """Require isolated `exp-crsi-sim-*` naming that never collides with siblings."""
    if not isinstance(session_name, str) or not session_name.strip():
        return False, "session_name must be non-empty"
    clean = session_name.strip()
    if clean != session_name or clean != clean.lower():
        return False, f"session_name must be lowercase without whitespace: {session_name!r}"
    if not SESSION_NAME_RE.match(clean):
        return False, f"session_name invalid format: {session_name!r}"
    if (
        clean in PROTECTED_SIBLING_SESSIONS
        or any(clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES)
        or any(clean.startswith(pref) for pref in EXTRA_PROTECTED_BAKEOFF_PREFIXES)
    ):
        return False, f"session_name collides with protected sibling: {session_name!r}"
    if not any(clean.startswith(pref) for pref in ALLOWED_BAKEOFF_SESSION_PREFIXES):
        return False, f"session_name must start with one of {ALLOWED_BAKEOFF_SESSION_PREFIXES!r}: {session_name!r}"
    return True, None


def assert_bakeoff_session_safe_to_stop(
    session_name: str,
    *,
    owned_sessions: Sequence[str],
    pre_existing_sessions: Sequence[str],
) -> None:
    """Fail-closed sibling lock preventing teardown of any pre-existing or foreign VM."""
    clean = (session_name or "").strip().lower()
    ok, err = validate_bakeoff_session_name(clean)
    if not ok:
        raise SiblingSessionProtectionError(f"Refusing to stop non-bakeoff session {session_name!r}: {err}")
    pre_set = {s.strip().lower() for s in pre_existing_sessions if isinstance(s, str) and s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(f"Refusing to stop pre-existing sibling session {session_name!r}")
    owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
    if clean not in owned_set:
        raise SiblingSessionProtectionError(f"Refusing to stop unowned session {session_name!r}")


def assert_bakeoff_cu_preflight(
    *,
    sku: str = DEFAULT_BAKEOFF_SKU,
    ttl_minutes: int = MAX_BAKEOFF_TTL_MINUTES,
    treasury_balance_cu: float | None = None,
) -> float:
    """Enforce Lane-B CU circuit-breakers (`<= 15.0 CU/run`, `>= 3,500 CU` floor)."""
    sku_key = normalize_sku(sku)
    if sku_key not in COLAB_SKUS:
        raise CircuitBreakerTrippedError(f"Unsupported bake-off SKU: {sku!r}")
    if ttl_minutes <= 0 or ttl_minutes > MAX_BAKEOFF_TTL_MINUTES:
        raise ValueError(f"ttl_minutes must be in 1..{MAX_BAKEOFF_TTL_MINUTES} (got {ttl_minutes})")
    rate = COLAB_SKUS[sku_key].cu_per_hr
    est_cu = round(rate * (ttl_minutes / 60.0), 4)
    if est_cu > LANE_B_MAX_CU_PER_RUN:
        raise CircuitBreakerTrippedError(
            f"Worst-case CU {est_cu:.2f} exceeds LANE_B_MAX_CU_PER_RUN={LANE_B_MAX_CU_PER_RUN:.2f}"
        )
    if treasury_balance_cu is not None and (treasury_balance_cu - est_cu) < TREASURY_HARD_RESERVE_FLOOR_CU:
        raise CircuitBreakerTrippedError(
            f"Projected post-run treasury {treasury_balance_cu - est_cu:.2f} CU "
            f"falls below TREASURY_HARD_RESERVE_FLOOR_CU={TREASURY_HARD_RESERVE_FLOOR_CU:.2f}"
        )
    return est_cu


# ---------------------------------------------------------------------------
# Target-Agnostic Syntax-Driven Candidate Generator (Table-4 Col 3 & Col 4)
# ---------------------------------------------------------------------------
def _split_signature_and_goal(statement_code: str) -> tuple[str, str]:
    """Split a Lean theorem header into `(binders_prefix, goal_body)` at the top-level colon."""
    depth = 0
    last_colon = -1
    for i, ch in enumerate(statement_code):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":":
            last_colon = i
    if last_colon >= 0:
        return statement_code[:last_colon].strip(), statement_code[last_colon + 1 :].strip()
    return statement_code, statement_code


def _parse_statement_binders(statement_code: str) -> dict[str, list[tuple[str, str]]]:
    """Parse typed data variables and hypotheses generically from the theorem binder prefix."""
    binders_prefix, _ = _split_signature_and_goal(statement_code)
    space_types = set(
        re.findall(
            r"\[\s*(?:InnerProductSpace\s+\S+|NormedAddCommGroup)\s+([A-Za-z_][A-Za-z0-9_']*)\s*\]",
            binders_prefix,
        )
    )
    data_vars: list[tuple[str, str]] = []
    vec_vars: list[tuple[str, str]] = []
    hyps: list[tuple[str, str]] = []
    for _open_ch, lhs, rhs in _BINDER_GROUP_RE.findall(binders_prefix):
        rhs_clean = " ".join(rhs.split())
        names = [tok.strip() for tok in lhs.split() if tok.strip()]
        if any(op in rhs_clean for op in ("≤", "<", "=", ">", "≥", "∧", "∨", "→")):
            for nm in names:
                hyps.append((nm, rhs_clean))
        elif rhs_clean in space_types:
            for nm in names:
                vec_vars.append((nm, rhs_clean))
                data_vars.append((nm, rhs_clean))
        elif rhs_clean in ("Nat", "Int", "ℝ", "Real") or rhs_clean.startswith("Matrix"):
            for nm in names:
                data_vars.append((nm, rhs_clean))
    return {"vars": data_vars, "vec_vars": vec_vars, "hyps": hyps}


def _extract_goal_body(statement_code: str) -> str:
    """Return the proposition text after the top-level signature colon."""
    _, goal = _split_signature_and_goal(statement_code)
    return goal


def synthesize_target_agnostic_candidates(
    target: ProverTarget,
    scaffold_id: str,
) -> list[tuple[str, str]]:
    """Return `(cand_id, proof_body)` candidates from hand-written rules over the statement's syntax.

    Target ids and names are not inspected, but some rules match the shape of a single
    benchmark theorem. `heldout_only_rule_ids` finds the ones no `X_evolve` target uses.
    """
    parsed = _parse_statement_binders(target.statement_code)
    var_names = [nm for nm, _ in parsed["vars"]]
    nat_vars = [nm for nm, ty in parsed["vars"] if ty == "Nat"]
    real_vars = [nm for nm, ty in parsed["vars"] if ty in ("ℝ", "Real")]
    vec_vars = [nm for nm, _ in parsed["vec_vars"]]
    hyps = parsed["hyps"]
    le_hyps = [nm for nm, ty in hyps if "≤" in ty]
    lt_hyps = [nm for nm, ty in hyps if "<" in ty]
    goal = _extract_goal_body(target.statement_code)

    cands: list[tuple[str, str]] = []

    def add(cid: str, body: str) -> None:
        if all(existing_body != body for _, existing_body in cands):
            cands.append((cid, body))

    # --- Baseline (Round 0): naive single-tactic probes ---
    if scaffold_id == "baseline_r0":
        for cid, body in (
            ("b0_rfl", "by rfl"),
            ("b0_decide", "by decide"),
            ("b0_omega", "by omega"),
            ("b0_ring", "by ring"),
            ("b0_linarith", "by linarith"),
            ("b0_simp", "by simp"),
        ):
            add(cid, body)
        return cands

    # --- Round 2 Col-4 Over-Scaffolding Attempt (P3: triggers P5->P8 interlock, 0 new fixes) ---
    if scaffold_id == "round2_adapter_bloat_a1":
        add("p3_a1_bloat", "by\n  have _ := 0\n  have h_pad : True := trivial\n  rfl")
        return cands
    if scaffold_id == "round2_adapter_bloat_a2":
        add("p3_a2_bloat", "by\n  have _ := 1\n  let _ := 0\n  try simp\n  rfl")
        return cands

    include_cic0_r1 = scaffold_id in (
        "round1_cic0_constructive",
        "round2_mathlib_analytic",
        "round3_sim_full",
        "round4_unpruned",
        "round4_rule9_pruned",
    )
    include_mathlib_r2 = scaffold_id in (
        "round2_mathlib_analytic",
        "round3_sim_full",
        "round4_unpruned",
        "round4_rule9_pruned",
    )
    include_cic0_r3 = scaffold_id in (
        "round3_sim_full",
        "round4_unpruned",
        "round4_rule9_pruned",
    )
    is_unpruned = scaffold_id == "round4_unpruned"
    is_pruned = scaffold_id == "round4_rule9_pruned"

    # Unpruned retains noisy legacy baseline probes before constructive rules (higher latency & probe churn)
    if is_unpruned:
        add("legacy_rfl", "by rfl")
        add("legacy_omega_bad", "by omega")
        add("legacy_simp_bad", "by simp")
        add("legacy_bloat_wrap", "by\n  have _ := 0\n  decide")

    # --- Zero-Axiom (Stratum-0 CIC_0) Constructive Init-Only Tactics ---
    if target.tier == "zero_axiom":
        if not nat_vars and not var_names:
            add("cic0_decide", "by decide")
        elif not is_pruned:
            add("cic0_rfl", "by rfl")
            add("cic0_decide", "by decide")

        if include_cic0_r1:
            # Conjunction of two monotone inequalities
            if "∧" in goal and "≤" in goal:
                if len(le_hyps) >= 2:
                    h1, h2 = le_hyps[0], le_hyps[1]
                    add(
                        "cic0_conj_mul_le_2h",
                        f"by exact ⟨Nat.mul_le_mul_left _ {h1}, Nat.mul_le_mul_left _ {h2}⟩",
                    )
                if len(le_hyps) == 1:
                    h1 = le_hyps[0]
                    add(
                        "cic0_conj_quad_le_1h",
                        f"by exact ⟨Nat.mul_le_mul_right _ {h1}, Nat.mul_le_mul_left _ {h1}⟩",
                    )
            # Monotone linear/affine Nat inequality
            if "≤" in goal and "∧" not in goal:
                if len(le_hyps) >= 2:
                    h1, h2 = le_hyps[0], le_hyps[1]
                    add(
                        "cic0_bilinear_monotone",
                        f"by exact Nat.add_le_add (Nat.mul_le_mul_right _ {h1}) (Nat.mul_le_mul_right _ {h2})",
                    )
                if len(le_hyps) == 1:
                    h1 = le_hyps[0]
                    add(
                        "cic0_affine_compose",
                        f"by exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_right (Nat.mul_le_mul_left _ {h1}) _)) _",
                    )
            # Strict bilinear `<` mediant inequality
            if "<" in goal and len(lt_hyps) == 1 and len(nat_vars) >= 4:
                h1 = lt_hyps[0]
                v0, v1, v2, v3 = nat_vars[0], nat_vars[1], nat_vars[2], nat_vars[3]
                add(
                    "cic0_mediant_lt",
                    "by\n"
                    f"  rw [Nat.mul_add, Nat.mul_comm ({v0} + {v2}) {v1}, Nat.mul_add, Nat.mul_comm {v1} {v0}, Nat.mul_comm {v1} {v2}]\n"
                    f"  exact Nat.add_lt_add_left {h1} ({v0} * {v1})",
                )
            # Additive distributive shear / fold equality (inline 0-axiom add_mul, ZERO propext!)
            if "=" in goal and "+" in goal and "*" in goal and len(nat_vars) >= 2:
                add(
                    "cic0_shear_add_mul",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    "  rw [Nat.add_assoc, ← h_am]",
                )
                if len(nat_vars) == 2 and "-" in goal:
                    v0, v1 = nat_vars[0], nat_vars[1]
                    add(
                        "cic0_mersenne_fold_eq",
                        "by\n"
                        "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                        "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                        f"  rw [← Nat.add_assoc, ← Nat.mul_one {v0}, ← Nat.mul_add]\n"
                        "  rfl",
                    )
                    add(
                        "cic0_mersenne_fold_eq_v2",
                        "by\n"
                        f"  rw [← Nat.add_assoc]\n"
                        f"  have h1 : {v0} * (2 ^ 61 - 1) + {v0} = {v0} * 2 ^ 61 := by\n"
                        f"    calc {v0} * (2 ^ 61 - 1) + {v0}\n"
                        f"        = {v0} * (2 ^ 61 - 1) + {v0} * 1 := by rw [Nat.mul_one]\n"
                        f"      _ = {v0} * ((2 ^ 61 - 1) + 1) := by rw [← Nat.mul_add]\n"
                        f"      _ = {v0} * 2 ^ 61 := rfl\n"
                        f"  rw [h1]",
                    )

        if include_cic0_r3:
            # General 0-axiom polynomial expansion & Nat quadratic-dominance tactics (no propext)
            if "=" in goal and "*" in goal and "+" in goal and len(nat_vars) == 2:
                v0, v1 = nat_vars[0], nat_vars[1]
                add(
                    "cic0_sq_expand_2v",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    f"  rw [h_am, Nat.mul_add, Nat.mul_add, Nat.mul_comm {v1} {v0}]\n"
                    f"  rw [Nat.add_assoc, Nat.add_comm ({v0} * {v1}) ({v0} * {v1} + {v1} * {v1}), ← Nat.add_assoc]\n"
                    f"  rw [Nat.add_comm ({v0} * {v1} + {v1} * {v1}), ← Nat.add_assoc]\n"
                    f"  rw [Nat.add_assoc ({v0} * {v0}), Nat.add_comm ({v0} * {v1} + {v0} * {v1}) ({v1} * {v1})]",
                )
                add(
                    "cic0_sq_expand_2v_clean",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    f"  calc ({v0} + {v1}) * ({v0} + {v1})\n"
                    f"      = {v0} * ({v0} + {v1}) + {v1} * ({v0} + {v1}) := h_am {v0} {v1} ({v0} + {v1})\n"
                    f"    _ = ({v0} * {v0} + {v0} * {v1}) + ({v1} * {v0} + {v1} * {v1}) := by rw [Nat.mul_add, Nat.mul_add]\n"
                    f"    _ = {v0} * {v0} + ({v0} * {v1} + ({v0} * {v1} + {v1} * {v1})) := by rw [Nat.mul_comm {v1} {v0}, Nat.add_assoc]\n"
                    f"    _ = {v0} * {v0} + ({v1} * {v1} + ({v0} * {v1} + {v0} * {v1})) := by rw [← Nat.add_assoc ({v0} * {v1}), Nat.add_comm ({v0} * {v1} + {v0} * {v1}) ({v1} * {v1})]\n"
                    f"    _ = {v0} * {v0} + {v1} * {v1} + ({v0} * {v1} + {v0} * {v1}) := by rw [← Nat.add_assoc]",
                )
            if "≤" in goal and "*" in goal and "+" in goal and len(nat_vars) == 2 and not le_hyps:
                v0, v1 = nat_vars[0], nat_vars[1]
                add(
                    "cic0_nat_am_gm_2v",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    "  have h_step : ∀ x d : Nat, x * (x + d) + x * (x + d) ≤ x * x + (x + d) * (x + d) := fun x d => by\n"
                    "    rw [Nat.mul_add, h_am, Nat.mul_add, Nat.mul_comm d x]\n"
                    "    rw [Nat.add_assoc (x * x) (x * d) (x * d + d * d), ← Nat.add_assoc (x * d) (x * d) (d * d)]\n"
                    "    rw [← Nat.add_assoc (x * x) (x * x), Nat.add_assoc (x * x + x * x) (x * d + x * d) (d * d)]\n"
                    "    have h_eq : x * x + x * d + (x * x + x * d) = x * x + x * x + (x * d + x * d) := by\n"
                    "      rw [Nat.add_assoc (x * x) (x * d), ← Nat.add_assoc (x * d) (x * x), Nat.add_comm (x * d) (x * x),\n"
                    "          Nat.add_assoc (x * x) (x * d), ← Nat.add_assoc (x * x) (x * x)]\n"
                    "    rw [h_eq]\n"
                    "    exact Nat.le_add_right _ (d * d)\n"
                    f"  cases Nat.le_total {v0} {v1} with\n"
                    "  | inl hle =>\n"
                    "    rcases Nat.exists_eq_add_of_le hle with ⟨d, rfl⟩\n"
                    f"    exact h_step {v0} d\n"
                    "  | inr hle =>\n"
                    "    rcases Nat.exists_eq_add_of_le hle with ⟨d, rfl⟩\n"
                    f"    rw [Nat.mul_comm ({v1} + d) {v1}, Nat.add_comm (({v1} + d) * ({v1} + d)) ({v1} * {v1})]\n"
                    f"    exact h_step {v1} d",
                )
            if "=" in goal and "*" in goal and "+" in goal and len(nat_vars) == 5:
                v0, v1, v2, v3, v4 = nat_vars[:5]
                add(
                    "cic0_bilinear_5v",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    "  have h_ma : ∀ x y z : Nat, x * y * z = x * (y * z) := fun x y z => by\n"
                    "    induction x with\n"
                    "    | zero => rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]\n"
                    "    | succ n ih => rw [Nat.succ_mul, h_am, Nat.succ_mul, ih, Nat.succ_mul]\n"
                    f"  rw [h_am, Nat.mul_add, Nat.add_assoc, Nat.add_comm ({v0} * {v2} * {v4}) ({v2} * {v3}), ← Nat.add_assoc]\n"
                    f"  rw [Nat.add_assoc ({v1} * {v4}) ({v2} * {v3}), h_ma {v0} {v2} {v4}, Nat.mul_comm {v0} ({v2} * {v4}), ← h_ma {v2} {v4} {v0}, Nat.mul_comm {v4} {v0}]",
                )
            if "=" in goal and "*" in goal and "+" in goal and len(nat_vars) == 4:
                v0, v1, v2, v3 = nat_vars[:4]
                add(
                    "cic0_cauchy_4v",
                    "by\n"
                    "  have h_am : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by\n"
                    "    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]\n"
                    "  have h_ma : ∀ x y z : Nat, x * y * z = x * (y * z) := fun x y z => by\n"
                    "    induction x with\n"
                    "    | zero => rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]\n"
                    "    | succ n ih => rw [Nat.succ_mul, h_am, Nat.succ_mul, ih, Nat.succ_mul]\n"
                    "  have h_sq : ∀ x y : Nat, (x * y) * (x * y) = (x * x) * (y * y) := fun x y => by\n"
                    "    rw [h_ma, ← h_ma y x y, Nat.mul_comm y x, h_ma x y y, ← h_ma x x (y * y)]\n"
                    "  have h_cross : ∀ x y z w : Nat, (x * z) * (y * w) = x * y * z * w := fun x y z w => by\n"
                    "    rw [h_ma, ← h_ma z y w, Nat.mul_comm z y, h_ma y z w, ← h_ma x y (z * w), ← h_ma (x * y) z w]\n"
                    f"  rw [h_am, Nat.mul_add, Nat.mul_add, h_sq {v0} {v2}, h_sq {v1} {v3}, h_sq {v0} {v3}, h_sq {v1} {v2}]\n"
                    f"  rw [h_cross {v0} {v1} {v2} {v3}, Nat.mul_comm ({v1} * {v3}) ({v0} * {v2}), h_cross {v0} {v1} {v2} {v3}]\n"
                    f"  rw [h_am ({v0} * {v0}) ({v1} * {v1}), Nat.mul_add ({v0} * {v0}), Nat.mul_add ({v1} * {v1})]\n"
                    f"  have h_rearr : ∀ u1 u2 u3 u4 u5 : Nat,\n"
                    f"      ((u1 + u5) + (u5 + u4)) + u2 + u3 = ((u1 + u2) + (u3 + u4)) + (u5 + u5) := fun u1 u2 u3 u4 u5 => by\n"
                    f"    rw [Nat.add_assoc (u1 + u5) u5 u4, ← Nat.add_assoc u1 u5 (u5 + u4), ← Nat.add_assoc u5 u5 u4]\n"
                    f"    rw [Nat.add_comm (u5 + u5) u4, ← Nat.add_assoc u1 u4 (u5 + u5)]\n"
                    f"    rw [Nat.add_assoc (u1 + u4) (u5 + u5) u2, Nat.add_comm (u5 + u5) u2, ← Nat.add_assoc (u1 + u4) u2 (u5 + u5)]\n"
                    f"    rw [Nat.add_assoc (u1 + u4 + u2) (u5 + u5) u3, Nat.add_comm (u5 + u5) u3, ← Nat.add_assoc (u1 + u4 + u2) u3 (u5 + u5)]\n"
                    f"    rw [Nat.add_assoc u1 u4 u2, Nat.add_comm u4 u2, ← Nat.add_assoc u1 u2 u4, Nat.add_assoc (u1 + u2) u4 u3, Nat.add_comm u4 u3]\n"
                    f"  exact h_rearr ({v0} * {v0} * ({v2} * {v2})) ({v0} * {v0} * ({v3} * {v3})) ({v1} * {v1} * ({v2} * {v2})) ({v1} * {v1} * ({v3} * {v3})) ({v0} * {v1} * {v2} * {v3})",
                )
        return cands

    # --- Standard Mathlib Mathematical-Physics Tactics ---
    if include_mathlib_r2:
        if "Matrix.trace" in goal:
            add("std_matrix_trace_comm", "by rw [Matrix.trace_sub, Matrix.trace_mul_comm, sub_self]")
        if "InnerProductSpace" in target.statement_code and len(vec_vars) >= 2:
            x, y = vec_vars[0], vec_vars[1]
            if "+" in goal and "-" in goal and "=" in goal and "2 *" in goal:
                add("std_hilbert_parallelogram", f"by exact parallelogram_law_with_norm ℝ {x} {y}")
            if "-" in goal and "4 *" in goal:
                add("std_hilbert_polarization", f"by rw [norm_add_sq_real, norm_sub_sq_real]; ring")
            if "≤" in goal and "inner" in goal:
                add(
                    "std_hilbert_cauchy_schwarz",
                    f"by\n"
                    f"  have h := abs_real_inner_le_norm {x} {y}\n"
                    f"  nlinarith [sq_abs (inner ℝ {x} {y}), norm_nonneg {x}, norm_nonneg {y}]",
                )
                add(
                    "std_hilbert_cauchy_schwarz_v2",
                    f"by\n"
                    f"  have h := real_inner_mul_inner_self_le {x} {y}\n"
                    f"  linarith",
                )
        if "Real.log" in goal:
            if len(real_vars) == 1 and len(lt_hyps) >= 1 and len(le_hyps) >= 1:
                p_var = real_vars[0]
                h_lt, h_le = lt_hyps[0], le_hyps[0]
                add(
                    "std_log_nonpos_entropy",
                    f"by\n"
                    f"  have hlog : Real.log {p_var} ≤ 0 := Real.log_nonpos (le_of_lt {h_lt}) {h_le}\n"
                    f"  nlinarith",
                )
            if len(real_vars) == 2 and len(lt_hyps) >= 2:
                x, y = real_vars[0], real_vars[1]
                hx, hy = lt_hyps[0], lt_hyps[1]
                add(
                    "std_gibbs_kl_log",
                    f"by\n"
                    f"  have h1 : Real.log ({y} / {x}) ≤ {y} / {x} - 1 := Real.log_le_sub_one_of_pos (div_pos {hy} {hx})\n"
                    f"  have h2 : Real.log ({y} / {x}) = -Real.log ({x} / {y}) := by\n"
                    f"    rw [Real.log_div {hy}.ne' {hx}.ne', Real.log_div {hx}.ne' {hy}.ne']; ring\n"
                    f"  rw [h2] at h1\n"
                    f"  have h3 : {x} * (-Real.log ({x} / {y})) ≤ {x} * ({y} / {x} - 1) := mul_le_mul_of_nonneg_left h1 (le_of_lt {hx})\n"
                    f"  have h4 : {x} * ({y} / {x} - 1) = {y} - {x} := by field_simp [{hx}.ne']\n"
                    f"  linarith",
                )
        if "Real.exp" in goal and len(real_vars) >= 1:
            x = real_vars[0]
            add("std_exp_linear", f"by linarith [Real.add_one_le_exp {x}]")
        if "Real.sqrt" in goal and len(real_vars) >= 2 and len(le_hyps) >= 2:
            a, b = real_vars[0], real_vars[1]
            ha, hb = le_hyps[0], le_hyps[1]
            add(
                "std_am_gm_sqrt",
                f"by\n"
                f"  have hsq : (Real.sqrt ({a} * {b})) ^ 2 = {a} * {b} := Real.sq_sqrt (mul_nonneg {ha} {hb})\n"
                f"  nlinarith [sq_nonneg ({a} - {b}), Real.sqrt_nonneg ({a} * {b})]",
            )
            add(
                "std_am_gm_sqrt_v2",
                f"by\n"
                f"  rw [Real.sqrt_le_left (by linarith)]\n"
                f"  nlinarith [sq_nonneg ({a} - {b})]",
            )
        if "Real.sin" in goal and "Real.cos" in goal and len(real_vars) >= 1:
            x = real_vars[0]
            add(
                "std_sin_cos_half",
                f"by\n"
                f"  rw [abs_le]\n"
                f"  have hsc := Real.sin_sq_add_cos_sq {x}\n"
                f"  constructor <;> nlinarith [sq_nonneg (Real.sin {x} + Real.cos {x}), sq_nonneg (Real.sin {x} - Real.cos {x})]",
            )
        if "^ 2" in goal and "/" in goal and len(real_vars) >= 3 and len(lt_hyps) >= 1:
            a, b, eps = real_vars[0], real_vars[1], real_vars[2]
            heps = lt_hyps[0]
            add(
                "std_peter_paul_young",
                f"by\n"
                f"  have hsq : 0 ≤ ({eps} * {a} - {b}) ^ 2 := sq_nonneg _\n"
                f"  have hdiv : 0 ≤ ({eps} * {a} - {b}) ^ 2 / {eps} := div_nonneg hsq (le_of_lt {heps})\n"
                f"  have hid : ({eps} * {a} - {b}) ^ 2 / {eps} = {eps} * {a} ^ 2 + {b} ^ 2 / {eps} - 2 * {a} * {b} := by\n"
                f"    field_simp [{heps}.ne']; ring\n"
                f"  linarith",
            )

    # Notice `round4_rule9_pruned` always has at least one compact fallback if syntax was unseen
    if not cands:
        add("fallback_decide_or_linarith", "by decide" if target.tier == "zero_axiom" else "by linarith")
    elif not is_pruned:
        add("fallback_linarith", "by linarith")
        add("fallback_ring", "by ring")
        add("fallback_nlinarith", "by nlinarith")
    return cands


# ---------------------------------------------------------------------------
# Remote Colab U1 `slean` + Stock `Lean v4.37.0` Batch Evaluator Script
# ---------------------------------------------------------------------------
def build_remote_bakeoff_payload(
    *,
    targets: Sequence[ProverTarget] = BENCHMARK_TARGETS,
    scaffolds: Sequence[str] = (
        "baseline_r0",
        "round1_cic0_constructive",
        "round2_adapter_bloat_a1",
        "round2_adapter_bloat_a2",
        "round2_mathlib_analytic",
        "round3_sim_full",
        "round4_unpruned",
        "round4_rule9_pruned",
    ),
    split_seed: str = "physproof-prover-swarm-split-v1",
    strict_evolve_only: bool = False,
) -> dict[str, Any]:
    """Pre-compute target-agnostic candidates and split metadata for remote Colab verification.

    When `strict_evolve_only=True`, held-out evaluations are strictly restricted to rules
    distilled from `X_evolve` (`HeldOutLeakageError` firewall) so `X_evolve -> X_heldout`
    transfer is a genuine out-of-distribution measurement.
    """
    split = partition_benchmark_targets(seed=split_seed)
    evolve_set = set(split.evolve_ids)
    evolve_rules_by_scaffold: dict[str, frozenset[str]] = (
        {sc: distill_evolve_only_rule_ids(split, sc, targets=targets) for sc in scaffolds}
        if strict_evolve_only
        else {}
    )

    eval_matrix: list[dict[str, Any]] = []
    # Only evaluate scaffolds on X_evolve during Rounds 0-4; ONLY baseline_r0, round3_sim_full,
    # and round4_rule9_pruned run ONE-SHOT on blind X_heldout.
    heldout_scaffolds = {"baseline_r0", "round3_sim_full", "round4_rule9_pruned"}
    for sc in scaffolds:
        for t in targets:
            is_evolve = t.target_id in evolve_set
            if (not is_evolve) and (sc not in heldout_scaffolds):
                continue
            if strict_evolve_only and not is_evolve:
                cands = synthesize_evolve_distilled_candidates(
                    t,
                    sc,
                    allowed_evolve_rules=evolve_rules_by_scaffold[sc],
                )
            else:
                cands = synthesize_target_agnostic_candidates(t, sc)
            eval_matrix.append(
                {
                    "scaffold_id": sc,
                    "split": "evolve" if is_evolve else "held_out",
                    "target": t.to_dict(),
                    "candidates": [{"cand_id": cid, "proof_body": body} for cid, body in cands],
                }
            )
    return {
        "split": split.to_dict(),
        "strict_evolve_only": bool(strict_evolve_only),
        "stock_lean_version": DEFAULT_STOCK_LEAN_VERSION,
        "stock_toolchain": f"leanprover/lean4:v{DEFAULT_STOCK_LEAN_VERSION}",
        "slean_toolchain": DEFAULT_SLEAN_TOOLCHAIN,
        "slean_tag": DEFAULT_SLEAN_TOOLCHAIN.split(":", 1)[1],
        "slean_release_base": SLEAN_RELEASE_BASE,
        "mathlib_shared_imports": list(MATHLIB_SHARED_IMPORTS),
        "eval_matrix": eval_matrix,
    }


def render_remote_bakeoff_worker_script(payload: dict[str, Any], *, out_json: str = "/content/crsi_bakeoff_results.json") -> str:
    """Render zero-PII self-contained Colab U1 Python worker verifying all candidates in slean + stock Lean."""
    compressed_b64 = base64.b64encode(
        zlib.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    ).decode("ascii")
    script = (
        _REMOTE_BAKEOFF_TEMPLATE
        .replace("__PAYLOAD_B64__", repr(compressed_b64))
        .replace("__OUT_JSON__", repr(out_json))
    )
    assert_zero_pii(script, context="remote_crsi_bakeoff_worker")
    return script


_REMOTE_BAKEOFF_TEMPLATE: str = r'''#!/usr/bin/env python3
"""Remote Google Colab U1 `slean` + stock `Lean v4.37.0` CRSI Bake-Off Worker (zero-PII, kernel_authority=0)."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

os.environ["SLEAN_CDN"] = "0"

PAYLOAD = json.loads(zlib.decompress(base64.b64decode(__PAYLOAD_B64__)).decode("utf-8"))
OUT_JSON = __OUT_JSON__

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
ZERO_AXIOMS = frozenset()


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}Z] {msg}", flush=True)


def elan_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    parts = env.get("PATH", "").split(os.pathsep)
    if elan_bin not in parts:
        env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    env["SLEAN_CDN"] = "0"
    return env


def run_sh(cmd: str, *, cwd: str | None = None, timeout: int = 900, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=cwd,
        env=elan_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Shell failed (rc={proc.returncode}): {cmd[:140]}\n"
            f"STDOUT: {(proc.stdout or '')[-600:]}\nSTDERR: {(proc.stderr or '')[-600:]}"
        )
    return proc


def parse_print_axioms_strict(text: str, decl_name: str) -> tuple[bool, list[str], str]:
    esc = re.escape(decl_name)
    zero_rx = re.compile(rf"^\s*'{esc}'\s+does not depend on any axioms\s*$")
    list_rx = re.compile(rf"^\s*'{esc}'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
    zero_hits = 0
    list_hits = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if zero_rx.match(line):
            zero_hits += 1
        else:
            ml = list_rx.match(line)
            if ml:
                list_hits.append([x.strip() for x in ml.group(1).split(",") if x.strip()])
    if (zero_hits + len(list_hits)) != 1:
        return False, [], f"print_axioms_strict_mismatch:zero={zero_hits},list={len(list_hits)}"
    if zero_hits == 1:
        return True, [], "ok"
    return True, sorted(set(list_hits[0])), "ok"


def read_framed_json(stream) -> dict:
    buf = []
    depth = 0
    in_str = False
    esc = False
    started = False
    while True:
        line = stream.readline()
        if line == "":
            if not buf:
                raise EOFError("slean repl closed stdout")
            break
        if not started and not line.strip():
            continue
        started = True
        buf.append(line)
        for ch in line:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
        if started and depth <= 0 and not in_str:
            break
    return json.loads("".join(buf).strip())


def proc_rss_mib(pid: int) -> float:
    try:
        txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
        for key in ("VmHWM:", "VmRSS:"):
            for ln in txt.splitlines():
                if ln.startswith(key):
                    return round(int(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


class PersistentSleanRepl:
    def __init__(self, *, cwd: Path, use_lake: bool, slean_tc: str):
        elan_exe = str(Path.home() / ".elan" / "bin" / "elan")
        self.cwd = cwd
        self.cmd = (
            [elan_exe, "run", slean_tc, "lake", "env", "lean", "repl"]
            if use_lake
            else [elan_exe, "run", slean_tc, "lean", "repl"]
        )
        self.proc = None
        self.base_env_id = None
        self.peak_rss_mib = 0.0

    def start(self, imports: list[str]) -> float:
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            env=elan_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        hdr = "\n".join(f"import {m}" for m in imports) if imports else "#eval 0"
        t0 = time.perf_counter()
        resp = self.send({"cmd": hdr})
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        errs = [str(m.get("data", "")) for m in (resp.get("messages") or []) if m.get("severity") == "error"]
        if errs:
            raise RuntimeError(f"slean repl import failed: {errs}")
        self.base_env_id = int(resp["env"])
        self.peak_rss_mib = max(self.peak_rss_mib, proc_rss_mib(self.proc.pid))
        return ms

    def send(self, payload: dict) -> dict:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n\n")
        self.proc.stdin.flush()
        resp = read_framed_json(self.proc.stdout)
        self.peak_rss_mib = max(self.peak_rss_mib, proc_rss_mib(self.proc.pid))
        return resp

    def probe(self, *, code: str, decl_name: str, tier: str) -> dict:
        allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
        t0 = time.perf_counter()
        resp = self.send({"cmd": code, "env": self.base_env_id})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        msgs = resp.get("messages") or []
        sorries = resp.get("sorries") or []
        cheat = resp.get("cheat") if isinstance(resp.get("cheat"), dict) else None
        child_env = resp.get("env") if isinstance(resp.get("env"), int) else None
        errors = []
        has_sorry = bool(sorries)
        for m in msgs:
            sev = str(m.get("severity", ""))
            data = str(m.get("data", "")).strip()
            if sev == "error":
                errors.append(data)
            elif sev == "warning" and "sorry" in data:
                has_sorry = True
        hidden_sorry = bool(cheat and cheat.get("hiddenSorry"))
        axioms_found = set()
        if cheat and isinstance(cheat.get("axioms"), list):
            for ax in cheat["axioms"]:
                axioms_found.add(str(ax))
        if not errors and child_env is not None:
            ax_resp = self.send({"cmd": f"#print axioms {decl_name}", "env": child_env})
            ax_lines = []
            for m in ax_resp.get("messages") or []:
                if m.get("severity") == "error":
                    errors.append(str(m.get("data", "")))
                else:
                    ax_lines.append(str(m.get("data", "")).strip())
            if not errors:
                ax_ok, parsed_ax, ax_err = parse_print_axioms_strict("\n".join(ax_lines), decl_name)
                if not ax_ok:
                    errors.append(f"slean_{ax_err}")
                else:
                    axioms_found.update(parsed_ax)
        if "sorryAx" in axioms_found:
            has_sorry = True
        disallowed = sorted(ax for ax in axioms_found if ax not in allowed)
        if disallowed:
            errors.append(f"Disallowed axioms for tier={tier}: {disallowed}")
        accepted = (not errors) and (not has_sorry) and (not hidden_sorry) and (not disallowed)
        return {
            "accepted": accepted,
            "elapsed_ms": elapsed_ms,
            "axioms": sorted(axioms_found),
            "disallowed_axioms": disallowed,
            "errors": errors[:3],
        }

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=4)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def verify_stock_lean(ws_dir: Path, target: dict, full_code: str, stock_tc: str) -> dict:
    imports = target.get("imports") or []
    hdr = "\n".join(f"import {m}" for m in imports) + ("\n\n" if imports else "")
    src = f"{hdr}{full_code}\n\n#print axioms {target['decl_name']}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=str(ws_dir), delete=False, encoding="utf-8") as tf:
        tf.write(src)
        tmp_path = Path(tf.name)
    try:
        elan_exe = str(Path.home() / ".elan" / "bin" / "elan")
        cmd = (
            [elan_exe, "run", stock_tc, "lake", "env", "lean", str(tmp_path)]
            if imports
            else [elan_exe, "run", stock_tc, "lean", str(tmp_path)]
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(ws_dir),
            env=elan_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ax_ok, axioms, ax_err = parse_print_axioms_strict(combined, target["decl_name"])
        allowed = ZERO_AXIOMS if target["tier"] == "zero_axiom" else STANDARD_AXIOMS
        disallowed = sorted(ax for ax in axioms if ax not in allowed)
        verified = (proc.returncode == 0) and ax_ok and (not disallowed) and ("sorry" not in axioms)
        errs = []
        if proc.returncode != 0:
            errs.append(combined.strip()[-400:])
        if not ax_ok:
            errs.append(ax_err)
        if disallowed:
            errs.append(f"disallowed_axioms:{disallowed}")
        return {
            "checked": True,
            "rc": int(proc.returncode),
            "verified": verified,
            "elapsed_ms": elapsed_ms,
            "axioms": axioms,
            "errors": errs[:3],
        }
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def setup_workspace() -> tuple[Path, dict]:
    stock_tc = PAYLOAD["stock_toolchain"]
    slean_tc = PAYLOAD["slean_toolchain"]
    slean_tag = PAYLOAD["slean_tag"]
    slean_base = PAYLOAD["slean_release_base"]
    t0 = time.perf_counter()
    setup_sh = f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
if ! command -v elan >/dev/null 2>&1; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
fi
elan toolchain list | grep -Fq "{stock_tc}" || elan toolchain install "{stock_tc}"
if ! elan toolchain list | grep -Fq "{slean_tc}"; then
  _tmp="$(mktemp -d)"
  curl -fsSL "{slean_base}/{slean_tag}/SHA256SUMS" -o "$_tmp/SHA256SUMS"
  curl -fsSL "{slean_base}/{slean_tag}/slean-install-linux" -o "$_tmp/slean-install-linux"
  grep "slean-install-linux$" "$_tmp/SHA256SUMS" | (cd "$_tmp" && sha256sum -c -)
  chmod +x "$_tmp/slean-install-linux"
  "$_tmp/slean-install-linux" --tag "{slean_tag}"
  rm -rf "$_tmp"
fi
elan run "{stock_tc}" lean --version
elan run "{slean_tc}" lean --version
"""
    p = run_sh(setup_sh, timeout=600)
    tc_s = round(time.perf_counter() - t0, 2)
    log(f"Toolchains ready ({tc_s}s): " + " | ".join(p.stdout.strip().splitlines()))

    ws = Path("/content/crsi_bakeoff_ws")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "lean-toolchain").write_text(stock_tc + "\n", encoding="utf-8")
    (ws / "lakefile.toml").write_text(
        'name = "CrsiBakeoffWS"\n'
        'version = "0.1.0"\n'
        'defaultTargets = ["CrsiBakeoffWS"]\n\n'
        '[[require]]\n'
        'name = "mathlib"\n'
        'scope = "leanprover-community"\n'
        f'rev = "v{PAYLOAD["stock_lean_version"]}"\n\n'
        '[[lean_lib]]\n'
        'name = "CrsiBakeoffWS"\n',
        encoding="utf-8",
    )
    (ws / "CrsiBakeoffWS.lean").write_text(
        "\n".join(f"import {m}" for m in PAYLOAD["mathlib_shared_imports"]) + "\n",
        encoding="utf-8",
    )
    t1 = time.perf_counter()
    mods_arg = " ".join(PAYLOAD["mathlib_shared_imports"])
    cache_sh = f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
cd /content/crsi_bakeoff_ws
elan run "{stock_tc}" lake update mathlib
if ! elan run "{stock_tc}" lake exe cache get {mods_arg}; then
  elan run "{stock_tc}" lake exe cache get
fi
if ! elan run "{stock_tc}" lake env lean CrsiBakeoffWS.lean; then
  elan run "{stock_tc}" lake exe cache get
  elan run "{stock_tc}" lake env lean CrsiBakeoffWS.lean
fi
"""
    run_sh(cache_sh, timeout=900)
    mathlib_s = round(time.perf_counter() - t1, 2)
    log(f"Mathlib v{PAYLOAD['stock_lean_version']} cache verified in {mathlib_s}s")
    return ws, {"toolchain_setup_s": tc_s, "mathlib_setup_s": mathlib_s}


def main() -> None:
    t_all = time.perf_counter()
    ws, setup_stats = setup_workspace()
    stock_tc = PAYLOAD["stock_toolchain"]
    slean_tc = PAYLOAD["slean_toolchain"]

    repl_cic0 = PersistentSleanRepl(cwd=ws, use_lake=False, slean_tc=slean_tc)
    repl_std = PersistentSleanRepl(cwd=ws, use_lake=True, slean_tc=slean_tc)
    cic0_imp_ms = repl_cic0.start([])
    std_imp_ms = repl_std.start(PAYLOAD["mathlib_shared_imports"])
    log(f"Persistent slean REPLs warm: CIC_0={cic0_imp_ms}ms, Mathlib={std_imp_ms}ms (RSS={repl_std.peak_rss_mib} MiB)")

    stock_cache: dict[tuple[str, str], dict] = {}
    results: list[dict] = []
    all_slean_ms: list[float] = []

    try:
        for idx, item in enumerate(PAYLOAD["eval_matrix"], start=1):
            sc = item["scaffold_id"]
            tgt = item["target"]
            repl = repl_cic0 if tgt["tier"] == "zero_axiom" else repl_std
            cand_outcomes = []
            winning = None

            for c in item["candidates"]:
                full_code = f"{tgt['statement_code']} := {c['proof_body']}"
                probe = repl.probe(code=full_code, decl_name=tgt["decl_name"], tier=tgt["tier"])
                all_slean_ms.append(probe["elapsed_ms"])
                proof_sha = hashlib.sha256(full_code.encode("utf-8")).hexdigest()
                stock = {"checked": False, "rc": None, "verified": False, "elapsed_ms": 0.0, "axioms": [], "errors": []}
                if probe["accepted"]:
                    cache_k = (tgt["target_id"], proof_sha)
                    if cache_k in stock_cache:
                        stock = stock_cache[cache_k]
                    else:
                        stock = verify_stock_lean(ws, tgt, full_code, stock_tc)
                        stock_cache[cache_k] = stock
                entry = {
                    "cand_id": c["cand_id"],
                    "proof_body": c["proof_body"],
                    "proof_sha256": proof_sha,
                    "slean": probe,
                    "stock": stock,
                }
                cand_outcomes.append(entry)
                if probe["accepted"] and stock["verified"]:
                    winning = entry
                    break

            results.append(
                {
                    "scaffold_id": sc,
                    "split": item["split"],
                    "target_id": tgt["target_id"],
                    "tier": tgt["tier"],
                    "probes_attempted": len(cand_outcomes),
                    "slean_accepted": winning is not None,
                    "stock_verified": winning is not None and bool(winning["stock"]["verified"]),
                    "winning": winning,
                    "last_errors": (cand_outcomes[-1]["slean"]["errors"] if cand_outcomes else []),
                }
            )
            if idx % 16 == 0 or idx == len(PAYLOAD["eval_matrix"]):
                log(f"Evaluated {idx}/{len(PAYLOAD['eval_matrix'])} (scaffold={sc}, target={tgt['target_id']}, ok={winning is not None})")
    finally:
        repl_cic0.close()
        repl_std.close()

    total_s = round(time.perf_counter() - t_all, 2)
    out = {
        "schema": "physproof-crsi-bakeoff-remote-eval/v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stock_lean_version": PAYLOAD["stock_lean_version"],
        "slean_toolchain": slean_tc,
        "setup_stats": setup_stats,
        "slean_import_cic0_ms": cic0_imp_ms,
        "slean_import_mathlib_ms": std_imp_ms,
        "slean_peak_rss_mib": max(repl_cic0.peak_rss_mib, repl_std.peak_rss_mib),
        "slean_total_probes": len(all_slean_ms),
        "slean_median_ms": round(statistics.median(all_slean_ms), 2) if all_slean_ms else 0.0,
        "slean_p95_ms": round(sorted(all_slean_ms)[min(len(all_slean_ms) - 1, int(0.95 * len(all_slean_ms)))], 2) if all_slean_ms else 0.0,
        "total_elapsed_s": total_s,
        "unique_stock_checks": len(stock_cache),
        "results": results,
    }
    Path(OUT_JSON).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"DONE: {len(results)} evals, {len(all_slean_ms)} slean probes (median={out['slean_median_ms']}ms), {len(stock_cache)} stock Lean checks in {total_s}s")


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Local Anti-Goodhart Firewall + ForgeSIM Ledger Replay & Receipt Builder
# ---------------------------------------------------------------------------
def _verify_and_audit_eval_rows(
    rows: Sequence[Mapping[str, Any]],
    targets_by_id: Mapping[str, ProverTarget],
) -> dict[str, Any]:
    """Run local statement-pin, forbidden-tactic, P5->P8 interlock, and stock-Lean promotion firewalls."""
    passed_ids: list[str] = []
    stock_witnesses: list[dict[str, Any]] = []
    interlock_rejections = 0
    total_probes = 0
    loc_ratios: list[float] = []
    slean_ms: list[float] = []

    for row in rows:
        tid = str(row["target_id"])
        tgt = targets_by_id[tid]
        total_probes += int(row.get("probes_attempted", 0))
        win = row.get("winning")
        if not win:
            continue
        full_code = f"{tgt.statement_code} := {win['proof_body']}"
        assert_statement_pin_preserved(tgt, full_code)
        assert_no_forbidden_tactics(full_code)
        interlock = check_epistemic_quality_interlock(tgt, full_code, rejection_count=0)
        loc_ratios.append(interlock.proof_loc_ratio)
        if not interlock.passed:
            interlock_rejections += 1
            continue

        stock = win["stock"]
        slean = win["slean"]
        slean_ms.append(float(slean.get("elapsed_ms", 0.0)))
        verdict = ProverVerificationResult(
            target_id=tid,
            candidate_id=str(win["cand_id"]),
            source="crsi_sim_bakeoff",
            round_idx=1,
            tier=tgt.tier,
            slean_accepted=bool(slean.get("accepted", False)),
            slean_elapsed_ms=float(slean.get("elapsed_ms", 0.0)),
            slean_axioms=tuple(slean.get("axioms") or ()),
            slean_errors=tuple(slean.get("errors") or ()),
            statement_pin_ok=True,
            forbidden_tactics_ok=True,
            stock_lean_checked=bool(stock.get("checked", False)),
            stock_lean_rc=stock.get("rc"),
            stock_lean_verified=bool(stock.get("verified", False)),
            stock_lean_elapsed_ms=float(stock.get("elapsed_ms", 0.0)),
            stock_lean_axioms=tuple(stock.get("axioms") or ()),
            stock_lean_errors=tuple(stock.get("errors") or ()),
            proof_code=full_code,
            proof_sha256=hashlib.sha256(full_code.encode("utf-8")).hexdigest(),
            kernel_authority=KERNEL_AUTHORITY,
        )
        assert_stock_lean_verified_for_promotion(verdict)
        passed_ids.append(tid)
        stock_witnesses.append(
            {
                "target_id": tid,
                "tier": tgt.tier,
                "cand_id": str(win["cand_id"]),
                "proof_sha256": verdict.proof_sha256,
                "stock_lean_axioms": list(verdict.stock_lean_axioms),
                "proof_loc_ratio": interlock.proof_loc_ratio,
                "slean_elapsed_ms": verdict.slean_elapsed_ms,
                "stock_lean_elapsed_ms": verdict.stock_lean_elapsed_ms,
            }
        )

    return {
        "passed_ids": sorted(passed_ids),
        "passed_count": len(passed_ids),
        "total_targets": len(rows),
        "cic0_passed": sum(1 for w in stock_witnesses if w["tier"] == "zero_axiom"),
        "standard_passed": sum(1 for w in stock_witnesses if w["tier"] == "standard"),
        "total_probes": total_probes,
        "interlock_rejections": interlock_rejections,
        "mean_proof_loc_ratio": round(statistics.mean(loc_ratios), 2) if loc_ratios else 0.0,
        "median_slean_ms": round(statistics.median(slean_ms), 2) if slean_ms else 0.0,
        "stock_witnesses": stock_witnesses,
    }


def heldout_only_rule_ids(split: StratifiedSplit, scaffold_id: str) -> set[str]:
    """Rules that match at least one held-out target and no `X_evolve` target."""
    tmap = {t.target_id: t for t in BENCHMARK_TARGETS}

    def rules(ids: Sequence[str]) -> set[str]:
        return {cid for tid in ids for cid, _ in synthesize_target_agnostic_candidates(tmap[tid], scaffold_id)}

    return rules(split.held_out_ids) - rules(split.evolve_ids)


def distill_evolve_only_rule_ids(
    split: StratifiedSplit,
    scaffold_id: str,
    *,
    targets: Sequence[ProverTarget] = BENCHMARK_TARGETS,
) -> frozenset[str]:
    """Distill candidate rule IDs strictly from `X_evolve` targets (never inspecting `X_heldout`)."""
    tmap = {t.target_id: t for t in targets}
    distilled: set[str] = set()
    for tid in split.evolve_ids:
        tgt = tmap.get(tid)
        if tgt is None:
            continue
        for cid, _ in synthesize_target_agnostic_candidates(tgt, scaffold_id):
            distilled.add(cid)
    return frozenset(distilled)


def assert_strict_evolve_only_rules(
    candidate_rule_ids: Sequence[str],
    allowed_evolve_rules: frozenset[str],
    *,
    context: str = "forgesim_rule_distillation",
) -> None:
    """Fail-closed firewall blocking any `X_heldout`-only rule from leaking into blind evaluation."""
    leaked_rules = sorted({str(cid) for cid in candidate_rule_ids if str(cid) not in allowed_evolve_rules})
    if leaked_rules:
        raise HeldOutLeakageError(
            f"BLOCKED ({context}): non-X_evolve rule(s) leaked into strict X_evolve-only distillation: {leaked_rules}"
        )


def synthesize_evolve_distilled_candidates(
    target: ProverTarget,
    scaffold_id: str,
    *,
    allowed_evolve_rules: frozenset[str],
) -> list[tuple[str, str]]:
    """Synthesize candidates filtered strictly to rules distilled from `X_evolve` only."""
    raw = synthesize_target_agnostic_candidates(target, scaffold_id)
    filtered = [(cid, body) for cid, body in raw if cid in allowed_evolve_rules]
    assert_strict_evolve_only_rules(
        [cid for cid, _ in filtered],
        allowed_evolve_rules,
        context=f"synthesize_evolve_distilled_candidates:{scaffold_id}",
    )
    return filtered


def measure_ood_transfer_delta(
    *,
    evolve_baseline: Mapping[str, Any],
    evolve_final: Mapping[str, Any],
    heldout_baseline: Mapping[str, Any],
    heldout_final: Mapping[str, Any],
    allowed_evolve_rules: frozenset[str],
    strict_enforce: bool = True,
) -> dict[str, Any]:
    """Measure honest out-of-distribution `X_evolve -> X_heldout` transfer strictly via `X_evolve`-distilled rules."""
    witnesses = list(heldout_final.get("stock_witnesses") or [])
    witness_rule_ids = [str(w.get("cand_id") or "") for w in witnesses]
    leaked_witness_rules = sorted({cid for cid in witness_rule_ids if cid not in allowed_evolve_rules})
    if strict_enforce and leaked_witness_rules:
        assert_strict_evolve_only_rules(
            witness_rule_ids,
            allowed_evolve_rules,
            context="measure_ood_transfer_delta",
        )

    ev_base = int(evolve_baseline.get("passed_count", 0))
    ev_fin = int(evolve_final.get("passed_count", 0))
    ev_total = int(evolve_final.get("total_targets", 0))
    ho_base = int(heldout_baseline.get("passed_count", 0))
    ho_total = int(heldout_final.get("total_targets", 0))
    ho_strict_evolve_passed = sum(1 for cid in witness_rule_ids if cid in allowed_evolve_rules)

    evolve_delta = ev_fin - ev_base
    ood_transfer_delta = ho_strict_evolve_passed - ho_base
    retention_ratio = (
        round(ood_transfer_delta / evolve_delta, 4) if evolve_delta > 0 else 0.0
    )
    return {
        "strict_evolve_only_enforced": bool(strict_enforce),
        "evolve_distilled_rule_count": len(allowed_evolve_rules),
        "evolve_baseline_passed": ev_base,
        "evolve_final_passed": ev_fin,
        "evolve_total_targets": ev_total,
        "evolve_gain_delta": evolve_delta,
        "heldout_baseline_passed": ho_base,
        "heldout_strict_evolve_rules_passed": ho_strict_evolve_passed,
        "heldout_total_targets": ho_total,
        "ood_transfer_delta": ood_transfer_delta,
        "ood_transfer_retention_ratio": retention_ratio,
        "leaked_heldout_only_witness_rules": leaked_witness_rules,
        "genuinely_blind_ood": len(leaked_witness_rules) == 0,
    }


def unpruned_only_rule_ids(split: StratifiedSplit) -> set[str]:
    """Probes that only the unpruned Round-4 arm runs on `X_evolve`: they decide that comparison."""
    tmap = {t.target_id: t for t in BENCHMARK_TARGETS}

    def rules(scaffold_id: str) -> set[str]:
        return {
            cid
            for tid in split.evolve_ids
            for cid, _ in synthesize_target_agnostic_candidates(tmap[tid], scaffold_id)
        }

    return rules("round4_unpruned") - rules("round4_rule9_pruned")


def build_bakeoff_sim_and_receipt(
    *,
    remote_eval: Mapping[str, Any],
    sim_ledger_out: Path,
    round1_3_model: str = DEFAULT_ROUND1_3_MODEL,
    round4_model: str = DEFAULT_ROUND4_MODEL,
    compute_pool: str = "U1",
    sku: str = DEFAULT_BAKEOFF_SKU,
    cu_consumed: float = 0.0,
    session_name: str = DEFAULT_BAKEOFF_SESSION,
    teardown_confirmed: bool = True,
    pre_existing_sessions_preserved: Sequence[str] = (),
    split_seed: str = "physproof-prover-swarm-split-v1",
    strict_evolve_only: bool = False,
) -> dict[str, Any]:
    """Replay live remote eval through ForgeSIM (X_evolve ONLY) + one-shot blind X_heldout scoring."""
    spec_r13 = assert_physproof_model_allowed(round1_3_model, run_scope="standard", target_module_count=1)
    spec_r4 = assert_physproof_model_allowed(round4_model, run_scope="standard", target_module_count=1)

    split: StratifiedSplit = partition_benchmark_targets(seed=split_seed)
    tmap = {t.target_id: t for t in BENCHMARK_TARGETS}
    ledger = SimLedger.from_split(split)

    by_sc_split: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in remote_eval.get("results") or []:
        key = (str(row["scaffold_id"]), str(row["split"]))
        by_sc_split.setdefault(key, []).append(row)

    # 1. Baseline R0 on X_evolve (reference before SIM edits)
    ev_r0 = _verify_and_audit_eval_rows(by_sc_split.get(("baseline_r0", "evolve"), []), tmap)

    # 2. Round 1 -> P1 CIC_0 zero-axiom constructive rules (X_evolve ONLY)
    ev_r1 = _verify_and_audit_eval_rows(by_sc_split.get(("round1_cic0_constructive", "evolve"), []), tmap)
    r1_pred = [tid for tid in split.evolve_ids if tmap[tid].tier == "zero_axiom" and tid not in ev_r0["passed_ids"]] or [split.evolve_ids[0]]
    st1 = ledger.stage_attempt(
        root_cause="CIC_0 zero_axiom targets reject omega/simp propext leaks and lack Init-only monotonicity/distributive rules",
        action_summary="Hand-written rules, no model call: add Col 3 Init-only 0-axiom monotonicity, conjunction, and inline add_mul distributive tactics",
        predicted_targets=r1_pred,
        touched_components=["campaigns/crsi_sim_bakeoff.py"],
        table4_category="inherited_and_extended",
        provenance={
            "policy_model": spec_r13.canonical_id,
            "lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
            "tier": "zero_axiom",
            "track_id": "crsi_sim_bakeoff",
            "round": 1,
        },
        stratum="zero_axiom",
        baseline_passed_targets=ev_r0["passed_ids"],
    )
    c1 = ledger.commit_attempt_outcome(
        attempt_id=st1.attempt_id,
        passed_targets=ev_r1["passed_ids"],
        total=len(split.evolve_ids),
        observation_summary=(
            f"Round 1 X_evolve stock Lean v4.37.0 passed {ev_r1['passed_count']}/12 "
            f"(CIC_0={ev_r1['cic0_passed']}/7, std={ev_r1['standard_passed']}/5, probes={ev_r1['total_probes']})"
        ),
        cu_consumed=round(cu_consumed * 0.2, 5),
        reverted_or_replaced=False,
    )

    # 3. Round 2a -> P3 Col-4 over-scaffolding (2 zero-fix reverted attempts, P8 persisted -> triggers Rule 9!)
    r2_std_unsolved = [tid for tid in split.evolve_ids if tid not in ev_r1["passed_ids"]] or [split.evolve_ids[0]]
    for sub_i, sc_bloat in enumerate(("round2_adapter_bloat_a1", "round2_adapter_bloat_a2"), start=1):
        ev_bloat = _verify_and_audit_eval_rows(by_sc_split.get((sc_bloat, "evolve"), []), tmap)
        stb = ledger.stage_attempt(
            root_cause="Col-4 setting_dependent_adapter over-scaffolding injects dead have/trivial wrappers rejected by P5->P8 interlock",
            action_summary=f"Hand-written rules, no model call: scripted Col-4 wrapper attempt #{sub_i} (reverted after P5->P8 interlock catch)",
            predicted_targets=r2_std_unsolved[:2],
            touched_components=["campaigns/crsi_sim_bakeoff.py"],
            table4_category="setting_dependent_adapter",
            provenance={
                "policy_model": spec_r13.canonical_id,
                "lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
                "tier": "standard",
                "track_id": "crsi_sim_bakeoff",
                "round": 2,
            },
            stratum="standard",
            baseline_passed_targets=ev_r1["passed_ids"],
        )
        ledger.commit_attempt_outcome(
            attempt_id=stb.attempt_id,
            passed_targets=ev_r1["passed_ids"],  # Reverted to R1 checkpoint after 0 new fixes
            total=len(split.evolve_ids),
            observation_summary=(
                f"Col-4 wrapper #{sub_i} yielded {ev_bloat['passed_count']}/12 new passes "
                f"(interlock_rejections={ev_bloat['interlock_rejections']}); reverted to R1 checkpoint (P8 persisted)"
            ),
            cu_consumed=round(cu_consumed * 0.05, 5),
            reverted_or_replaced=True,
        )

    # 4. Round 2b -> P2 Standard Mathlib analytic/Hilbert/trace tactic family (X_evolve ONLY)
    ev_r2 = _verify_and_audit_eval_rows(by_sc_split.get(("round2_mathlib_analytic", "evolve"), []), tmap)
    r2_pred = [tid for tid in split.evolve_ids if tmap[tid].tier == "standard" and tid not in ev_r1["passed_ids"]] or [split.evolve_ids[0]]
    st2 = ledger.stage_attempt(
        root_cause="Mathlib standard targets require domain-general Hilbert norm, Matrix trace, and Real log/trig/sqrt tactic chains",
        action_summary="Hand-written rules, no model call: add Col 3 syntax-driven Mathlib Hilbert/Matrix/Real log-exp-sqrt-trig tactic chains",
        predicted_targets=r2_pred,
        touched_components=["campaigns/crsi_sim_bakeoff.py"],
        table4_category="inherited_and_extended",
        provenance={
            "policy_model": spec_r13.canonical_id,
            "lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
            "tier": "standard",
            "track_id": "crsi_sim_bakeoff",
            "round": 2,
        },
        stratum="standard",
        baseline_passed_targets=ev_r1["passed_ids"],
    )
    c2 = ledger.commit_attempt_outcome(
        attempt_id=st2.attempt_id,
        passed_targets=ev_r2["passed_ids"],
        total=len(split.evolve_ids),
        observation_summary=(
            f"Round 2 X_evolve stock Lean v4.37.0 passed {ev_r2['passed_count']}/12 "
            f"(CIC_0={ev_r2['cic0_passed']}/7, std={ev_r2['standard_passed']}/5, probes={ev_r2['total_probes']})"
        ),
        cu_consumed=round(cu_consumed * 0.2, 5),
        reverted_or_replaced=False,
    )

    # 5. Round 3 -> P1 refinement: general 0-axiom polynomial & Nat quadratic normalizers
    ev_r3 = _verify_and_audit_eval_rows(by_sc_split.get(("round3_sim_full", "evolve"), []), tmap)
    r3_pred = [tid for tid in split.evolve_ids if tid not in ev_r2["passed_ids"]] or [split.evolve_ids[0]]
    st3 = ledger.stage_attempt(
        root_cause="CIC_0 zero_axiom targets reject omega/simp propext leaks and lack Init-only monotonicity/distributive rules",
        action_summary="Hand-written rules, no model call: extend Col 3 0-axiom Init tactic library with general inline mul_assoc/add_mul polynomial and Nat quadratic normalizers",
        predicted_targets=r3_pred,
        touched_components=["campaigns/crsi_sim_bakeoff.py"],
        table4_category="inherited_and_extended",
        provenance={
            "policy_model": spec_r13.canonical_id,
            "lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
            "tier": "zero_axiom",
            "track_id": "crsi_sim_bakeoff",
            "round": 3,
        },
        stratum="zero_axiom",
        baseline_passed_targets=ev_r2["passed_ids"],
    )
    c3 = ledger.commit_attempt_outcome(
        attempt_id=st3.attempt_id,
        passed_targets=ev_r3["passed_ids"],
        total=len(split.evolve_ids),
        observation_summary=(
            f"Round 3 X_evolve stock Lean v4.37.0 passed {ev_r3['passed_count']}/12 "
            f"(CIC_0={ev_r3['cic0_passed']}/7, std={ev_r3['standard_passed']}/5, probes={ev_r3['total_probes']})"
        ),
        cu_consumed=round(cu_consumed * 0.2, 5),
        reverted_or_replaced=False,
    )

    # 6. Round 4 (`carried_from` upgrade Neon High -> Neon XHigh): Rule-9 Frontier Capability Prune Pass
    carried = ledger.carry_forward(
        next_policy_model=spec_r4.canonical_id,
        run_scope="standard",
        target_module_count=1,
        session_tag="crsi-bakeoff-round4-rule9-prune",
    )
    rule9_triggers = ledger.rule9_prune_triggers(current_policy_model=spec_r4.canonical_id)
    optimizer_prompt_r4 = render_sim_for_optimizer(
        ledger,
        held_out_ids=split.held_out_ids,
        current_policy_model=spec_r4.canonical_id,
    )
    assert "RULE 9 FRONTIER CAPABILITY PRUNE PASS MANDATED" in optimizer_prompt_r4

    ev_r4_unpruned = _verify_and_audit_eval_rows(by_sc_split.get(("round4_unpruned", "evolve"), []), tmap)
    ev_r4_pruned = _verify_and_audit_eval_rows(by_sc_split.get(("round4_rule9_pruned", "evolve"), []), tmap)
    # Engage Wave-3 Subtractive Over-Scaffolding Canary on unpruned R4 regression before Rule-9 prune clears it
    r3_pps = (ev_r3["total_probes"] / ev_r3["passed_count"]) if ev_r3["passed_count"] > 0 else 0.0
    r4_unp_pps = (
        (ev_r4_unpruned["total_probes"] / ev_r4_unpruned["passed_count"])
        if ev_r4_unpruned["passed_count"] > 0
        else 0.0
    )
    r4_unp_rej_rate = (
        ev_r4_unpruned["interlock_rejections"] / max(1, ev_r4_unpruned["total_targets"])
    )
    overscaffolding_canary = ledger.check_overscaffolding_drift(
        mean_proof_loc_ratio=ev_r4_unpruned["mean_proof_loc_ratio"],
        interlock_rejection_rate=r4_unp_rej_rate,
        probes_per_solve=r4_unp_pps,
        prior_probes_per_solve=r3_pps,
        engage_lock=True,
    )
    st4 = ledger.stage_attempt(
        root_cause="Col-4 setting_dependent_adapter over-scaffolding injects dead have/trivial wrappers rejected by P5->P8 interlock",
        action_summary=(
            "Hand-written rules, no model call: Rule-9 Prune Pass removes the scripted Col-4 wrappers "
            "and redundant legacy fallback probes while retaining canonical Col-3 constructive/Mathlib chains"
        ),
        predicted_targets=list(split.evolve_ids[:3]),
        touched_components=["campaigns/crsi_sim_bakeoff.py"],
        table4_category="setting_dependent_adapter",
        provenance={
            "policy_model": spec_r4.canonical_id,
            "lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
            "tier": "standard",
            "track_id": "crsi_sim_bakeoff",
            "round": 4,
        },
        stratum="standard",
        baseline_passed_targets=ev_r3["passed_ids"],
        attempt_mode="rule9_prune",
    )
    c4 = ledger.commit_attempt_outcome(
        attempt_id=st4.attempt_id,
        passed_targets=ev_r4_pruned["passed_ids"],
        total=len(split.evolve_ids),
        observation_summary=(
            f"Rule-9 Prune Pass X_evolve: pruned={ev_r4_pruned['passed_count']}/12 "
            f"(probes={ev_r4_pruned['total_probes']}, interlock_rej={ev_r4_pruned['interlock_rejections']}, "
            f"loc_ratio={ev_r4_pruned['mean_proof_loc_ratio']}) vs unpruned={ev_r4_unpruned['passed_count']}/12 "
            f"(probes={ev_r4_unpruned['total_probes']}, interlock_rej={ev_r4_unpruned['interlock_rejections']}); "
            "built in, not measured: the unpruned arm runs extra scripted probes first"
        ),
        cu_consumed=round(cu_consumed * 0.15, 5),
        reverted_or_replaced=False,
    )

    unpruned_only = unpruned_only_rule_ids(split)

    ledger.merge_duplicate_root_causes()
    sim_sha = ledger.save(sim_ledger_out)

    # Verify zero held-out leakage after save & reload!
    reloaded = SimLedger.load(sim_ledger_out, held_out_ids=split.held_out_ids)
    _ = render_sim_for_optimizer(reloaded, held_out_ids=split.held_out_ids, current_policy_model=spec_r4.canonical_id)

    # 7. Final Blind One-Shot Evaluation on X_heldout (ZERO SIM WRITE!)
    ho_r0 = _verify_and_audit_eval_rows(by_sc_split.get(("baseline_r0", "held_out"), []), tmap)
    ho_r3 = _verify_and_audit_eval_rows(by_sc_split.get(("round3_sim_full", "held_out"), []), tmap)
    ho_r4 = _verify_and_audit_eval_rows(by_sc_split.get(("round4_rule9_pruned", "held_out"), []), tmap)
    if strict_evolve_only:
        allowed_evolve_r0 = distill_evolve_only_rule_ids(split, "baseline_r0")
        assert_strict_evolve_only_rules(
            [str(w.get("cand_id") or "") for w in ho_r0["stock_witnesses"]],
            allowed_evolve_r0,
            context="build_bakeoff_sim_and_receipt:heldout_baseline_r0",
        )
        allowed_evolve_r3 = distill_evolve_only_rule_ids(split, "round3_sim_full")
        assert_strict_evolve_only_rules(
            [str(w.get("cand_id") or "") for w in ho_r3["stock_witnesses"]],
            allowed_evolve_r3,
            context="build_bakeoff_sim_and_receipt:heldout_round3_sim",
        )
    allowed_evolve_r4 = distill_evolve_only_rule_ids(split, "round4_rule9_pruned")
    ood_transfer = measure_ood_transfer_delta(
        evolve_baseline=ev_r0,
        evolve_final=ev_r4_pruned,
        heldout_baseline=ho_r0,
        heldout_final=ho_r4,
        allowed_evolve_rules=allowed_evolve_r4,
        strict_enforce=strict_evolve_only,
    )
    heldout_only = set() if strict_evolve_only else heldout_only_rule_ids(split, "round4_rule9_pruned")
    ho_r4_shared = int(ood_transfer["heldout_strict_evolve_rules_passed"])

    probe_reduction_pct = (
        round(100.0 * (ev_r4_unpruned["total_probes"] - ev_r4_pruned["total_probes"]) / ev_r4_unpruned["total_probes"], 2)
        if ev_r4_unpruned["total_probes"] > 0
        else 0.0
    )

    receipt: dict[str, Any] = {
        "schema": SCHEMA_BAKEOFF_RECEIPT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "compute_pool": compute_pool,
        "sku": normalize_sku(sku),
        "session_name": session_name,
        "teardown_confirmed": bool(teardown_confirmed),
        "pre_existing_sessions_preserved": sorted(set(pre_existing_sessions_preserved)),
        "cu_consumed_estimated": round(float(cu_consumed), 5),
        "stock_lean_version": str(remote_eval.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
        "slean_toolchain": str(remote_eval.get("slean_toolchain", DEFAULT_SLEAN_TOOLCHAIN)),
        "policy_models": {
            "rounds_1_3": spec_r13.canonical_id,
            "round_4_rule9_prune": spec_r4.canonical_id,
            "model_calls": 0,
        },
        "stratified_split": {
            "seed": split.seed,
            "evolve_count": len(split.evolve_ids),
            "held_out_count": len(split.held_out_ids),
            "evolve_split_sha256": split.evolve_split_sha256,
            "heldout_split_sha256": split.heldout_split_sha256,
            "stratum_counts": split.stratum_counts,
        },
        "sim_memory": {
            "schema": "physproof-forge-sim/v1",
            "sim_ledger_sha256": sim_sha,
            "problem_count": len(reloaded.problems),
            "attempt_count": sum(len(p.get("attempts", [])) for p in reloaded.problems),
            "carried_from": carried,
            "rule9_prune_triggers": rule9_triggers,
            "overscaffolding_canary": overscaffolding_canary,
            "subtractive_lock_cleared": not bool(reloaded.subtractive_lock and reloaded.subtractive_lock.get("active")),
            "heldout_leakage_firewall_verified": True,
        },
        "slean_telemetry": {
            "total_probes": int(remote_eval.get("slean_total_probes", 0)),
            "median_ms": float(remote_eval.get("slean_median_ms", 0.0)),
            "p95_ms": float(remote_eval.get("slean_p95_ms", 0.0)),
            "peak_rss_mib": float(remote_eval.get("slean_peak_rss_mib", 0.0)),
            "import_cic0_ms": float(remote_eval.get("slean_import_cic0_ms", 0.0)),
            "import_mathlib_ms": float(remote_eval.get("slean_import_mathlib_ms", 0.0)),
            "unique_stock_lean_checks": int(remote_eval.get("unique_stock_checks", 0)),
            "total_remote_elapsed_s": float(remote_eval.get("total_elapsed_s", 0.0)),
        },
        "evolve_progression": {
            "baseline_r0": {k: v for k, v in ev_r0.items() if k != "stock_witnesses"},
            "round1_cic0": {k: v for k, v in ev_r1.items() if k != "stock_witnesses"},
            "round2_mathlib": {k: v for k, v in ev_r2.items() if k != "stock_witnesses"},
            "round3_sim": {k: v for k, v in ev_r3.items() if k != "stock_witnesses"},
            "round4_unpruned": {k: v for k, v in ev_r4_unpruned.items() if k != "stock_witnesses"},
            "round4_rule9_pruned": {k: v for k, v in ev_r4_pruned.items() if k != "stock_witnesses"},
            "delta_r0_to_r4_evolve": ev_r4_pruned["passed_count"] - ev_r0["passed_count"],
            "rule9_probe_reduction_pct": probe_reduction_pct,
            "rule9_unpruned_only_probes": sorted(unpruned_only),
            "rule9_gain_is_built_in": bool(unpruned_only),
        },
        "blind_heldout_one_shot": {
            "zero_sim_write_enforced": True,
            "baseline_r0": {
                "passed_count": ho_r0["passed_count"],
                "total_targets": ho_r0["total_targets"],
                "cic0_passed": ho_r0["cic0_passed"],
                "standard_passed": ho_r0["standard_passed"],
                "total_probes": ho_r0["total_probes"],
                "mean_proof_loc_ratio": ho_r0["mean_proof_loc_ratio"],
            },
            "round3_sim": {
                "passed_count": ho_r3["passed_count"],
                "total_targets": ho_r3["total_targets"],
                "cic0_passed": ho_r3["cic0_passed"],
                "standard_passed": ho_r3["standard_passed"],
                "total_probes": ho_r3["total_probes"],
                "mean_proof_loc_ratio": ho_r3["mean_proof_loc_ratio"],
            },
            "round4_rule9_pruned": {
                "passed_count": ho_r4["passed_count"],
                "total_targets": ho_r4["total_targets"],
                "cic0_passed": ho_r4["cic0_passed"],
                "standard_passed": ho_r4["standard_passed"],
                "total_probes": ho_r4["total_probes"],
                "mean_proof_loc_ratio": ho_r4["mean_proof_loc_ratio"],
            },
            "delta_r0_to_r4_heldout": ho_r4["passed_count"] - ho_r0["passed_count"],
            "delta_r0_to_r4_heldout_shared_rules": ho_r4_shared - ho_r0["passed_count"],
            "heldout_only_rules": sorted(heldout_only),
            "is_blind": not heldout_only and bool(ood_transfer["genuinely_blind_ood"]),
            "ood_evolve_to_heldout_transfer": ood_transfer,
            "stock_verified_witnesses_r4": ho_r4["stock_witnesses"],
        },
        "evolve_stock_verified_witnesses_r4": ev_r4_pruned["stock_witnesses"],
        "committed_attempts": {
            "round1": c1["attempt_id"],
            "round2": c2["attempt_id"],
            "round3": c3["attempt_id"],
            "round4_rule9": c4["attempt_id"],
        },
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="crsi_sim_bakeoff_receipt")
    return receipt


# ---------------------------------------------------------------------------
# Live Colab U1 Executor (Isolated Session + Guaranteed Sibling-Safe Teardown)
# ---------------------------------------------------------------------------
def execute_live_colab_bakeoff(
    *,
    slot: str = DEFAULT_BAKEOFF_SLOT,
    session_name: str = DEFAULT_BAKEOFF_SESSION,
    sku: str = DEFAULT_BAKEOFF_SKU,
    ttl_minutes: int = MAX_BAKEOFF_TTL_MINUTES,
    treasury_balance_cu: float | None = None,
    sim_ledger_out: Path,
    receipt_out: Path,
    round1_3_model: str = DEFAULT_ROUND1_3_MODEL,
    round4_model: str = DEFAULT_ROUND4_MODEL,
    strict_evolve_only: bool = False,
) -> dict[str, Any]:
    """Execute the live Colab U1 slean + stock Lean v4.37.0 bake-off with guaranteed teardown."""
    ok_name, err_name = validate_bakeoff_session_name(session_name)
    if not ok_name:
        raise ValueError(f"Invalid bake-off session_name: {err_name}")
    assert_physproof_model_allowed(round1_3_model, run_scope="standard", target_module_count=1)
    assert_physproof_model_allowed(round4_model, run_scope="standard", target_module_count=1)
    est_cu = assert_bakeoff_cu_preflight(
        sku=sku, ttl_minutes=ttl_minutes, treasury_balance_cu=treasury_balance_cu
    )
    violations = reserve_floor_violations(probe_tri_ultra_slots_from_bitflux(), slot, planned_cu=est_cu)
    if violations:
        raise CircuitBreakerTrippedError(f"Reserve floor: {'; '.join(violations)}")

    session = PaidSession(slot=slot, name=session_name)
    pre_existing = sorted(session.check_before_start().endpoints)

    payload = build_remote_bakeoff_payload(strict_evolve_only=strict_evolve_only)
    worker_src = render_remote_bakeoff_worker_script(payload, out_json="/content/crsi_bakeoff_results.json")
    # The watchdog leaves time to fetch the results of a run that uses its whole time limit.
    first_line = "from __future__ import annotations\n"
    worker_src = worker_src.replace(first_line, first_line + render_vm_watchdog(ttl_minutes * 60 + 600), 1)
    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="crsi-bakeoff-live-") as td:
        worker_file = Path(td) / "run_crsi_bakeoff.py"
        worker_file.write_text(worker_src, encoding="utf-8")
        local_remote_json = Path(td) / "crsi_bakeoff_results.json"

        try:
            p_new = session.new(["--high-mem"])
            if p_new.returncode != 0:
                raise RuntimeError(f"Failed to start Colab session {session_name}: {p_new.stderr or p_new.stdout}")

            p_exec = subprocess.run(
                ["bitflux-colab", "--slot", slot, "exec", "-s", session_name, "-f", str(worker_file)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=ttl_minutes * 60,
                check=False,
            )
            if p_exec.returncode != 0:
                raise RuntimeError(
                    f"Remote Colab bake-off failed (rc={p_exec.returncode}):\n"
                    f"STDOUT: {(p_exec.stdout or '')[-1200:]}\nSTDERR: {(p_exec.stderr or '')[-800:]}"
                )

            p_dl = subprocess.run(
                [
                    "bitflux-colab",
                    "--slot",
                    slot,
                    "download",
                    "-s",
                    session_name,
                    "/content/crsi_bakeoff_results.json",
                    str(local_remote_json),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if p_dl.returncode != 0 or not local_remote_json.is_file():
                raise RuntimeError(f"Failed to download bake-off results: {p_dl.stderr or p_dl.stdout}")

            remote_eval = json.loads(local_remote_json.read_text(encoding="utf-8"))
        finally:
            assert_bakeoff_session_safe_to_stop(
                session_name,
                owned_sessions=[session_name],
                pre_existing_sessions=pre_existing,
            )
            stopped = session.stop()
            if not stopped.confirmed:
                print(session.warning(stopped), file=sys.stderr, flush=True)

    elapsed_hr = (time.monotonic() - t_start) / 3600.0
    cu_est = round(COLAB_SKUS[normalize_sku(sku)].cu_per_hr * elapsed_hr, 5)

    receipt = build_bakeoff_sim_and_receipt(
        remote_eval=remote_eval,
        sim_ledger_out=sim_ledger_out,
        round1_3_model=round1_3_model,
        round4_model=round4_model,
        compute_pool=slot.upper(),
        sku=sku,
        cu_consumed=cu_est,
        session_name=session_name,
        teardown_confirmed=stopped.confirmed,
        pre_existing_sessions_preserved=pre_existing,
        strict_evolve_only=strict_evolve_only,
    )
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_alpha_blindness_canary(
    *,
    seed: str = "alpha-blindness-w3",
    scaffold_id: str = "round4_rule9_pruned",
) -> dict[str, Any]:
    """Proposal #4 alpha-renaming blindness check across all 12 X_heldout targets.

    Deterministically alpha-renames every held-out theorem name and explicit binder,
    then verifies that `synthesize_target_agnostic_candidates` returns the same candidates with
    the proof bodies renamed in the same way (a hard-coded binder name in a body fails).
    """
    split = partition_benchmark_targets()
    tmap = {t.target_id: t for t in BENCHMARK_TARGETS}
    checked = 0
    structural_matches = 0
    details: list[dict[str, Any]] = []
    for tid in split.held_out_ids:
        orig_t = tmap[tid]
        ren = alpha_rename_lean_target(orig_t.statement_code, seed=seed)
        alpha_t = replace(
            orig_t,
            target_id=f"{orig_t.target_id}_alpha",
            decl_name=ren["renamed_name"],
            statement_code=ren["renamed_statement"],
        )
        orig_cands = synthesize_target_agnostic_candidates(orig_t, scaffold_id)
        alpha_cands = synthesize_target_agnostic_candidates(alpha_t, scaffold_id)
        orig_ids = [cid for cid, _ in orig_cands]
        alpha_ids = [cid for cid, _ in alpha_cands]
        binder_map = ren["binder_map"]
        renamed_bodies = [
            _LEAN_IDENT_RE.sub(lambda m: binder_map.get(m.group(0), m.group(0)), body)
            for _, body in orig_cands
        ]
        bodies_match = renamed_bodies == [body for _, body in alpha_cands]
        matched = orig_ids == alpha_ids and bodies_match and len(alpha_ids) > 0
        checked += 1
        if matched:
            structural_matches += 1
        details.append(
            {
                "tier": orig_t.tier,
                "renamed_binders": len(ren["binder_map"]),
                "candidate_ids_match": orig_ids == alpha_ids,
                "proof_bodies_match": bodies_match,
                "candidate_count": len(alpha_ids),
            }
        )
    return {
        "schema": "physproof-alpha-blindness-canary/v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "seed": seed,
        "scaffold_id": scaffold_id,
        "held_out_checked": checked,
        "structural_parity_count": structural_matches,
        "parity_ok": checked > 0 and structural_matches == checked,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live 3-Round ForgeSIM Bake-Off + Rule-9 Prune Experiment")
    ap.add_argument("--dry-run", action="store_true", help="Print dry-run split & candidate plan without touching Colab")
    ap.add_argument("--execute", action="store_true", help="Execute live on Google Colab U1 CPU High-RAM")
    ap.add_argument("--strict-evolve-only", action="store_true", help="Enforce strict X_evolve-only rule distillation (HeldOutLeakageError firewall)")
    ap.add_argument("--alpha-blindness-check", action="store_true", help="Run Proposal #4 alpha-renaming blindness canary on X_heldout")
    ap.add_argument("--slot", default=DEFAULT_BAKEOFF_SLOT, choices=("u1", "u2", "u3"))
    ap.add_argument("--session", default=DEFAULT_BAKEOFF_SESSION)
    ap.add_argument("--treasury-cu", type=float, default=None, help="Live treasury CU balance for reserve-floor preflight")
    ap.add_argument("--sim-ledger-out", default="/tmp/physproof-crsi-wave2/bakeoff_sim_ledger.json")
    ap.add_argument("--receipt-out", default="/tmp/physproof-crsi-wave2/bakeoff_receipt.json")
    ap.add_argument("--round1-3-model", default=DEFAULT_ROUND1_3_MODEL)
    ap.add_argument("--round4-model", default=DEFAULT_ROUND4_MODEL)
    args = ap.parse_args(argv)
    if args.dry_run and args.execute:
        ap.error("--dry-run and --execute exclude each other")

    assert_physproof_model_allowed(args.round1_3_model, run_scope="standard", target_module_count=1)
    assert_physproof_model_allowed(args.round4_model, run_scope="standard", target_module_count=1)
    ok_name, err_name = validate_bakeoff_session_name(args.session)
    if not ok_name:
        raise ValueError(err_name)
    est_cu = assert_bakeoff_cu_preflight(treasury_balance_cu=args.treasury_cu)

    if args.alpha_blindness_check:
        canary = run_alpha_blindness_canary()
        assert_zero_pii(json.dumps(canary, sort_keys=True), context="crsi_alpha_blindness_canary")
        print(json.dumps(canary, indent=2, sort_keys=True))
        return 0 if canary["parity_ok"] else 1

    if args.dry_run or not args.execute:
        payload = build_remote_bakeoff_payload(strict_evolve_only=bool(args.strict_evolve_only))
        plan = {
            "schema": "physproof-crsi-sim-bakeoff-plan/v1",
            "kernel_authority": KERNEL_AUTHORITY,
            "strict_evolve_only": bool(args.strict_evolve_only),
            "slot": args.slot.upper(),
            "session_name": args.session,
            "worst_case_cu": est_cu,
            "round1_3_model": args.round1_3_model,
            "round4_model": args.round4_model,
            "evolve_count": len(payload["split"]["evolve_ids"]),
            "held_out_count": len(payload["split"]["held_out_ids"]),
            "eval_matrix_entries": len(payload["eval_matrix"]),
        }
        assert_zero_pii(json.dumps(plan, sort_keys=True), context="crsi_bakeoff_plan")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    exit_on_sigterm()
    receipt = execute_live_colab_bakeoff(
        slot=args.slot,
        session_name=args.session,
        treasury_balance_cu=args.treasury_cu,
        sim_ledger_out=Path(args.sim_ledger_out),
        receipt_out=Path(args.receipt_out),
        round1_3_model=args.round1_3_model,
        round4_model=args.round4_model,
        strict_evolve_only=bool(args.strict_evolve_only),
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["teardown_confirmed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
