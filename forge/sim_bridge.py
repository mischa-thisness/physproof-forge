#!/usr/bin/env python3
"""Bidirectional `SystemSIM <-> ForgeSIM` Pure-`CIC_0` Proof-Skeleton Bridge.

Pure Python >= 3.10 standard-library module (`schema: "physproof-sim-skeleton-bridge/v1"`,
`KERNEL_AUTHORITY == 0`):
  - The skeletons are four fixed hints (`SYSTEM_CIC0_SKELETON_TEMPLATES`). No proof is
    read from a ledger: the text of solved problems only selects which hints apply.
  - **SystemSIM -> ForgeSIM:** Selects hints by the keywords in the solved problems of a
    `physproof-system-sim/v1` ledger and imports them strictly as read-only untrusted
    candidate seeds into `ForgeSIM`'s `zero_axiom` stratum.
  - **ForgeSIM -> SystemSIM:** Selects hints the same way from a `physproof-forge-sim/v1`
    ledger (while enforcing `HeldOutLeakageError` so zero `X_heldout` targets ever cross
    the bridge).
  - Enforces fail-closed Constitutional Model Policy (`>= Gemini Neon`), TCB path
    filtering (`guards/*`, `metal/tcb/*`, `TRUST.md`, `Linter.lean`, `RootGates.lean`,
    `..`), and zero-PII scrubbing on every export and import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from forge.sim_ledger import (
    KERNEL_AUTHORITY,
    SCHEMA_FORGE_SIM,
    SimFirewallError,
    SimLedger,
    assert_sim_touched_components_allowed,
)
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_SIM_BRIDGE = "physproof-sim-skeleton-bridge/v1"
SCHEMA_SYSTEM_SIM = "physproof-system-sim/v1"

# Target-agnostic pure-CIC_0 constructive skeleton templates keyed by mathematical domain family.
# Strictly 0-axiom Init-only Lean 4.37.0 tactics (zero propext / Classical.choice / Quot.sound).
SYSTEM_CIC0_SKELETON_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "skeleton_id": "sys_cic0_nat_add_mul_comm_fold",
        "domain_family": "modular_fold_arithmetic",
        "trigger_keywords": ("p61", "mod", "fold", "mul", "add", "mont", "reduce", "arith"),
        "axiom_tier": "zero_axiom",
        "tactic_kind": "constructive_ring_fold",
        "description": "Zero-axiom distributive fold helper (x + y) * z = x * z + y * z via Nat.mul_comm & Nat.mul_add without propext.",
    },
    {
        "skeleton_id": "sys_cic0_nat_monotone_mul_add_chain",
        "domain_family": "bounded_interval_monotonicity",
        "trigger_keywords": ("bound", "interval", "le", "monotone", "crown", "wcet", "arena", "q411"),
        "axiom_tier": "zero_axiom",
        "tactic_kind": "constructive_le_chain",
        "description": "Zero-axiom Nat.add_le_add / Nat.mul_le_mul_left / Nat.mul_le_mul_right chaining for affine & interval bounds.",
    },
    {
        "skeleton_id": "sys_cic0_bitvec_const_time_decide",
        "domain_family": "bitvec_const_time_identity",
        "trigger_keywords": ("ct_", "bitvec", "xor", "mask", "select", "eq64", "keccak", "chacha", "poly1305"),
        "axiom_tier": "zero_axiom",
        "tactic_kind": "constructive_bitvec_decide",
        "description": "Zero-axiom BitVec/Int constant-time equivalence via decide / rfl / Nat.le_of_ble_eq_true without native_decide.",
    },
    {
        "skeleton_id": "sys_cic0_quadratic_order_cases",
        "domain_family": "quadratic_dominance_cases",
        "trigger_keywords": ("quad", "square", "gram", "am_gm", "sylvester", "ineq", "sub"),
        "axiom_tier": "zero_axiom",
        "tactic_kind": "constructive_le_total_split",
        "description": "Zero-axiom Nat.le_total + Nat.exists_eq_add_of_le case split eliminating subtraction in quadratic inequalities.",
    },
)


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _assert_bridge_components_safe(components: Sequence[str]) -> tuple[str, ...]:
    """Fail-closed TCB firewall across bridged SystemSIM/ForgeSIM component paths."""
    if not components:
        return ()
    return assert_sim_touched_components_allowed(components)


def _has_keyword(keyword: str, haystack: str) -> bool:
    """Whole words (or their plural) only: `mod` is in `p61_mod_reduce`, not in `module`. A keyword ending in `_` is a prefix."""
    end = "" if keyword.endswith("_") else r"s?(?![a-z0-9])"
    return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}{end}", haystack) is not None


def _match_skeletons(corpus_tokens: Sequence[str]) -> list[dict[str, Any]]:
    haystack = " ".join(corpus_tokens).lower()
    extracted: list[dict[str, Any]] = []
    for tmpl in SYSTEM_CIC0_SKELETON_TEMPLATES:
        matched_kw = [kw for kw in tmpl["trigger_keywords"] if _has_keyword(kw, haystack)]
        if matched_kw:
            extracted.append(
                {
                    "skeleton_id": tmpl["skeleton_id"],
                    "domain_family": tmpl["domain_family"],
                    "axiom_tier": tmpl["axiom_tier"],
                    "tactic_kind": tmpl["tactic_kind"],
                    "description": tmpl["description"],
                    "matched_keywords": matched_kw,
                    "read_only_seed": True,
                }
            )
    return extracted


def extract_system_sim_cic0_skeletons(
    system_sim_path: Path,
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Select the fixed pure-`CIC_0` skeleton hints that match the solved problems of a `SystemSIM` ledger."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    raw = system_sim_path.read_text(encoding="utf-8")
    assert_zero_pii(raw, context=f"sim_bridge_read:{system_sim_path.name}")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_SYSTEM_SIM:
        raise SimFirewallError(
            f"Invalid SystemSIM schema: {doc.get('schema') if isinstance(doc, dict) else None!r}"
        )
    if doc.get("kernel_authority") != KERNEL_AUTHORITY:
        raise SimFirewallError(f"Invalid SystemSIM kernel_authority: {doc.get('kernel_authority')!r}")

    origin_sha = _sha256_obj(doc)
    corpus_tokens: list[str] = []
    verified_attempts = 0
    for prob in doc.get("problems") or []:
        if not isinstance(prob, dict):
            continue
        verified_before = verified_attempts
        for att in prob.get("attempts") or []:
            if not isinstance(att, dict):
                continue
            touched = att.get("touched_components") or []
            if touched:
                _assert_bridge_components_safe([str(c) for c in touched])
            out = att.get("outcome") or {}
            if out.get("fixed") or int(out.get("passed", 0)) > 0:
                verified_attempts += 1
                corpus_tokens.append(str(att.get("action") or ""))
                corpus_tokens.append(str(att.get("observation") or ""))
                corpus_tokens.extend(str(t) for t in (out.get("fixed") or []))
        if verified_attempts > verified_before:
            corpus_tokens.append(str(prob.get("root_cause") or ""))

    extracted = _match_skeletons(corpus_tokens)

    bundle: dict[str, Any] = {
        "schema": SCHEMA_SIM_BRIDGE,
        "direction": "system_sim_to_forge_sim",
        "kernel_authority": KERNEL_AUTHORITY,
        "policy_model": spec.canonical_id,
        "origin_schema": SCHEMA_SYSTEM_SIM,
        "origin_ledger_sha256": origin_sha,
        "verified_source_attempts": verified_attempts,
        "skeleton_count": len(extracted),
        "skeletons": extracted,
    }
    bundle["bundle_sha256"] = _sha256_obj(bundle)
    assert_zero_pii(json.dumps(bundle, sort_keys=True), context="sim_bridge_export_system")
    return bundle


def extract_forge_sim_cic0_skeletons(
    forge_sim_path: Path,
    *,
    held_out_ids: Iterable[str] = (),
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Reverse bridge (`ForgeSIM -> SystemSIM`): select matching `CIC_0` hints with zero held-out leakage."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    ledger = SimLedger.load(forge_sim_path, held_out_ids=held_out_ids)

    corpus_tokens: list[str] = []
    verified_attempts = 0
    for prob in ledger.problems:
        if str(prob.get("stratum", "")).strip() not in ("zero_axiom", "default", ""):
            continue
        verified_before = verified_attempts
        for att in prob.get("attempts") or []:
            touched = att.get("touched_components") or []
            if touched:
                _assert_bridge_components_safe([str(c) for c in touched])
            out = att.get("outcome") or {}
            if out.get("fixed"):
                verified_attempts += 1
                corpus_tokens.append(str(att.get("action") or ""))
                corpus_tokens.append(str(att.get("observation") or ""))
        if verified_attempts > verified_before:
            corpus_tokens.append(str(prob.get("root_cause") or ""))

    # The bundle holds only fixed text, so the ledger text that selects the hints is checked as well.
    ledger._assert_no_held_out_name(" ".join(corpus_tokens), field_name="ForgeSIM->SystemSIM export source text")
    extracted = _match_skeletons(corpus_tokens)

    bundle: dict[str, Any] = {
        "schema": SCHEMA_SIM_BRIDGE,
        "direction": "forge_sim_to_system_sim",
        "kernel_authority": KERNEL_AUTHORITY,
        "policy_model": spec.canonical_id,
        "origin_schema": SCHEMA_FORGE_SIM,
        "origin_ledger_sha256": ledger.ledger_sha256(),
        "verified_source_attempts": verified_attempts,
        "skeleton_count": len(extracted),
        "skeletons": extracted,
    }
    ledger._assert_no_held_out_name(json.dumps(bundle, sort_keys=True), field_name="ForgeSIM->SystemSIM bridge export")
    bundle["bundle_sha256"] = _sha256_obj(bundle)
    assert_zero_pii(json.dumps(bundle, sort_keys=True), context="sim_bridge_export_forge")
    return bundle


def import_skeletons_into_forge_sim(
    bridge_bundle: Mapping[str, Any],
    ledger: SimLedger,
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    lean_version: str = "4.37.0",
    round_num: int = 1,
    target_id: str | None = None,
    touched_components: Sequence[str] = ("forge/sim_bridge.py", "campaigns/crsi_sim_bakeoff.py"),
) -> dict[str, Any]:
    """Import a read-only `SystemSIM` pure-`CIC_0` skeleton bundle into `ForgeSIM`."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    if bridge_bundle.get("schema") != SCHEMA_SIM_BRIDGE:
        raise SimFirewallError(f"Invalid bridge bundle schema: {bridge_bundle.get('schema')!r}")
    if bridge_bundle.get("kernel_authority") != KERNEL_AUTHORITY:
        raise SimFirewallError(f"Invalid bridge bundle kernel_authority: {bridge_bundle.get('kernel_authority')!r}")
    clean_components = _assert_bridge_components_safe(touched_components)

    # Check held-out leakage across entire incoming bundle
    bundle_text = json.dumps(bridge_bundle, sort_keys=True)
    assert_zero_pii(bundle_text, context="sim_bridge_import")
    ledger._assert_no_held_out_name(bundle_text, field_name="incoming SystemSIM bridge bundle")

    skeletons = bridge_bundle.get("skeletons") or []
    if not isinstance(skeletons, list) or not skeletons:
        raise SimFirewallError("Bridge bundle contains no pure-CIC_0 skeletons to import.")

    evolve_target = (target_id or "").strip()
    if not evolve_target:
        evolve_target = sorted(ledger._evolve_ids)[0] if ledger._evolve_ids else "cic0_skeleton_seed"

    skel_ids = [str(s.get("skeleton_id") or "") for s in skeletons if isinstance(s, dict)]
    staged = ledger.stage_attempt(
        root_cause="Cross-layer CIC_0 proof-skeleton seeding from verified SystemSIM ledger",
        action_summary=(
            f"Imported {len(skel_ids)} read-only pure-CIC_0 skeletons ({', '.join(skel_ids)}) "
            f"from SystemSIM sha={str(bridge_bundle.get('origin_ledger_sha256') or '')[:12]}"
        ),
        predicted_targets=[evolve_target],
        touched_components=clean_components,
        table4_category="inherited_and_extended",
        provenance={
            "policy_model": spec.canonical_id,
            "lean_version": lean_version,
            "tier": "zero_axiom",
            "track_id": "T3_sim_bridge",
            "round": max(1, int(round_num)),
        },
        stratum="zero_axiom",
        baseline_passed_targets=[],
    )
    rec = ledger.commit_attempt_outcome(
        attempt_id=staged.attempt_id,
        passed_targets=[],
        total=0,
        observation_summary=(
            f"Read-only SystemSIM->ForgeSIM skeleton seed registered, no proof was tried "
            f"(bundle_sha={str(bridge_bundle.get('bundle_sha256') or '')[:12]}, count={len(skel_ids)})"
        ),
        cu_consumed=0.0,
    )
    ledger.merge_duplicate_root_causes()
    return {
        "schema": SCHEMA_SIM_BRIDGE,
        "kernel_authority": KERNEL_AUTHORITY,
        "imported_skeleton_ids": skel_ids,
        "problem_id": staged.problem_id,
        "attempt_id": rec["attempt_id"],
        "origin_ledger_sha256": str(bridge_bundle.get("origin_ledger_sha256") or ""),
        "forge_sim_ledger_sha256": ledger.ledger_sha256(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bidirectional SystemSIM <-> ForgeSIM pure-CIC_0 skeleton bridge.")
    ap.add_argument("--system-sim", default="", help="Path to SystemSIM JSON ledger (source for System->Forge)")
    ap.add_argument("--forge-sim", default="", help="Path to ForgeSIM JSON ledger (target or source for Forge->System)")
    ap.add_argument("--direction", choices=("system_to_forge", "forge_to_system"), default="system_to_forge")
    ap.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL)
    ap.add_argument("--out", default="", help="Optional output path for bridge bundle JSON")
    args = ap.parse_args(argv)

    if args.direction == "system_to_forge":
        if not args.system_sim:
            ap.error("--system-sim is required for direction=system_to_forge")
        bundle = extract_system_sim_cic0_skeletons(Path(args.system_sim), policy_model=args.policy_model)
        result: dict[str, Any] = {"bundle": bundle}
        if args.forge_sim:
            fp = Path(args.forge_sim)
            ledger = SimLedger.load(fp) if fp.is_file() else SimLedger()
            result["import_receipt"] = import_skeletons_into_forge_sim(
                bundle, ledger, policy_model=args.policy_model
            )
            ledger.save(fp)
    else:
        if not args.forge_sim:
            ap.error("--forge-sim is required for direction=forge_to_system")
        bundle = extract_forge_sim_cic0_skeletons(Path(args.forge_sim), policy_model=args.policy_model)
        result = {"bundle": bundle}

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
