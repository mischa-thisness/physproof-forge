#!/usr/bin/env python3
"""Real-Corpus Frontier Axiom & Non-Permanent `sorry` Burndown CRSI Harness (`Proposal #2`).

Pure Python >= 3.10 standard-library module (`schema: "physproof-frontier-burndown-sim/v1"`,
`KERNEL_AUTHORITY == 0`, `trust_tier == "class_c_empirical_unverified_by_kernel"`):
  1. Parses `PhysProof/Validation/PermanentSorryRegistry.lean` (`permanentSorryModules`)
     and **hard-excludes every protected permanent-by-design `sorry` module** fail-closed
     (`ProtectedPermanentSorryError`).
  2. Scans `PhysProof/` for every real non-permanent open `sorry` theorem and live project
     `axiom` declaration (stripping block/line comments and ignoring `assert_no_sorry`
     commands, string literals, and `Validation/` / `Util/` harness internals).
  3. Partitions the real open frontier via `forge.sim_ledger.partition_evolve_heldout` into
     a deterministic SHA-256 stratified 50/50 `X_evolve` / `X_heldout` split, seeds a
     zero-PII `ForgeSIM` ledger under Constitutional Model Policy (`>= Gemini Neon`),
     and computes `cu_per_discharge` + honest `P8` saturation obstructions.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from forge.sim_ledger import (
    KERNEL_AUTHORITY,
    SimFirewallError,
    SimLedger,
    StratifiedSplit,
    partition_evolve_heldout,
)
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_FRONTIER_BURNDOWN = "physproof-frontier-burndown-sim/v1"
TRUST_TIER_CLASS_C = "class_c_empirical_unverified_by_kernel"

MIN_PROTECTED_PERMANENT_SORRY_MODULES: int = 11
CLASSIFICATION_OPEN_FRONTIER: str = "open_frontier"
CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL: str = "open_manuscript_level"

# Open manuscript-level research targets (outside PermanentSorryRegistry.lean,
# honestly classified as manuscript-level open targets rather than routine proof debt).
OPEN_MANUSCRIPT_SORRY_MODULES: frozenset[str] = frozenset(
    {
        "PhysProof.Targets.Grid.GridAreaLaw",
    }
)

_PERM_MOD_RE = re.compile(r"`(PhysProof(?:\.[A-Za-z0-9_']+)+)")
_DECL_START_RE = re.compile(
    r"^\s*(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+)?(theorem|lemma|axiom)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
_SORRY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])")
_EXCLUDED_INFRA_PREFIXES: tuple[str, ...] = (
    "PhysProof/Validation/",
    "PhysProof/Util/",
    "PhysProof/Axioms/",
    "PhysProof/Linter.lean",
)


class ProtectedPermanentSorryError(SimFirewallError):
    """Fail-closed exception raised if any protected permanent-sorry module is targeted."""


@dataclass(frozen=True)
class FrontierObligation:
    target_id: str
    module: str
    rel_path: str
    decl_name: str
    kind: str  # "open_sorry" | "live_axiom"
    domain: str
    line_no: int
    stratum: str
    classification: str = CLASSIFICATION_OPEN_FRONTIER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_frontier_obligation(module_name: str, kind: str) -> str:
    """Classify open frontier obligations honestly without conflating manuscript targets with proof debt."""
    mod = str(module_name or "").strip()
    if kind == "open_sorry" and mod in OPEN_MANUSCRIPT_SORRY_MODULES:
        return CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL
    return CLASSIFICATION_OPEN_FRONTIER


def _strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean line/block comments and string literals while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_permanent_sorry_registry(physproof_dir: Path) -> frozenset[str]:
    """Read `PhysProof/Validation/PermanentSorryRegistry.lean` and return protected module names."""
    reg_path = physproof_dir / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean"
    if not reg_path.is_file():
        raise ProtectedPermanentSorryError(f"Missing PermanentSorryRegistry.lean under {physproof_dir}")
    src = _strip_lean_comments_and_strings(reg_path.read_text(encoding="utf-8"))
    m = re.search(
        r"(?:meta\s+)?def\s+permanentSorryModules\s*:\s*List\s+(?:Lean\.)?Name\s*:=\s*\[(.*?)\]",
        src,
        re.S,
    )
    if not m:
        raise ProtectedPermanentSorryError("Could not parse permanentSorryModules list.")
    body = m.group(1)
    raw_mods = _PERM_MOD_RE.findall(body)
    mods = frozenset(raw_mods)
    if len(raw_mods) != len(mods):
        raise ProtectedPermanentSorryError(
            "Tampered PermanentSorryRegistry.lean: duplicate module entries in permanentSorryModules."
        )
    if len(mods) < MIN_PROTECTED_PERMANENT_SORRY_MODULES:
        raise ProtectedPermanentSorryError(
            f"Expected >= {MIN_PROTECTED_PERMANENT_SORRY_MODULES} protected permanent-sorry modules, parsed {len(mods)}."
        )
    residual = re.sub(r"[\s,]+", "", _PERM_MOD_RE.sub("", body))
    if residual:
        raise ProtectedPermanentSorryError(
            f"Tampered PermanentSorryRegistry.lean: unexpected tokens inside permanentSorryModules ({residual[:64]!r})."
        )
    return mods


def assert_not_protected_permanent_sorry(
    module_name: str,
    protected_modules: frozenset[str],
) -> None:
    """Fail-closed guard preventing any CRSI campaign from touching protected permanent sorrys."""
    mod = str(module_name or "").strip()
    if mod in protected_modules:
        raise ProtectedPermanentSorryError(
            f"BLOCKED: {mod!r} is registered in PermanentSorryRegistry.lean and may NEVER be discharged without explicit approval."
        )


def _rel_path_to_module(rel_path: str) -> str:
    return rel_path[:-5].replace("/", ".") if rel_path.endswith(".lean") else rel_path.replace("/", ".")


def _domain_of_module(module_name: str) -> str:
    parts = module_name.split(".")
    return parts[1] if len(parts) >= 2 else "Core"


def scan_real_corpus_frontier(physproof_dir: Path) -> dict[str, Any]:
    """Scan `PhysProof/` for all real non-permanent `sorry`s and live project `axiom`s."""
    protected_modules = parse_permanent_sorry_registry(physproof_dir)
    obligations: list[FrontierObligation] = []
    excluded_protected_hits = 0

    for lf in sorted((physproof_dir / "PhysProof").rglob("*.lean")):
        rel = lf.relative_to(physproof_dir).as_posix()
        if any(rel == pref or rel.startswith(pref) for pref in _EXCLUDED_INFRA_PREFIXES):
            continue
        mod_name = _rel_path_to_module(rel)
        domain = _domain_of_module(mod_name)
        clean_lines = _strip_lean_comments_and_strings(lf.read_text(encoding="utf-8", errors="replace")).splitlines()

        current_decl_kind = ""
        current_decl_name = ""
        current_decl_line = 0
        seen_sorry_for_decl = False

        for lineno, line in enumerate(clean_lines, start=1):
            m = _DECL_START_RE.match(line)
            if m:
                current_decl_kind, current_decl_name = m.group(1), m.group(2)
                current_decl_line = lineno
                seen_sorry_for_decl = False
                if current_decl_kind == "axiom":
                    tid = f"axiom::{mod_name}::{current_decl_name}"
                    obligations.append(
                        FrontierObligation(
                            target_id=tid,
                            module=mod_name,
                            rel_path=rel,
                            decl_name=current_decl_name,
                            kind="live_axiom",
                            domain=domain,
                            line_no=lineno,
                            stratum=f"live_axiom:{domain}",
                        )
                    )
                    continue
            if _SORRY_TOKEN_RE.search(line):
                if mod_name in protected_modules:
                    excluded_protected_hits += 1
                    continue
                if current_decl_kind in ("theorem", "lemma") and current_decl_name and not seen_sorry_for_decl:
                    seen_sorry_for_decl = True
                    tid = f"sorry::{mod_name}::{current_decl_name}"
                    obligations.append(
                        FrontierObligation(
                            target_id=tid,
                            module=mod_name,
                            rel_path=rel,
                            decl_name=current_decl_name,
                            kind="open_sorry",
                            domain=domain,
                            line_no=current_decl_line or lineno,
                            stratum=f"open_sorry:{domain}",
                            classification=classify_frontier_obligation(mod_name, "open_sorry"),
                        )
                    )

    # Deduplicate by target_id deterministically
    uniq_by_id: dict[str, FrontierObligation] = {}
    for ob in obligations:
        uniq_by_id.setdefault(ob.target_id, ob)
    ordered = [uniq_by_id[k] for k in sorted(uniq_by_id.keys())]

    # Double-check zero protected permanent sorrys survived into open_sorry list
    for ob in ordered:
        if ob.kind == "open_sorry":
            assert_not_protected_permanent_sorry(ob.module, protected_modules)

    open_sorrys = [o for o in ordered if o.kind == "open_sorry"]
    open_manuscript_sorrys = [
        o for o in open_sorrys if o.classification == CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL
    ]
    live_axioms = [o for o in ordered if o.kind == "live_axiom"]
    return {
        "protected_permanent_modules": sorted(protected_modules),
        "protected_permanent_count": len(protected_modules),
        "excluded_protected_sorry_hits": excluded_protected_hits,
        "open_sorry_count": len(open_sorrys),
        "open_manuscript_sorry_count": len(open_manuscript_sorrys),
        "open_manuscript_sorry_modules": sorted({o.module for o in open_manuscript_sorrys}),
        "open_manuscript_obligations": [o.target_id for o in open_manuscript_sorrys],
        "live_axiom_count": len(live_axioms),
        "total_frontier_count": len(ordered),
        "obligations": ordered,
    }


def build_frontier_burndown_plan(
    physproof_dir: Path,
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    seed: str = "physproof-frontier-burndown-v1",
    sim_ledger_out: Path | None = None,
) -> dict[str, Any]:
    """Build stratified `X_evolve`/`X_heldout` frontier burndown plan + `ForgeSIM` ledger."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    scan = scan_real_corpus_frontier(physproof_dir)
    obligations: list[FrontierObligation] = scan["obligations"]
    if not obligations:
        raise SimFirewallError("No open frontier obligations discovered in PhysProof.")

    split: StratifiedSplit = partition_evolve_heldout(obligations, seed=seed)
    ledger = SimLedger.from_split(split)

    # Seed Round-1 baseline frontier census into ForgeSIM on X_evolve ONLY (held_out strictly blind)
    evolve_obs = [o for o in obligations if o.target_id in set(split.evolve_ids)]
    by_domain: dict[str, list[str]] = {}
    for o in evolve_obs:
        by_domain.setdefault(o.stratum, []).append(o.target_id)

    for stratum, tids in sorted(by_domain.items()):
        staged = ledger.stage_attempt(
            root_cause=f"Real-corpus open frontier stratum {stratum} ({len(tids)} evolve obligations)",
            action_summary=f"Baseline frontier registration for {stratum} (0 permanent sorrys touched)",
            predicted_targets=tids,
            touched_components=["campaigns/axiom_burndown_sim.py"],
            table4_category="reused_directly",
            provenance={
                "policy_model": spec.canonical_id,
                "lean_version": "4.37.0",
                "tier": "frontier_burndown",
                "track_id": "T2_axiom_burndown",
                "round": 1,
            },
            stratum=stratum,
            baseline_passed_targets=[],
        )
        ledger.commit_attempt_outcome(
            attempt_id=staged.attempt_id,
            passed_targets=[],
            total=len(tids),
            observation_summary=f"Baseline census registered {len(tids)} evolve targets in {stratum}; awaiting Colab slean+stock discharge.",
            cu_consumed=0.0,
            reverted_or_replaced=False,
        )

    ledger_sha = ledger.save(sim_ledger_out) if sim_ledger_out else ledger.ledger_sha256()
    report: dict[str, Any] = {
        "schema": SCHEMA_FRONTIER_BURNDOWN,
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy_model": spec.canonical_id,
        "protected_permanent_count": scan["protected_permanent_count"],
        "excluded_protected_sorry_hits": scan["excluded_protected_sorry_hits"],
        "open_sorry_count": scan["open_sorry_count"],
        "open_manuscript_sorry_count": scan["open_manuscript_sorry_count"],
        "open_manuscript_sorry_modules": scan["open_manuscript_sorry_modules"],
        "live_axiom_count": scan["live_axiom_count"],
        "total_frontier_count": scan["total_frontier_count"],
        "stratified_split": {
            "seed": split.seed,
            "evolve_count": len(split.evolve_ids),
            "held_out_count": len(split.held_out_ids),
            "evolve_split_sha256": split.evolve_split_sha256,
            "heldout_split_sha256": split.heldout_split_sha256,
            "stratum_counts": split.stratum_counts,
        },
        "evolve_sample_targets": [o.to_dict() for o in evolve_obs[:10]],
        "sim_ledger_sha256": ledger_sha,
        "discharges_verified": 0,
        "cu_consumed": 0.0,
        "cu_per_discharge": None,
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="frontier_burndown_plan")
    return report


def record_frontier_discharge_outcome(
    ledger: SimLedger,
    *,
    obligation: FrontierObligation,
    protected_modules: frozenset[str],
    discharged: bool,
    stock_lean_rc: int,
    root_gates_passed: bool,
    blind_audit_passed: bool,
    cu_consumed: float,
    first_unjustified_step: str = "none",
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    round_num: int = 2,
) -> dict[str, Any]:
    """Record a real-corpus frontier attempt into ForgeSIM with fail-closed kernel & audit gates."""
    assert_not_protected_permanent_sorry(obligation.module, protected_modules)
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    # Promotion requires ALL THREE: stock Lean rc==0, RootGates PASS, and blind 3-mode /lean-audit PASS
    verified_discharge = bool(discharged and stock_lean_rc == 0 and root_gates_passed and blind_audit_passed)
    staged = ledger.stage_attempt(
        root_cause=f"Frontier obligation {obligation.target_id} ({obligation.kind})",
        action_summary=f"Colab slean+stock Lean v4.37.0 discharge attempt for {obligation.module}.{obligation.decl_name}",
        predicted_targets=[obligation.target_id],
        touched_components=["campaigns/axiom_burndown_sim.py"],
        table4_category="inherited_and_extended",
        provenance={
            "policy_model": spec.canonical_id,
            "lean_version": "4.37.0",
            "tier": "frontier_burndown",
            "track_id": "T2_axiom_burndown",
            "round": max(1, int(round_num)),
        },
        stratum=obligation.stratum,
        baseline_passed_targets=[],
    )
    obs = (
        f"VERIFIED_DISCHARGE stock_rc=0 root_gates=PASS blind_audit=PASS cu={cu_consumed:.5f}"
        if verified_discharge
        else f"SATURATED_OBSTRUCTION stock_rc={stock_lean_rc} root_gates={root_gates_passed} "
        f"blind_audit={blind_audit_passed} first_unjustified_step={first_unjustified_step}"
    )
    rec = ledger.commit_attempt_outcome(
        attempt_id=staged.attempt_id,
        passed_targets=[obligation.target_id] if verified_discharge else [],
        total=1,
        observation_summary=obs,
        cu_consumed=cu_consumed,
        reverted_or_replaced=not verified_discharge,
    )
    return {
        "target_id": obligation.target_id,
        "verified_discharge": verified_discharge,
        "attempt_id": rec["attempt_id"],
        "cu_consumed": round(float(cu_consumed), 6),
        "cu_per_discharge": round(float(cu_consumed), 6) if verified_discharge else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Real-corpus PhysProof open frontier (non-permanent sorry + live axiom) CRSI planner."
    )
    ap.add_argument("--physproof-dir", required=True, help="Path to mischa-thisness/PhysProof checkout")
    ap.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL)
    ap.add_argument("--sim-ledger-out", default="", help="Optional output path for ForgeSIM ledger JSON")
    ap.add_argument("--out", default="", help="Optional output path for burndown plan JSON")
    args = ap.parse_args(argv)

    rep = build_frontier_burndown_plan(
        Path(args.physproof_dir),
        policy_model=args.policy_model,
        sim_ledger_out=Path(args.sim_ledger_out) if args.sim_ledger_out else None,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
