#!/usr/bin/env python3
"""Automated Blind `/lean-audit` -> `P5->P8` Interlock & `ForgeSIM` Distiller.

Pure Python >= 3.10 standard-library module (`schema: "physproof-audit-distiller/v1"`,
`KERNEL_AUTHORITY == 0`):
  1. Ingests structured blind `/lean-audit` JSON outputs (`blind_lean_audit_workflow.py`)
     and signed `#journal` chronicle `adversarial_audit_catches` (`chronicle/milestones.json`).
  2. Filters fail-closed to actionable `critical` / `high` findings (`DISTILLABLE_SEVERITIES`),
     validates `>= Gemini Neon` provenance via `guards.model_policy`, enforces the
     `ForgeSIM` TCB firewall (`assert_sim_touched_components_allowed`), and scrubs zero-PII.
  3. Runs the live `$0` check `forge.prover_swarm.check_epistemic_quality_interlock` on the Lean code
     the audit rejected (`rejected_code`): `covered_by_interlock` only if that check rejects it too,
     otherwise (also when a catch carries no code) `open_interlock_gap`. Keyword matches in the prose
     are kept as a hint (`matched_rules`) and never count as coverage.
  4. Compiles every catch into a deterministic `ForgeSIM` problem/attempt record (`P8`
     failure persistence: `fixed=[]` while unmitigated, `fixed=[target_id]` once a `$0`
     interlock check + fixture + `guard_mutation.py` mutant covers it), followed by
     `merge_duplicate_root_causes()`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from forge.sim_ledger import (
    KERNEL_AUTHORITY,
    SimFirewallError,
    SimLedger,
    assert_sim_touched_components_allowed,
)
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_AUDIT_DISTILLER = "physproof-audit-distiller/v1"
DISTILLABLE_SEVERITIES: frozenset[str] = frozenset({"critical", "high"})

_VERDICT_TO_SEVERITY: dict[str, str] = {
    "REJECT_SOUNDNESS_BYPASS": "critical",
    "PROTECTED_SORRY_VIOLATION": "critical",
    "REJECT_VACUOUS": "critical",
    "REJECT_WEAKENED": "high",
    "REJECT_WARRANT_EMPTY": "high",
    "ESCALATE_SEMANTIC_SATURATION": "medium",
    "PASS": "info",
}

# Prose keywords hinting at one of the deterministic $0 interlock rules already implemented in `forge/prover_swarm.py`
# (`check_epistemic_quality_interlock` + `assert_no_forbidden_tactics` + `assert_statement_pin_preserved`).
INTERLOCK_RULE_SIGNATURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unused_underscore_hyp",
        re.compile(r"(?:_[- ]?(?:prefixed|binder|silenc|hyp)|unusedPhysicsHyp|unused\s+phys)", re.I),
    ),
    (
        "universe_bump",
        re.compile(r"(?:Type\*|bumped[- ]?universe|multi[- ]?param.*universe|universe\s+level)", re.I),
    ),
    (
        "vacuous_log_zero_or_false",
        re.compile(r"(?:Real\.logb\s+2\s+0|Nernst|eps\s*=\s*0|vacuous|unsatisfiable|False\s+from)", re.I),
    ),
    (
        "sorry_or_admit_stub",
        re.compile(r"(?:\bsorry\b|\badmit\b|sorry[- ]?stub|protected\s+sorry)", re.I),
    ),
    (
        "cic0_classical_or_propext_leak",
        re.compile(r"(?:propext|Classical\.choice|overlapping.*match|CIC_?0.*leak|tierZeroHygiene|add_left_cancel)", re.I),
    ),
    (
        "provenance_or_env_contamination",
        re.compile(r"(?:LD_PRELOAD|precompileModules|radcomOptions|TuringSimulation|SpecFloat|native_decide)", re.I),
    ),
    (
        "dead_have_or_loc_bloat",
        re.compile(r"(?:dead\s+have|LOC\s+bloat|over[- ]?scaffold|forbidden[- ]?tactic|Matrix\.trace)", re.I),
    ),
    (
        "nan_or_origin_or_guard_bypass",
        re.compile(r"(?:NaN\s+fail[- ]?open|origin\s+allowlist|GuardMutant|MutantSpec|P5\s*->\s*P8)", re.I),
    ),
)


def _live_interlock_findings(catch: Mapping[str, Any]) -> list[str]:
    """Findings of the live `$0` interlock on the code the audit rejected (empty without code)."""
    code = str(catch.get("rejected_code") or "").strip()
    if not code:
        return []
    from forge.prover_swarm import ProverTarget, check_epistemic_quality_interlock

    # The whole code as statement: the proof-length ratio then never rejects by itself.
    target = ProverTarget(
        target_id=str(catch.get("id") or "UNLABELED"),
        niche="blind_audit",
        tier=str(catch.get("tier") or "standard"),
        imports=(),
        statement_code=code,
        decl_name="",
        statement_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
    )
    return list(check_epistemic_quality_interlock(target, code).violations)


def classify_interlock_coverage(
    catch: Mapping[str, Any],
) -> dict[str, Any]:
    """Check whether the live `$0` interlock rejects the code a blind audit rejected.

    `matched_rules` only lists rules whose keywords occur in the prose; it is no evidence of coverage.
    """
    text = " ".join(
        str(catch.get(k) or "")
        for k in ("id", "title", "rejected_shortcut", "kernel_fix", "first_unjustified_step", "findings_text")
    )
    matched: list[str] = []
    for rule_id, pat in INTERLOCK_RULE_SIGNATURES:
        if pat.search(text):
            matched.append(rule_id)
    findings = _live_interlock_findings(catch)
    return {
        "covered": bool(findings),
        "matched_rules": matched,
        "interlock_findings": findings,
        "status": "covered_by_interlock" if findings else "open_interlock_gap",
    }


def extract_chronicle_audit_catches(
    chronicle_path: Path,
    *,
    min_severities: frozenset[str] = DISTILLABLE_SEVERITIES,
) -> list[dict[str, Any]]:
    """Extract zero-PII `adversarial_audit_catches` from `chronicle/milestones.json`."""
    raw = chronicle_path.read_text(encoding="utf-8")
    doc = json.loads(raw)
    milestones = doc.get("milestones") if isinstance(doc, dict) else None
    if not isinstance(milestones, list):
        raise ValueError(f"Invalid chronicle JSON (missing milestones list): {chronicle_path}")
    out: list[dict[str, Any]] = []
    for ms in milestones:
        if not isinstance(ms, dict):
            continue
        ms_id = str(ms.get("id") or "unknown_milestone")
        for ac in ms.get("adversarial_audit_catches") or []:
            if not isinstance(ac, dict):
                continue
            sev = str(ac.get("severity") or "").strip().lower()
            if sev not in min_severities:
                continue
            out.append(
                {
                    "id": str(ac.get("id") or ""),
                    "source": f"chronicle:{ms_id}",
                    "module": str(ac.get("module") or "PhysProof.Validation.RootGates"),
                    "severity": sev,
                    "title": str(ac.get("title") or "").strip(),
                    "rejected_shortcut": str(ac.get("rejected_shortcut") or "").strip(),
                    "kernel_fix": str(ac.get("kernel_fix") or "").strip(),
                    "caught_before_merge": bool(ac.get("caught_before_merge", True)),
                }
            )
    return out


def normalize_blind_audit_workflow_result(
    workflow_result: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Convert `blind_lean_audit_workflow.py` JSON output into structured catch records."""
    audits = workflow_result.get("audits")
    if not isinstance(audits, list):
        raise ValueError("workflow_result missing 'audits' list.")
    target_files = [str(f) for f in (workflow_result.get("target_files") or []) if str(f).strip()]
    target_decls = [str(d) for d in (workflow_result.get("target_decls") or []) if str(d).strip()]
    module_hint = target_decls[0] if target_decls else (target_files[0] if target_files else "PhysProof.Validation.RootGates")

    catches: list[dict[str, Any]] = []
    for idx, aud in enumerate(audits, start=1):
        if not isinstance(aud, dict):
            continue
        verdict = str(aud.get("verdict") or "").strip().upper()
        passed = bool(aud.get("passed", False))
        if passed and verdict == "PASS":
            continue
        # `passed: false` with verdict PASS contradicts itself: raise it instead of dropping it as info.
        severity = "high" if verdict == "PASS" else _VERDICT_TO_SEVERITY.get(verdict, "high")
        mode = str(aud.get("failure_mode") or f"mode_{idx}").strip()
        gap = str(aud.get("first_unjustified_step") or "unspecified_gap").strip()
        findings = [str(f).strip() for f in (aud.get("findings") or []) if str(f).strip()]
        findings_text = "; ".join(findings) if findings else gap
        digest = hashlib.sha256(f"{mode}|{verdict}|{gap}|{findings_text}".encode("utf-8")).hexdigest()[:8].upper()
        catches.append(
            {
                "id": f"BLIND-{mode[:6].upper()}-{digest}",
                "source": f"blind_lean_audit:{mode}",
                "module": module_hint,
                "severity": severity,
                "verdict": verdict,
                "bucket": str(aud.get("bucket") or "unknown"),
                "title": f"[{mode}] {verdict}: {gap[:110]}",
                "first_unjustified_step": gap,
                "rejected_shortcut": findings_text,
                "findings_text": findings_text,
                "rejected_code": str(aud.get("rejected_code") or workflow_result.get("rejected_code") or ""),
                "kernel_fix": "",
                "caught_before_merge": True,
            }
        )
    return catches


def distill_audit_catches_into_sim(
    catches: Sequence[Mapping[str, Any]],
    ledger: SimLedger,
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    lean_version: str = "4.37.0",
    round_num: int = 1,
    target_id: str = "epistemic_interlock_ratchet",
    touched_components: Sequence[str] = ("forge/prover_swarm.py",),
) -> dict[str, Any]:
    """Compile actionable `CRITICAL`/`HIGH` blind-audit catches into `ForgeSIM` problem records.

    Fails closed on:
      - Sub-Neon `policy_model` (`ModelPolicyViolationError`);
      - Forbidden/immutable `touched_components` (`SimFirewallError` TCB firewall);
      - Any PII / local filesystem path in catch prose (`assert_zero_pii`).
    """
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    clean_components = assert_sim_touched_components_allowed(touched_components)

    # Never book a catch on another target: with a fixed evolve set, target_id must be in it
    evolve_target = str(target_id).strip()
    if not evolve_target:
        raise SimFirewallError("target_id must be a non-empty string.")
    if ledger._evolve_ids and evolve_target not in ledger._evolve_ids:
        raise SimFirewallError(f"target_id {evolve_target!r} is not in the ledger's evolve set.")

    distilled: list[dict[str, Any]] = []
    skipped_low_severity: list[str] = []
    open_gaps: list[dict[str, Any]] = []
    covered_count = 0

    for raw_catch in catches:
        sev = str(raw_catch.get("severity") or "").strip().lower()
        cid = str(raw_catch.get("id") or "UNLABELED").strip()
        if sev not in DISTILLABLE_SEVERITIES:
            skipped_low_severity.append(cid)
            continue

        title = str(raw_catch.get("title") or cid).strip()
        shortcut = str(raw_catch.get("rejected_shortcut") or raw_catch.get("findings_text") or title).strip()
        fix_note = str(raw_catch.get("kernel_fix") or "").strip()
        cov = classify_interlock_coverage(raw_catch)

        root_cause = f"Blind audit catch {cid} ({sev}): {title}"
        action_summary = (
            f"Live $0 interlock rejects the audited code ({', '.join(f.split(':', 1)[0] for f in cov['interlock_findings'])}) for {cid}"
            if cov["covered"]
            else f"Opened P5->P8 epistemic interlock gap for {cid}; requires $0 check + negative fixture + guard mutant"
        )
        obs_summary = (
            f"status={cov['status']} rules={cov['matched_rules']} shortcut={shortcut[:220]}"
            + (f" fix={fix_note[:160]}" if fix_note else "")
        )
        assert_zero_pii(f"{root_cause}\n{action_summary}\n{obs_summary}", context=f"audit_distiller:{cid}")

        staged = ledger.stage_attempt(
            root_cause=root_cause,
            action_summary=action_summary,
            predicted_targets=[evolve_target],
            touched_components=clean_components,
            table4_category="reused_with_adaptation",
            provenance={
                "policy_model": spec.canonical_id,
                "lean_version": lean_version,
                "tier": "epistemic_interlock",
                "track_id": "T1_audit_distiller",
                "round": max(1, int(round_num)),
            },
            stratum="epistemic_interlock",
            baseline_passed_targets=[],
        )
        # P8 persistence: unmitigated gaps commit fixed=[] so they remain open in SIM
        passed = [evolve_target] if cov["covered"] else []
        rec = ledger.commit_attempt_outcome(
            attempt_id=staged.attempt_id,
            passed_targets=passed,
            total=1,
            observation_summary=obs_summary,
            cu_consumed=0.0,
            reverted_or_replaced=not cov["covered"],
            extra_notes=f"audit_id={cid};severity={sev};status={cov['status']}",
        )
        entry = {
            "catch_id": cid,
            "severity": sev,
            "problem_id": staged.problem_id,
            "attempt_id": rec["attempt_id"],
            "status": cov["status"],
            "matched_rules": cov["matched_rules"],
            "interlock_findings": cov["interlock_findings"],
        }
        distilled.append(entry)
        if cov["covered"]:
            covered_count += 1
        else:
            open_gaps.append(entry)

    aliases = ledger.merge_duplicate_root_causes()
    report: dict[str, Any] = {
        "schema": SCHEMA_AUDIT_DISTILLER,
        "kernel_authority": KERNEL_AUTHORITY,
        "policy_model": spec.canonical_id,
        "total_input_catches": len(catches),
        "distilled_count": len(distilled),
        "covered_by_interlock_count": covered_count,
        "open_gap_count": len(open_gaps),
        "skipped_low_severity_count": len(skipped_low_severity),
        "merged_aliases": aliases,
        "open_gaps": open_gaps,
        "distilled": distilled,
        "sim_ledger_sha256": ledger.ledger_sha256(),
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="audit_distiller_report")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile blind /lean-audit & chronicle catches into ForgeSIM P5->P8 interlock ratchets."
    )
    ap.add_argument("--chronicle", default="", help="Path to physproof-live/chronicle/milestones.json")
    ap.add_argument("--audit-json", default="", help="Path to blind_lean_audit_workflow.py JSON output")
    ap.add_argument("--sim-ledger", required=True, help="Path to ForgeSIM sim_ledger.json (created or updated)")
    ap.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL, help="Policy model (>= Gemini Neon)")
    ap.add_argument("--round", dest="round_num", type=int, default=1)
    ap.add_argument(
        "--target-id",
        default="epistemic_interlock_ratchet",
        help="Evolve target to book the catches on; must be in the ledger's evolve set if it has one",
    )
    ap.add_argument("--out", default="", help="Optional path to write distillation summary JSON")
    args = ap.parse_args(argv)

    if not args.chronicle and not args.audit_json:
        ap.error("Provide at least one of --chronicle or --audit-json.")

    catches: list[dict[str, Any]] = []
    if args.chronicle:
        catches.extend(extract_chronicle_audit_catches(Path(args.chronicle)))
    if args.audit_json:
        wf = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
        catches.extend(normalize_blind_audit_workflow_result(wf))

    sim_path = Path(args.sim_ledger)
    if sim_path.is_file():
        ledger = SimLedger.load(sim_path)
    else:
        ledger = SimLedger()

    report = distill_audit_catches_into_sim(
        catches,
        ledger,
        policy_model=args.policy_model,
        round_num=args.round_num,
        target_id=args.target_id,
    )
    ledger.save(sim_path)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
