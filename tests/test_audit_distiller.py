"""Unit tests for `forge.audit_distiller` (Automated Blind `/lean-audit` -> `P5->P8` SIM Compiler)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from forge.audit_distiller import (
    DISTILLABLE_SEVERITIES,
    SCHEMA_AUDIT_DISTILLER,
    classify_interlock_coverage,
    distill_audit_catches_into_sim,
    extract_chronicle_audit_catches,
    normalize_blind_audit_workflow_result,
)
from forge.sim_ledger import KERNEL_AUTHORITY, SimFirewallError, SimLedger
from guards.model_policy import ModelPolicyViolationError


class TestAuditDistiller(unittest.TestCase):
    def test_distills_critical_and_high_catches_and_detects_open_gaps(self) -> None:
        wf_result = {
            "aggregate_verdict": "REJECT",
            "all_three_blind_modes_passed": False,
            "target_files": ["PhysProof/Foundations/Test.lean"],
            "target_decls": ["PhysProof.Foundations.Test.main"],
            "audits": [
                {
                    "failure_mode": "vacuity_hunter",
                    "passed": False,
                    "verdict": "REJECT_VACUOUS",
                    "bucket": "vacuous",
                    "first_unjustified_step": "Real.logb 2 0 vacuous assumption",
                    "findings": ["Real.logb 2 0 allows vacuous Nernst eps = 0 model"],
                    "rejected_code": "theorem nernst (h : Real.logb 2 0 = 0) : True := by exact True.intro",
                },
                {
                    "failure_mode": "warrant_fidelity_auditor",
                    "passed": False,
                    "verdict": "REJECT_WEAKENED",
                    "bucket": "warrant-empty",
                    "first_unjustified_step": "Swapped quantifier order forall V exists N0",
                    "findings": ["Quantifier swap hides non-uniform convergence ceiling"],
                },
                {
                    "failure_mode": "axiom_and_def_surface_auditor",
                    "passed": True,
                    "verdict": "PASS",
                    "bucket": "genuine",
                    "first_unjustified_step": "none_within_assigned_mode",
                    "findings": [],
                },
            ],
        }
        catches = normalize_blind_audit_workflow_result(wf_result)
        self.assertEqual(len(catches), 2)
        self.assertEqual(catches[0]["severity"], "critical")
        self.assertEqual(catches[1]["severity"], "high")

        ledger = SimLedger()
        report = distill_audit_catches_into_sim(
            catches,
            ledger,
            policy_model="Gemini Neon (High)",
            round_num=1,
        )
        self.assertEqual(report["schema"], SCHEMA_AUDIT_DISTILLER)
        self.assertEqual(report["kernel_authority"], KERNEL_AUTHORITY)
        self.assertEqual(report["distilled_count"], 2)
        self.assertEqual(report["covered_by_interlock_count"], 1)
        self.assertEqual(report["open_gap_count"], 1)
        self.assertEqual(len(ledger.problems), 2)
        # Covered catch fixes the ratchet target; open gap persists with fixed=[] (P8)
        outcomes = [p["attempts"][0]["outcome"]["fixed"] for p in ledger.problems]
        self.assertIn(["epistemic_interlock_ratchet"], outcomes)
        self.assertIn([], outcomes)

        # Re-distilling identical catches merges cleanly without creating duplicate problems
        report2 = distill_audit_catches_into_sim(catches, ledger, policy_model="Gemini Neon (High)", round_num=2)
        self.assertEqual(len(ledger.problems), 2)
        self.assertEqual(report2["open_gap_count"], 1)

    def test_severity_filter_skips_low_and_medium_findings(self) -> None:
        catches = [
            {
                "id": "AUDIT-MED-01",
                "severity": "medium",
                "title": "Minor style drift",
                "rejected_shortcut": "Non-critical formatting note",
            },
            {
                "id": "AUDIT-INFO-01",
                "severity": "info",
                "title": "Informational pass",
                "rejected_shortcut": "Nothing wrong",
            },
            {
                "id": "AUDIT-CRIT-01",
                "severity": "critical",
                "title": "Unused _-prefixed physical hypothesis",
                "rejected_shortcut": "Silenced (_h : 0 < beta) hypothesis",
                "rejected_code": "theorem gap (_h : 0 < beta) : 0 <= beta ^ 2 := by positivity",
            },
        ]
        ledger = SimLedger()
        report = distill_audit_catches_into_sim(catches, ledger, policy_model="Gemini Neon (High)")
        self.assertEqual(report["distilled_count"], 1)
        self.assertEqual(report["skipped_low_severity_count"], 2)
        self.assertEqual(report["distilled"][0]["catch_id"], "AUDIT-CRIT-01")
        self.assertTrue(classify_interlock_coverage(catches[2])["covered"])
        self.assertEqual(DISTILLABLE_SEVERITIES, frozenset({"critical", "high"}))

    def test_rejects_tcb_components_and_sub_neon_models_fail_closed(self) -> None:
        catches = [
            {
                "id": "AUDIT-CRIT-02",
                "severity": "critical",
                "title": "CIC_0 propext leak",
                "rejected_shortcut": "Overlapping match introduced propext",
            }
        ]
        ledger = SimLedger()
        # Even with empty catches, upfront TCB firewall must reject immutable guard paths
        with self.assertRaises(SimFirewallError):
            distill_audit_catches_into_sim(
                [],
                ledger,
                policy_model="Gemini Neon (High)",
                touched_components=("guards/rsi_guard.py",),
            )
        with self.assertRaises(SimFirewallError):
            distill_audit_catches_into_sim(
                catches,
                ledger,
                policy_model="Gemini Neon (High)",
                touched_components=("guards/rsi_guard.py",),
            )
        with self.assertRaises(ModelPolicyViolationError):
            distill_audit_catches_into_sim(
                catches,
                ledger,
                policy_model="flash",
                touched_components=("forge/prover_swarm.py",),
            )

    def test_extract_chronicle_audit_catches_filters_by_severity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "milestones.json"
            p.write_text(
                json.dumps(
                    {
                        "milestones": [
                            {
                                "id": "ms-1",
                                "adversarial_audit_catches": [
                                    {
                                        "id": "GUT-AUDIT-01",
                                        "severity": "critical",
                                        "module": "PhysProof.Validation.RootGates",
                                        "title": "Bumped universe Type*",
                                        "rejected_shortcut": "Multi-param Type* universe bump",
                                        "kernel_fix": "Pinned Type u",
                                    },
                                    {
                                        "id": "MINOR-01",
                                        "severity": "medium",
                                        "module": "PhysProof.Validation.RootGates",
                                        "title": "Minor doc note",
                                        "rejected_shortcut": "minor",
                                        "kernel_fix": "fixed",
                                    },
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            extracted = extract_chronicle_audit_catches(p)
            self.assertEqual(len(extracted), 1)
            self.assertEqual(extracted[0]["id"], "GUT-AUDIT-01")
            self.assertEqual(extracted[0]["source"], "chronicle:ms-1")


if __name__ == "__main__":
    unittest.main()
