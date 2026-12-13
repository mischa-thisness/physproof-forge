"""Fail-closed tests for standalone guards/spec_amendment_critic.py (CNL-20261209-2612)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from guards.spec_amendment_critic import (
    AMENDMENT_SCHEMA_VERSION,
    append_amendment_log,
    validate_spec_amendment,
    verify_amendment_log,
)


def _valid_proposal(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema": AMENDMENT_SCHEMA_VERSION,
        "amendment_id": "AMD-20261212-001",
        "target_decl": "PhysProofISA.Stage3Isa.stepStage3",
        "proposer_id": "prover-worker-alpha",
        "critic_id": "blind-critic-beta",
        "change_class": "neutral_alignment",
        "weakens_security_or_guarantee": False,
        "touches_trusted_assumptions": False,
        "preserves_nonvacuity_witnesses": True,
        "verified_witness_ids": [
            "nonvacuous_ctMModePmpReady_witness",
            "nonvacuous_rtl_cycle_vault_noninterference_witness",
        ],
        "changed_files": ["isa/PhysProofISA/Stage3Isa.lean"],
        "changed_lines": 6,
        "necessity_evidence": {
            "kind": "concrete_counterexample",
            "artifact_ref": "DEV-ISA-001",
            "summary": "Aligned NAPOT memory-map witness shows read-only memcpy contract must allow RO source pages.",
        },
    }
    base.update(overrides)
    return base


class TestSpecAmendmentCritic(unittest.TestCase):
    def test_valid_neutral_amendment_accepted(self) -> None:
        res = validate_spec_amendment(_valid_proposal())
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["accepted"])
        self.assertEqual(res["verdict"], "APPROVED")
        self.assertEqual(res["violations"], [])

    def test_valid_trusted_assumption_amendment_with_distinct_principal_approval_accepted(self) -> None:
        res = validate_spec_amendment(
            _valid_proposal(
                touches_trusted_assumptions=True,
                principal_approval_id="principal-signoff-20261212",
            )
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], "APPROVED")

    def test_proof_attempt_leak_rejected_fail_closed(self) -> None:
        leaked_key = _valid_proposal(prover_transcript="tried simp; omega; failed")
        res_key = validate_spec_amendment(leaked_key)
        self.assertFalse(res_key["ok"])
        self.assertTrue(any("proof_blindness_violation_key" in v for v in res_key["violations"]))

        leaked_text = _valid_proposal(
            necessity_evidence={
                "kind": "code_grounded_witness",
                "artifact_ref": "DEV-ISA-002",
                "summary": "This change makes the lemma easier to prove when tactic state stalls.",
            }
        )
        res_txt = validate_spec_amendment(leaked_text)
        self.assertFalse(res_txt["ok"])
        self.assertTrue(any("proof_blindness_violation_text" in v for v in res_txt["violations"]))

    def test_anti_collusion_self_approval_rejected(self) -> None:
        res = validate_spec_amendment(
            _valid_proposal(proposer_id="agent-same", critic_id="agent-same")
        )
        self.assertFalse(res["ok"])
        self.assertTrue(any("anti_collusion_self_approval" in v for v in res["violations"]))

    def test_security_weakening_escalates_as_bug_candidate(self) -> None:
        res_cls = validate_spec_amendment(_valid_proposal(change_class="weakening"))
        self.assertFalse(res_cls["ok"])
        self.assertEqual(res_cls["verdict"], "ESCALATE_BUG_CANDIDATE")
        self.assertTrue(any("security_weakening_forbidden" in v for v in res_cls["violations"]))

        res_flag = validate_spec_amendment(_valid_proposal(weakens_security_or_guarantee=True))
        self.assertFalse(res_flag["ok"])
        self.assertEqual(res_flag["verdict"], "ESCALATE_BUG_CANDIDATE")

    def test_trusted_assumption_change_requires_distinct_principal_approval(self) -> None:
        res_missing = validate_spec_amendment(_valid_proposal(touches_trusted_assumptions=True))
        self.assertFalse(res_missing["ok"])
        self.assertEqual(res_missing["verdict"], "REQUIRES_PRINCIPAL_APPROVAL")

        res_collude = validate_spec_amendment(
            _valid_proposal(
                touches_trusted_assumptions=True,
                principal_approval_id="prover-worker-alpha",
            )
        )
        self.assertFalse(res_collude["ok"])
        self.assertEqual(res_collude["verdict"], "REQUIRES_PRINCIPAL_APPROVAL")

    def test_nonvacuity_minimality_and_necessity_enforced(self) -> None:
        res_vac = validate_spec_amendment(
            _valid_proposal(preserves_nonvacuity_witnesses=False, verified_witness_ids=[])
        )
        self.assertFalse(res_vac["ok"])
        self.assertTrue(any("nonvacuity_witnesses_not_preserved" in v for v in res_vac["violations"]))

        res_big = validate_spec_amendment(
            _valid_proposal(changed_files=["a.lean", "b.lean"], changed_lines=40)
        )
        self.assertFalse(res_big["ok"])
        self.assertTrue(any("amendment_not_minimal_files" in v for v in res_big["violations"]))
        self.assertTrue(any("amendment_not_minimal_lines" in v for v in res_big["violations"]))

        res_nec = validate_spec_amendment(
            _valid_proposal(
                necessity_evidence={
                    "kind": "too_hard",
                    "artifact_ref": "",
                    "summary": "short",
                }
            )
        )
        self.assertFalse(res_nec["ok"])
        self.assertTrue(any("invalid_necessity_kind" in v for v in res_nec["violations"]))

    def test_hash_chained_audit_log_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "amendments.jsonl"
            e1 = append_amendment_log(log_path, _valid_proposal(amendment_id="AMD-1"))
            e2 = append_amendment_log(log_path, _valid_proposal(amendment_id="AMD-2"))
            self.assertTrue(e1["result"]["ok"])
            self.assertTrue(e2["result"]["ok"])
            rep = verify_amendment_log(log_path)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["entries"], 2)

            # Tamper entry 1 verdict -> chain verification must fail closed
            lines = log_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["result"]["target_decl"] = "TAMPERED"
            lines[0] = json.dumps(tampered)
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            bad = verify_amendment_log(log_path)
            self.assertFalse(bad["ok"])
            self.assertTrue(any("entry_hash_tampered" in v for v in bad["violations"]))


if __name__ == "__main__":
    unittest.main()
