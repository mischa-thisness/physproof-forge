"""Audit catches count as covered only if the live interlock rejects the code; engine posts use the engine token."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from forge import autophysis_stream
from forge.audit_distiller import (
    classify_interlock_coverage,
    distill_audit_catches_into_sim,
    normalize_blind_audit_workflow_result,
)
from forge.sim_ledger import SimFirewallError, SimLedger

CONTRADICTORY = "theorem t (x : Nat) (h1 : x < 3) (h2 : 5 < x) : x = 0 := by omega"


def _vacuous_audit(code: str = "", *, verdict: str = "REJECT_VACUOUS") -> list[dict]:
    audit = {
        "failure_mode": "vacuity_hunter",
        "passed": False,
        "verdict": verdict,
        "first_unjustified_step": "h1 : x < 3 and h2 : 5 < x cannot both hold",
        "findings": [],
        "rejected_code": code,
    }
    return normalize_blind_audit_workflow_result({"audits": [audit]})


class TestBurstF12AuditDistiller(unittest.TestCase):
    def test_keyword_in_the_prose_is_not_coverage(self) -> None:
        for code in ("", CONTRADICTORY):
            catches = _vacuous_audit(code)
            cov = classify_interlock_coverage(catches[0])
            self.assertIn("vacuous_log_zero_or_false", cov["matched_rules"])
            self.assertFalse(cov["covered"])
            ledger = SimLedger()
            report = distill_audit_catches_into_sim(catches, ledger)
            self.assertEqual((report["covered_by_interlock_count"], report["open_gap_count"]), (0, 1))
            attempt = ledger.problems[0]["attempts"][0]
            self.assertEqual(attempt["outcome"]["fixed"], [])

    def test_code_that_the_live_interlock_rejects_is_covered(self) -> None:
        catches = _vacuous_audit("theorem t (h : False) : 1 = 2 := by exact h.elim")
        cov = classify_interlock_coverage(catches[0])
        self.assertTrue(cov["covered"])
        self.assertTrue(any("vacuous" in f for f in cov["interlock_findings"]))

    def test_unknown_target_is_refused_instead_of_replaced(self) -> None:
        ledger = SimLedger(evolve_ids=["aaa_landauer", "zzz"])
        with self.assertRaises(SimFirewallError):
            distill_audit_catches_into_sim(_vacuous_audit(), ledger)
        self.assertEqual(ledger.problems, [])
        report = distill_audit_catches_into_sim(_vacuous_audit(), ledger, target_id="zzz")
        self.assertEqual(report["distilled_count"], 1)

    def test_failed_audit_with_verdict_pass_is_raised(self) -> None:
        catches = _vacuous_audit(verdict="PASS")
        self.assertEqual([c["severity"] for c in catches], ["high"])


class TestBurstF12StreamToken(unittest.TestCase):
    def test_each_room_uses_the_token_the_worker_checks(self) -> None:
        payload = autophysis_stream.build_autophysis_payload(
            room="engine", trigger="checkpoint", title="t", summary="s", engine="engine"
        )
        sent = []

        def fake_urlopen(req, timeout=0):
            sent.append(req.get_header("Authorization"))
            resp = mock.MagicMock()
            resp.__enter__.return_value = resp
            resp.status = 200
            resp.read.return_value = b"{}"
            return resp

        env = {"LIVE_INGEST_TOKEN": "live-token", "ENGINE_INGEST_TOKEN": "engine-token"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(autophysis_stream.urllib.request, "urlopen", fake_urlopen),
        ):
            for room in ("engine", "lab"):
                self.assertTrue(autophysis_stream.emit_autophysis_event(payload, room=room)["ok"])
        self.assertEqual(sent, ["Bearer engine-token", "Bearer live-token"])


if __name__ == "__main__":
    unittest.main()
