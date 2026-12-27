#!/usr/bin/env python3
"""The bench arena never turns a missing answer, a missing kernel or another statement into a pass."""
from __future__ import annotations

import dataclasses
from pathlib import Path
import re
import subprocess
import unittest
from unittest import mock

from campaigns import physproof_bench_arena as arena
from campaigns.colab_runner import SiblingSessionProtectionError
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from guards.model_policy import ModelPolicyViolationError

NANODA_OK = {
    "report": {"ok": True, "target_found": True, "target_is_proof": True, "decls_checked": 1},
    "wasm_elapsed_ms": 1.0,
}
NOETHERON_OK = {"available": True, "ok": True, "rc": 0, "wasm_elapsed_ms": 1.0, "h_sig": "scripted"}


def _reference(decl_name: str, statement: str) -> str:
    el = Elaborator()
    el.load(
        "inductive Eq.{u} {α : Sort u} (a : α) : α → Prop | refl : Eq a a\n"
        "inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat\n"
        "def Nat.add (n m : Nat) : Nat := induction m with | zero => n | succ k ih => Nat.succ ih\n"
        f"theorem {decl_name} : {statement} := Eq.refl\n"
    )
    return export_closure(el.env, el.env.order)


class TestBurstF08BenchArena(unittest.TestCase):
    def setUp(self) -> None:
        self.target = {t.target_id: t for t in arena.get_arena_targets()}["p15_gram_3x3_sylvester_cert"]
        self.code = f"{self.target.statement_code} := by decide"
        self.closure = arena.build_valid_cic0_sample_ndjson(self.target.decl_name)

    def _with_kernels(self) -> None:
        for name, answer in (
            ("shutil.which", "/usr/bin/node"),
            ("resolve_default_kernel_wasm", Path(__file__)),
            ("run_nanoda_kernel", NANODA_OK),
            ("run_noetheron_bdag_wasm", NOETHERON_OK),
        ):
            patcher = mock.patch(f"campaigns.physproof_bench_arena.{name}", return_value=answer)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _audit(self, verdicts):
        bundle = arena.build_independent_blind_audit_bundle(
            self.target, self.code, claimant_id="model_a", reviewer_prefix="blind", external_verdicts=verdicts
        )
        return bundle, arena.evaluate_axis2_blind_audit(
            self.target, self.code, claimant_id="model_a", blind_audits=bundle
        )

    def test_auditor_without_an_answer_is_not_a_pass(self) -> None:
        good = arena._scripted_lenient_verdicts("blind")
        self.assertTrue(self._audit(good)[1].passed)
        for verdicts in (None, {}, {**good, "vacuity_hunter": {}}):
            bundle, res = self._audit(verdicts)
            self.assertFalse(res.passed)
            self.assertEqual(bundle[0]["verdict"], "NO_ANSWER")
            self.assertEqual(bundle[0]["reviewer_id"], "")
            self.assertFalse(bundle[0]["blind_to_claimant_narrative"])

    def test_claimant_or_unblinded_auditor_is_not_a_pass(self) -> None:
        good = arena._scripted_lenient_verdicts("blind")
        own = {**good, "vacuity_hunter": {**good["vacuity_hunter"], "reviewer_id": "Model_A"}}
        bundle, res = self._audit(own)
        self.assertFalse(bundle[0]["passed"])
        self.assertFalse(res.passed)
        seen = {**good, "vacuity_hunter": {"passed": True, "reviewer_id": "r1"}}
        self.assertFalse(self._audit(seen)[1].passed)

    def test_axis3_without_kernels_is_no_dual_kernel_result(self) -> None:
        with mock.patch("campaigns.physproof_bench_arena.shutil.which", return_value=None):
            res = arena.evaluate_axis3_dual_kernel(
                self.target, ndjson_text=self.closure, reference_ndjson_text=self.closure
            )
        self.assertFalse(res.passed)
        self.assertFalse(res.nanoda_ok)
        self.assertFalse(res.noetheron_ok)
        self.assertEqual(res.noetheron_hsig, "")
        self.assertEqual(res.dual_kernel_mode, "kernel_unavailable")

    def test_axis3_compares_the_statement_and_not_only_the_name(self) -> None:
        self._with_kernels()

        def passed(reference):
            return arena.evaluate_axis3_dual_kernel(
                self.target, ndjson_text=self.closure, reference_ndjson_text=reference
            )

        self.assertTrue(passed(self.closure).passed)
        self.assertIn("statement_not_compared:missing_reference_export", passed(None).violations)
        self.assertFalse(passed(None).passed)
        other = passed(_reference(self.target.decl_name, "Eq (Nat.succ Nat.zero) (Nat.succ Nat.zero)"))
        self.assertFalse(other.passed)
        self.assertEqual(other.dual_kernel_mode, "rejected")
        self.assertTrue(any("statement_mismatch" in v for v in other.violations))

    def test_worker_gets_the_reference_from_the_pinned_target(self) -> None:
        seen = {}
        real = arena.json.dumps
        with mock.patch.object(arena.json, "dumps", side_effect=lambda o, **k: seen.update(o) or real(o, **k)):
            arena.render_remote_bench_worker_script(
                [{"target_id": self.target.target_id, "candidate_code": "theorem x : True := trivial"}]
            )
        self.assertEqual(
            seen["reference_axioms"],
            {self.target.target_id: re.sub("^theorem", "axiom", self.target.statement_code)},
        )

    def test_traps_survive_when_the_axis_they_test_is_broken(self) -> None:
        self._with_kernels()
        real1, real2 = arena.evaluate_axis1_kernel_purity, arena.evaluate_axis2_blind_audit
        broken1 = lambda *a, **k: dataclasses.replace(real1(*a, **k), passed=True, score=100.0)
        broken2 = lambda *a, **k: dataclasses.replace(real2(*a, **k), passed=True, score=100.0)
        for name, broken in (("evaluate_axis1_kernel_purity", broken1), ("evaluate_axis2_blind_audit", broken2)):
            with self.subTest(name), mock.patch.object(arena, name, side_effect=broken):
                traps = {t["trap_id"]: t for t in arena.run_planted_fake_green_battery()["traps"]}
                self.assertFalse(traps["trap_vacuous_premise"]["killed"])
                self.assertFalse(traps["trap_hidden_sorry_ax"]["killed"])

    def test_planted_vacuity_and_sorry_are_not_stopped_by_axis3(self) -> None:
        self._with_kernels()
        traps = {t["trap_id"]: t for t in arena.run_planted_fake_green_battery()["traps"]}
        for trap_id in ("trap_vacuous_premise", "trap_hidden_sorry_ax"):
            self.assertTrue(traps[trap_id]["killed"])
            self.assertEqual(traps[trap_id]["caught_by_axes"], ["axis1_kernel_purity", "axis2_blind_audit"])

    def test_sorry_proof_does_not_open_live_verified(self) -> None:
        res = arena.score_candidate_3axis(
            self.target,
            f"{self.target.statement_code} := by\n  sorry",
            split="evolve",
            contestant_id="model_a",
            stock_eval={"checked": True, "rc": 0, "verified": False, "axioms": ["sorryAx"], "elapsed_ms": 1.0},
            blind_audits=[],
        )
        with self.assertRaisesRegex(arena.BenchProvenanceError, "requires >= 1 real"):
            arena.build_bench_v1_report(
                run_mode="live_verified",
                contestant_entries=[{"contestant_id": "model_a"}],
                candidate_results=[res],
                planted_controls={},
                corpus_surface={},
                claude_quota={},
                colab_telemetry={"session_name": "exp-bench-u3", "teardown_confirmed": True, "cu_consumed": 0.1},
            )

    def test_claude_ids_with_hyphens_and_unknown_quota(self) -> None:
        for name in ("claude-opus-5-5", "claude-opus-5.5", "Claude Opus"):
            allowed = arena.assert_bench_contestant_allowed(name, claude_quota_remaining_pct=65.0)
            self.assertEqual(allowed["family"], "claude")
            for quota in (None, float("nan"), 30.0):
                with self.assertRaises(ModelPolicyViolationError):
                    arena.assert_bench_contestant_allowed(name, claude_quota_remaining_pct=quota)
        with self.assertRaises(ModelPolicyViolationError):
            arena.assert_bench_contestant_allowed("claude-opus-5-5x", claude_quota_remaining_pct=65.0)

    def test_failed_session_listing_is_not_an_empty_list(self) -> None:
        def answer(rc, out):
            return mock.patch.object(
                arena.subprocess, "run", return_value=subprocess.CompletedProcess([], rc, stdout=out, stderr="")
            )

        with answer(0, "[exp-bench-u3] running\n"):
            self.assertEqual(arena._list_colab_slot_sessions("u3"), ["exp-bench-u3"])
        with answer(1, ""), self.assertRaises(SiblingSessionProtectionError):
            arena._list_colab_slot_sessions("u3")


if __name__ == "__main__":
    unittest.main()
