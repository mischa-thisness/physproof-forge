"""Prover swarm: hidden extra commands, the worker's own checks, its exit code, and an honest plan and message."""
from __future__ import annotations

import importlib
import subprocess
import types
import unittest
from pathlib import Path
from unittest import mock

from forge import prover_swarm as ps
from tests import test_paid_machine_safety as paid

TARGET = next(t for t in ps.BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")


def _worker(**kwargs: object) -> types.ModuleType:
    mod = types.ModuleType("rendered_prover_worker")
    exec(compile(ps.render_remote_prover_swarm_script(**kwargs), "worker.py", "exec"), mod.__dict__)
    return mod


def _record(target: ps.ProverTarget, **extra: object) -> dict:
    code = f"{target.statement_code} := by\n  omega"
    return {
        "target_id": target.target_id,
        "tier": target.tier,
        "round_idx": 1,
        "proof_code": code,
        "proof_sha256": "ab" * 32,
        "stock_lean_axioms": [],
        **extra,
    }


class TestExtraCommands(unittest.TestCase):
    HIDDEN = (
        "\n  theorem shadow : True := trivial",
        " theorem shadow : True := trivial",
        "\n@[simp] theorem shadow : True := trivial",
        "\n/-- d -/ theorem shadow : True := trivial",
        "\n  #eval 1",
        "\n  macro \"x\" : tactic => `(tactic| rfl)",
        "\n  macro_rules | `(tactic| rfl) => `(tactic| omega)",
        "\n  open Classical",
        "\n  exact f 'a'theorem shadow : True := trivial",
        "\n  exact f 1theorem shadow : True := trivial",
    )
    HONEST = (
        "by\n  open Nat in\n  exact Nat.le_of_lt h",
        "by\n  have h2 := Foo.end h\n  simp only [Bar.def, my_theorem, instance_foo]\n  omega",
        "by\n  exact le_of_eq (by simp [#[1, 2]])",
    )

    def test_local_and_worker_guard_agree(self) -> None:
        worker, tgt = _worker(), TARGET.to_dict()
        for tail in self.HIDDEN:
            code = f"{TARGET.statement_code} := by\n  omega{tail}"
            with self.subTest(tail), self.assertRaises(ps.StatementPinViolationError):
                ps.assert_statement_pin_preserved(TARGET, code)
            self.assertEqual(worker.check_statement_pin(tgt, code), (False, "smuggled_trailing_toplevel_command"))
        for body in self.HONEST:
            code = f"{TARGET.statement_code} := {body}"
            with self.subTest(body):
                ps.assert_statement_pin_preserved(TARGET, code)
                self.assertEqual(worker.check_statement_pin(tgt, code), (True, "ok"))


class TestCandidateExtraction(unittest.TestCase):
    def test_comments_do_not_shift_or_start_the_candidate(self) -> None:
        plain = f"{TARGET.statement_code} := by\n  omega"
        for text in (plain.replace(" :", " /- a := note -/ :", 1), f"-- This theorem is easy\n{plain}"):
            code, body = ps.extract_lean_candidate_adapter(text, TARGET)
            ps.assert_statement_pin_preserved(TARGET, code)
            self.assertEqual(body, "by\n  omega")


class TestWorkerChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.worker = _worker()

    def test_index_check_can_fail(self) -> None:
        targets = ps.BENCHMARK_TARGETS[:3]
        records = [_record(t) for t in targets]
        raw, *_, valid = self.worker.encode_and_validate_pple_v1(records, {t.target_id: t.to_dict() for t in targets})
        self.assertTrue(valid)
        self.assertTrue(ps.validate_pple_v1_index_bytes(raw)[0])
        self.assertTrue(self.worker.encode_and_validate_pple_v1([], {})[-1])
        self.assertFalse(self.worker.pple_v1_matches(raw, records[:2]))
        self.assertFalse(self.worker.pple_v1_matches(raw, [records[1], records[0], records[2]]))
        self.assertFalse(self.worker.pple_v1_matches(raw[:70] + b"\xff" + raw[71:], records))
        self.assertFalse(self.worker.pple_v1_matches(raw[:20], records))

    def test_m4_depends_on_the_promotion_check(self) -> None:
        class Repl:
            def probe(self, **_: object) -> dict:
                return {"accepted": False, "has_sorry": True, "disallowed_axioms": ["propext"]}

        tmap = {t.target_id: t.to_dict() for t in ps.BENCHMARK_TARGETS}
        stock = {"stock_lean_verified": False, "stock_lean_axioms": []}
        with mock.patch.object(self.worker, "verify_stock_lean", lambda *a: stock), mock.patch.object(self.worker, "log"):
            self.assertEqual(self.worker.run_adversarial_mutants(Repl(), Path("."), tmap)["killed"], 4)
            for broken in (lambda v: True, lambda v: False):
                with mock.patch.object(self.worker, "is_promotable", broken):
                    report = self.worker.run_adversarial_mutants(Repl(), Path("."), tmap)
                self.assertFalse(report["details"]["M4_slean_only_promotion"]["rejected"])

    def test_slow_stock_check_is_a_failed_proof_not_a_crash(self) -> None:
        def slow(cmd: list[str], *, timeout: float, **_: object) -> None:
            raise subprocess.TimeoutExpired(cmd, timeout)

        with mock.patch.object(subprocess, "run", slow):
            verdict = self.worker.verify_stock_lean(TARGET.to_dict(), "x", Path("."))
        self.assertFalse(self.worker.is_promotable(verdict))
        self.assertEqual(verdict["stock_lean_errors"], ["stock_lean_timeout_after_180.0s"])


class TestPlan(unittest.TestCase):
    def test_plan_names_things_that_exist_and_limits_that_apply(self) -> None:
        arch = ps.build_dry_run_plan()["table4_architecture"]
        for dotted in arch["col1_reusable_core"]:
            module, name = dotted.rsplit(".", 1)
            self.assertTrue(hasattr(importlib.import_module(module), name), dotted)
        self.assertEqual(arch["col2_budgets"]["stock_timeout_s"], _worker().CFG["stock_timeout_s"])
        self.assertNotIn("slean_timeout_s", arch["col2_budgets"])


class TestLiveRun(paid._InTempDir):
    def _main(self, *, rc: int) -> tuple[object, list[dict]]:
        def execute(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            path = args[args.index("-f") + 1]
            return 0, f'__POLL_JSON__:{{"done": true, "rc": {rc}}}' if "watch_prover.py" in path else ""

        def transfer(slot: str, args: list[str]) -> tuple[int, str]:
            Path(args[-1]).write_text(
                '{"targets_summary": {"stock_parity_exact": true}, "adversarial_mutants": '
                '{"killed": 3, "total": 4, "all_killed": false, "details": {}}}'
            )
            return 0, ""

        self.cloud.on_exec, self.cloud.on_transfer = execute, transfer
        sent: list[dict] = []
        argv = ["--execute", "--arm-prover-swarm", "--artifact-dir", "art"]
        with (
            self.cloud.installed(),
            mock.patch.object(ps, "loadable_model_ids", lambda spec: ["org/model"]),
            mock.patch.object(ps, "_emit_engine_dispatch", lambda **kw: sent.append(kw) or {}),
        ):
            code, _ = paid._outcome(ps.main, argv)
        return code, sent

    def test_worker_failure_is_the_exit_code(self) -> None:
        self.assertEqual(self._main(rc=1)[0], 1)

    def test_message_reports_the_real_mutant_count(self) -> None:
        code, sent = self._main(rc=0)
        self.assertEqual(code, 0)
        self.assertIn("3/4 mutants killed", sent[-1]["summary"])

    def test_the_chosen_model_reaches_the_worker(self) -> None:
        with mock.patch.object(ps, "render_remote_prover_swarm_script", side_effect=ps.render_remote_prover_swarm_script) as render:
            self._main(rc=0)
        self.assertEqual(render.call_args.kwargs["policy_model"], ps.ACTIVE_PROVER_POLICY_MODEL)


if __name__ == "__main__":
    unittest.main()
