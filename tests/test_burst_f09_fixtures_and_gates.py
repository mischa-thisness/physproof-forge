"""PPLE fixtures, the cross-ISA churn gate and the Gate Stepper only claim checks that really ran."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from campaigns.pple_fixtures import generate_split_pple_v1_fixtures
from campaigns.pqc_superopt_swarm import (
    SCHEMA_SYSTEM_SIM,
    apply_cross_isa_system_sim_transfer,
    build_x25519_carry_fold_program,
    evaluate_cross_isa_repair_churn_gate,
)
from campaigns.purity_overnight_runner import build_gate_stepper_stages

C1 = hashlib.sha256(b"cert1").hexdigest()
C2 = hashlib.sha256(b"cert2").hexdigest()


class TestCertificateFixtures(unittest.TestCase):
    def test_certificate_without_a_kernel_run_is_not_marked_as_verified(self) -> None:
        out = generate_split_pple_v1_fixtures(cert1_sha256=C1, cert2_sha256=C2)
        self.assertIn(b"cert2:UvZPrimeLeptoquark nanoda_ok=False", out["engine_nodes_bin"])
        self.assertNotIn(b"nanoda_ok=True", out["engine_nodes_bin"])
        self.assertNotIn(b"decls=", out["engine_nodes_bin"])
        self.assertFalse(out["manifest"]["cert1_nanoda_ok"])
        self.assertFalse(out["manifest"]["cert2_nanoda_ok"])

    def test_only_the_named_digest_is_marked_as_verified(self) -> None:
        plain = generate_split_pple_v1_fixtures(cert1_sha256=C1, cert2_sha256=C2)
        out = generate_split_pple_v1_fixtures(
            cert1_sha256=C1, cert2_sha256=C2, nanoda_verified_sha256=[C2], cert2_decls_checked=7
        )
        self.assertIn(b"cert2:UvZPrimeLeptoquark nanoda_ok=True decls=7", out["engine_nodes_bin"])
        self.assertFalse(out["manifest"]["cert1_nanoda_ok"])
        self.assertTrue(out["manifest"]["cert2_nanoda_ok"])
        self.assertNotEqual(plain["engine_bin"], out["engine_bin"])


class TestCrossIsaGate(unittest.TestCase):
    def _transfer(self, *, attempts: int, repairs: int, prior_gate: dict[str, object]) -> dict[str, object]:
        kernel = {
            "verified": True, "branch_count": 0, "secret_memory_accesses": 0, "var_latency_ops": 0,
            "secret_shift_ops": 0, "baseline_insns": 9, "superoptimized_insns": 5, "compression_pct": 44.44,
            "vectors_verified": 1, "program_sha256": "0" * 64,
        }
        doc = {
            "schema": SCHEMA_SYSTEM_SIM,
            "kernel_authority": 0,
            "policy_model": "Gemini Neon (High)",
            "repair_churn_gate": prior_gate,
            "problems": [
                {
                    "id": "SYS-P2",
                    "attempts": [
                        {"target": f"t{i}", "outcome": {"is_repair_attempt": i < repairs}} for i in range(attempts)
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            seed = Path(td) / "seed.json"
            seed.write_text(json.dumps(doc), encoding="utf-8")
            return apply_cross_isa_system_sim_transfer(
                carried_system_sim_path=seed,
                kernels=[
                    {"primitive": f"p{i}", "isa": isa, **kernel} for i in range(7) for isa in ("AArch64", "x86_64")
                ],
                mutant_suite={"all_killed": True, "killed": 5, "total": 5},
                policy_model="Gemini Neon (High)",
            )

    COUNTS = {"cmos_killed": 6, "cmos_total": 6, "forged_lrat_killed": 6, "forged_lrat_total": 6}

    def test_same_rtl_floor_as_physproof_system(self) -> None:
        self.assertFalse(
            evaluate_cross_isa_repair_churn_gate(
                total_attempts=10, repair_attempts=2, rtl_killed=11, rtl_total=11
            )["ok"]
        )

    def test_surviving_rtl_mutants_of_the_seed_fail(self) -> None:
        for killed, total in ((12, 15), (16, 20)):
            with self.subTest(killed=killed, total=total), self.assertRaisesRegex(ValueError, f"{killed}/{total}"):
                self._transfer(
                    attempts=10, repairs=2, prior_gate={"rtl_killed": killed, "rtl_total": total, **self.COUNTS}
                )
        good = self._transfer(attempts=10, repairs=2, prior_gate={"rtl_killed": 15, "rtl_total": 15, **self.COUNTS})
        self.assertEqual(good["repair_churn_gate"]["mutant_retention_rate"], 1.0)

    def test_clean_transfers_do_not_hide_the_churn_of_the_seed(self) -> None:
        with self.assertRaisesRegex(ValueError, "repair_churn_exceeded: 0.5000"):
            self._transfer(attempts=20, repairs=10, prior_gate={})
        self.assertTrue(self._transfer(attempts=20, repairs=8, prior_gate={})["repair_churn_gate"]["ok"])


class TestCarryFoldHasNoDeadConstant(unittest.TestCase):
    def test_every_loaded_constant_is_read(self) -> None:
        for isa in ("AArch64", "x86_64"):
            for superoptimized in (True, False):
                prog = build_x25519_carry_fold_program(isa, superoptimized=superoptimized)
                for insn in prog.insns:
                    if insn.op == "MOVI":
                        with self.subTest(isa=isa, superoptimized=superoptimized, asm=insn.asm):
                            self.assertTrue(any(insn.dst in (i.src1, i.src2, i.src3) for i in prog.insns))


class TestGateStepper(unittest.TestCase):
    def test_no_pass_for_checks_that_did_not_run(self) -> None:
        for gate in ({}, {"local_gpu_allowed": True, "preempt_required": False}):
            with self.subTest(gate=gate):
                stages = build_gate_stepper_stages({"gate": gate}, {})
                for stage in stages[1:3]:
                    self.assertEqual(stage["status"], "warn", stage["step"])
                    self.assertIn("Not run", stage["detail"])


if __name__ == "__main__":
    unittest.main()
