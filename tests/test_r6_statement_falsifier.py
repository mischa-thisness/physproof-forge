"""Unit, guard, and end-to-end tests for `campaigns.r6_statement_falsifier` (GPU-3 Round 6).

Pure Python >= 3.10 standard library only (`KERNEL_AUTHORITY == 0`, zero PII).
All hermetic guard tests in `TestR6StatementFalsifierGuards` have zero external binary
dependencies and are NEVER skipped so they serve as positive/negative controls for
`guards.guard_mutation`.
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from campaigns import r6_statement_falsifier as r6f
from campaigns.colab_runner import CircuitBreakerTrippedError, SiblingSessionProtectionError
from forge.lean_check import LeanCheckError, locate_lean
from tests.fake_colab import FakeColab


def _valid_attack_receipt(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema": r6f.SCHEMA_R6_ATTACK_RECEIPT,
        "kernel_authority": 0,
        "timestamp_utc": "2026-12-30T23:45:00Z",
        "run_id": "gpu-3-unit-test",
        "commit": "bc1e31c",
        "seed": 42,
        "input_hash": "a" * 64,
        "machine_type": "local-cpu",
        "minutes": 0.1,
        "units": 0.0,
        "statement_id": "CHAIN-1a:RuleSBall",
        "lane": "chain-1a",
        "file_path_rel": "PhysProof/Foundations/ItFromBit/RuleSBall.lean",
        "classification": r6f.CLASSIFICATION_ATTACKABLE,
        "verdict": r6f.VERDICT_NO_COUNTEREXAMPLE,
        "reason_or_method": "Finite-dim ball correlation search",
        "epistemic_note": r6f.COMPUTED_NOT_PROVED_NOTE,
    }
    base.update(overrides)
    return base


def _valid_broken_receipt(**overrides: object) -> dict[str, object]:
    base = _valid_attack_receipt(
        verdict=r6f.VERDICT_BROKEN_LEAN_VERIFIED,
        epistemic_note="Refuted by exact rational witness in stock Lean v4.37.0.",
        exact_witness={"den": 1, "t1": 1, "t2": 1, "t3": 1},
        lean_verdict={
            "accepted": True,
            "lean_version": "4.37.0",
            "decl": "GPU3.Chain1.product_positive_not_implies_two_qubit_psd",
            "axioms": ["Classical.choice", "Quot.sound", "propext"],
            "has_sorry": False,
            "elapsed_ms": 120.5,
            "source_sha256": "b" * 64,
        },
    )
    base.update(overrides)
    return base


class TestR6StatementFalsifierGuards(unittest.TestCase):
    """Hermetic positive/negative controls for GPU-3 Round-6 fail-closed guards."""

    def test_validate_r6_pilot_plan_accepts_valid_u1_h100_plan(self) -> None:
        res = r6f.validate_r6_pilot_plan(
            slot="u1",
            session_name="exp-falsifier-r6-pilot-u1",
            sku="h100",
            max_cu=10.0,
            ttl_minutes=25,
            requires_fp64=True,
            pilot_spec_exists=True,
            slot_balance_cu=5000.0,
            daily_spent_cu=0.0,
            pre_existing_sessions=(),
            r6_cap_module_merged=False,
        )
        self.assertEqual(res["slot"], "U1")
        self.assertEqual(res["sku"], "h100")
        self.assertTrue(res["reserve_intact"])

    def test_validate_r6_pilot_plan_rejects_missing_pilot_spec(self) -> None:
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_r6_pilot_plan(
                slot="u1",
                session_name="exp-falsifier-r6-pilot-u1",
                sku="a100",
                max_cu=8.0,
                ttl_minutes=20,
                requires_fp64=True,
                pilot_spec_exists=False,
                slot_balance_cu=5000.0,
            )

    def test_validate_r6_pilot_plan_rejects_over_10cu_cap(self) -> None:
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_r6_pilot_plan(
                slot="u1",
                session_name="exp-falsifier-r6-pilot-u1",
                sku="a100",
                max_cu=10.5,
                ttl_minutes=20,
                requires_fp64=True,
                pilot_spec_exists=True,
                slot_balance_cu=5000.0,
            )

    def test_validate_r6_pilot_plan_rejects_non_fp64_sku(self) -> None:
        for bad_sku in ("t4", "l4", "g4"):
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.validate_r6_pilot_plan(
                    slot="u1",
                    session_name="exp-falsifier-r6-pilot-u1",
                    sku=bad_sku,
                    max_cu=8.0,
                    ttl_minutes=20,
                    requires_fp64=True,
                    pilot_spec_exists=True,
                    slot_balance_cu=5000.0,
                )

    def test_validate_r6_pilot_plan_rejects_reserve_breach(self) -> None:
        with self.assertRaises(CircuitBreakerTrippedError):
            r6f.validate_r6_pilot_plan(
                slot="u1",
                session_name="exp-falsifier-r6-pilot-u1",
                sku="a100",
                max_cu=10.0,
                ttl_minutes=20,
                requires_fp64=True,
                pilot_spec_exists=True,
                slot_balance_cu=3505.0,  # 3505 - 10 < 3500 U1 reserve
            )

    def test_validate_r6_pilot_plan_rejects_legacy_daily_cap_before_merge(self) -> None:
        with self.assertRaises(CircuitBreakerTrippedError):
            r6f.validate_r6_pilot_plan(
                slot="u1",
                session_name="exp-falsifier-r6-pilot-u1",
                sku="a100",
                max_cu=10.0,
                ttl_minutes=20,
                requires_fp64=True,
                pilot_spec_exists=True,
                slot_balance_cu=5000.0,
                daily_spent_cu=20.0,
                r6_cap_module_merged=False,
            )

    def test_validate_r6_pilot_plan_rejects_sibling_session(self) -> None:
        with self.assertRaises(SiblingSessionProtectionError):
            r6f.validate_r6_pilot_plan(
                slot="u1",
                session_name="exp-falsifier-r6-pilot-u1",
                sku="a100",
                max_cu=8.0,
                ttl_minutes=20,
                requires_fp64=True,
                pilot_spec_exists=True,
                slot_balance_cu=5000.0,
                pre_existing_sessions=("exp-falsifier-r6-pilot-u1",),
            )

    def test_attack_receipt_valid_accepts_clean_receipts(self) -> None:
        r6f.assert_r6_attack_receipt_valid(_valid_attack_receipt())
        r6f.assert_r6_attack_receipt_valid(_valid_broken_receipt())

    def test_attack_receipt_rejects_missing_computed_not_proved_note(self) -> None:
        bad = _valid_attack_receipt(epistemic_note="Proved by simulation.")
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_attack_receipt_rejects_broken_without_lean_accepted(self) -> None:
        bad = _valid_broken_receipt()
        bad["lean_verdict"] = {**bad["lean_verdict"], "accepted": False}  # type: ignore[dict-item]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_attack_receipt_rejects_broken_with_nonstandard_axiom_or_sorry(self) -> None:
        bad_ax = _valid_broken_receipt()
        bad_ax["lean_verdict"] = {**bad_ax["lean_verdict"], "axioms": ["sorryAx"]}  # type: ignore[dict-item]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad_ax)

        bad_sorry = _valid_broken_receipt()
        bad_sorry["lean_verdict"] = {**bad_sorry["lean_verdict"], "has_sorry": True}  # type: ignore[dict-item]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad_sorry)

    def test_attack_receipt_rejects_forbidden_balance_key(self) -> None:
        bad = _valid_attack_receipt(u1_balance_cu=6868.2)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_attack_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad = _valid_attack_receipt(kernel_authority=1)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_evaluate_pilot_go_stop_rules(self) -> None:
        go = r6f.evaluate_pilot_go_stop(
            {
                "units": 2.4,
                "planted_neg_lean_verified": 4,
                "planted_neg_total": 4,
                "positive_false_positives": 0,
                "gpu_speedup_over_cpu_x": 18.5,
                "session_stopped_cleanly": True,
            }
        )
        self.assertEqual(go["decision"], "GO")

        stop_cu = r6f.evaluate_pilot_go_stop(
            {
                "units": 10.1,
                "planted_neg_lean_verified": 4,
                "planted_neg_total": 4,
                "positive_false_positives": 0,
                "gpu_speedup_over_cpu_x": 20.0,
                "session_stopped_cleanly": True,
            }
        )
        self.assertEqual(stop_cu["decision"], "STOP")

        stop_recall = r6f.evaluate_pilot_go_stop(
            {
                "units": 1.0,
                "planted_neg_lean_verified": 3,
                "planted_neg_total": 4,
                "positive_false_positives": 0,
                "gpu_speedup_over_cpu_x": 20.0,
                "session_stopped_cleanly": True,
            }
        )
        self.assertEqual(stop_recall["decision"], "STOP")

        stop_fp = r6f.evaluate_pilot_go_stop(
            {
                "units": 1.0,
                "planted_neg_lean_verified": 4,
                "planted_neg_total": 4,
                "positive_false_positives": 1,
                "gpu_speedup_over_cpu_x": 20.0,
                "session_stopped_cleanly": True,
            }
        )
        self.assertEqual(stop_fp["decision"], "STOP")

        stop_slow = r6f.evaluate_pilot_go_stop(
            {
                "units": 1.0,
                "planted_neg_lean_verified": 4,
                "planted_neg_total": 4,
                "positive_false_positives": 0,
                "gpu_speedup_over_cpu_x": 3.2,
                "session_stopped_cleanly": True,
            }
        )
        self.assertEqual(stop_slow["decision"], "STOP")

    def test_verify_lean_refutation_source_rejects_forbidden_tokens(self) -> None:
        for bad_src in (
            "theorem bad : True := by sorry\n",
            "theorem bad : 1 = 1 := by native_decide\n",
            "axiom cheat : False\ntheorem bad : False := cheat\n",
        ):
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.verify_lean_refutation_source(bad_src, "bad")


class TestR6DomainAttackersAndScript(unittest.TestCase):
    """Domain-level tests for all 4 Round-6 attack families + remote script rendering."""

    def test_chain1_ball_table_witness_validation_and_search(self) -> None:
        w = r6f.BallTableWitness(den=1, t1=1, t2=1, t3=1, bell_signs=(-1, -1, -1))
        meta = r6f.validate_ball_table_witness(w)
        self.assertEqual(meta["min_eigenvalue_num"], -2)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_ball_table_witness(
                r6f.BallTableWitness(den=1, t1=2, t2=0, t3=0, bell_signs=(-1, -1, -1))
            )
        neg = r6f.attack_chain1_ball_table(enforce_quantum_psd=False, num_seeds=256, verify_lean=False)
        self.assertEqual(neg["verdict"], r6f.VERDICT_CANDIDATE_UNVERIFIED)
        pos = r6f.attack_chain1_ball_table(enforce_quantum_psd=True, num_seeds=256, verify_lean=False)
        self.assertEqual(pos["verdict"], r6f.VERDICT_NO_COUNTEREXAMPLE)

    def test_chain2_gleason_dim2_witness_validation_and_search(self) -> None:
        w = r6f.GleasonDim2Witness(den=4, c1=0, c3=1)
        meta = r6f.validate_gleason_dim2_witness(w)
        self.assertGreater(meta["quadratic_residual_float"], 0.0)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_gleason_dim2_witness(r6f.GleasonDim2Witness(den=4, c1=0, c3=0))
        neg = r6f.attack_chain2_gleason_frame(dim=2, num_seeds=256, verify_lean=False)
        self.assertEqual(neg["verdict"], r6f.VERDICT_CANDIDATE_UNVERIFIED)
        pos = r6f.attack_chain2_gleason_frame(dim=3, num_seeds=128, verify_lean=False)
        self.assertEqual(pos["verdict"], r6f.VERDICT_NO_COUNTEREXAMPLE)

    def test_chain6_desitter_volume_and_bd4d_quadrature(self) -> None:
        tau = 1e-2
        v_exact = r6f.desitter4_diamond_volume(tau, 1.0)
        v_flat = (3.141592653589793 / 24.0) * (tau ** 4)
        c2 = ((v_exact / v_flat) - 1.0) / (tau ** 2)
        self.assertAlmostEqual(c2, -1.0 / 6.0, places=4)
        bd_hi = r6f.mean_bd4_desitter_const_one(200000.0, H=1.0)
        self.assertAlmostEqual(bd_hi, -6.0, delta=0.25)

        neg = r6f.attack_chain6_desitter_bd4d(
            claimed_const_one_coeff=Fraction(6, 1), H=1.0, verify_lean=False
        )
        self.assertEqual(neg["verdict"], r6f.VERDICT_CANDIDATE_UNVERIFIED)
        pos = r6f.attack_chain6_desitter_bd4d(
            claimed_const_one_coeff=Fraction(-6, 1), H=1.0, verify_lean=False
        )
        self.assertEqual(pos["verdict"], r6f.VERDICT_NO_COUNTEREXAMPLE)

    def test_forge2_cartpole_zoh_attack_negative_and_positive(self) -> None:
        neg = r6f.attack_forge2_cartpole_zoh(
            detune_controller=True, num_seeds=256, horizon=6, verify_lean=False
        )
        self.assertEqual(neg["verdict"], r6f.VERDICT_CANDIDATE_UNVERIFIED)
        pos = r6f.attack_forge2_cartpole_zoh(
            detune_controller=False, num_seeds=256, horizon=6, verify_lean=False
        )
        self.assertEqual(pos["verdict"], r6f.VERDICT_NO_COUNTEREXAMPLE)

    def test_colab_pilot_gpu_script_has_fp64_watchdog_and_zero_pii(self) -> None:
        script = r6f.build_colab_r6_pilot_gpu_script(batch_size=1024, ttl_minutes=20)
        compile(script, "<gpu3_r6_pilot_worker>", "exec")
        self.assertIn('JAX_ENABLE_X64', script)
        self.assertIn("@jax.jit", script)
        self.assertIn("runtime.unassign()", script)
        self.assertIn("__R6_RESULT_JSON__:", script)
        self.assertNotIn("balance_cu", script)

    def test_local_calibration_with_stock_lean_v437(self) -> None:
        try:
            locate_lean()
        except LeanCheckError:
            self.skipTest("Lean v4.37.0 binary not installed in this environment")
        res = r6f.run_local_pilot_calibration(num_seeds=512, seed=20261230, verify_lean=True)
        self.assertEqual(res["planted_neg_lean_verified"], 4)
        self.assertEqual(res["positive_false_positives"], 0)
        for key in ("PILOT-NEG-1", "PILOT-NEG-2", "PILOT-NEG-3", "PILOT-NEG-4"):
            lv = res["negative_controls"][key]["lean_verdict"]
            self.assertTrue(lv["accepted"])
            self.assertFalse(lv["has_sorry"])
            self.assertEqual(lv["lean_version"], "4.37.0")

    def test_execute_r6_pilot_u1_guards_and_fakecolab_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            missing_spec = root / "missing.md"
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.execute_r6_pilot_u1(
                    artifact_dir=root / "art",
                    pilot_spec_path=missing_spec,
                )
            spec = root / "pilot.md"
            spec.write_text("# GPU-3 Pilot Spec\nQuestion / GO / STOP\n", encoding="utf-8")
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.execute_r6_pilot_u1(
                    artifact_dir=root / "art",
                    pilot_spec_path=spec,
                    max_cu=12.0,
                )
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.execute_r6_pilot_u1(
                    artifact_dir=root / "art",
                    pilot_spec_path=spec,
                    sku="l4",
                    fallback_skus=("g4",),
                )

            try:
                locate_lean()
            except LeanCheckError:
                return

            cloud = FakeColab()
            fake_gpu_raw = {
                "schema": "physproof-gpu3-r6-pilot-gpu-raw/v1",
                "epistemic_class": "CLASS_C_NUMERICAL_CANDIDATE",
                "jax_version": "0.5.0-fake",
                "jax_enable_x64": True,
                "devices": ["cuda:0"],
                "seed": 20261230,
                "batch_size": 65536,
                "neg_chain1": {"best_t": [1.0, 1.0, 1.0], "best_signs": [-1, -1, -1]},
                "pos_chain1": {"best_min_eig": 0.0},
                "neg_chain2": {"best_c1": 0.0, "best_c3": 0.25},
                "pos_chain2": {"max_residual": 1e-15},
                "chain6_vol": {"vol_subleading_c2_est": -1.0 / 6.0},
                "neg_forge2": {
                    "best_s0": [
                        -32374 / r6f.Q_SCALE,
                        -519196 / r6f.Q_SCALE,
                        49063 / r6f.Q_SCALE,
                        704147 / r6f.Q_SCALE,
                    ]
                },
                "pos_forge2": {"max_v": 0.0005},
                "bench_wall_s": 0.05,
                "total_gpu_wall_s": 0.1,
                "verdict": "COMPLETED",
            }
            cloud.on_exec = lambda slot, args, stdin: (
                0,
                "__R6_RESULT_JSON__:" + json.dumps(fake_gpu_raw, sort_keys=True) + "\n",
            )
            cloud.on_transfer = lambda slot, args: (1, "not found")

            receipt = r6f.execute_r6_pilot_u1(
                artifact_dir=root / "art_run",
                pilot_spec_path=spec,
                sku="h100",
                max_cu=10.0,
                ttl_minutes=20,
                batch_size=65536,
                live_telemetry=False,
                runner=cloud.run,
            )
            self.assertEqual(receipt["compute_pool"], "U1")
            self.assertEqual(receipt["allocated_sku"], "h100")
            self.assertTrue(receipt["session_stopped_cleanly"])
            self.assertEqual(receipt["planted_neg_lean_verified"], 4)
            self.assertEqual(receipt["positive_false_positives"], 0)
            self.assertEqual(receipt["go_stop"]["decision"], "GO")
            self.assertEqual(cloud.running(), [])


if __name__ == "__main__":
    unittest.main()
