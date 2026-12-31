"""Unit, guard, artifact-parity, and Lean v4.37.0 tests for `campaigns.r6_statement_falsifier` (GPU-3 Round 6).

Pure Python >= 3.10 standard library only (`KERNEL_AUTHORITY == 0`, zero PII, zero GPU required).
All hermetic guard tests in `TestR6StatementFalsifierGuards` have zero external binary or docs
dependencies and are NEVER skipped so they serve as positive/negative controls for
`guards.guard_mutation`.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

from campaigns import r6_statement_falsifier as r6f
from campaigns.colab_runner import CircuitBreakerTrippedError, SiblingSessionProtectionError
from campaigns.fleet_arbiter import SlotPoolState
from campaigns.r6_gpu_queue import R6SpendLedger
from forge.lean_check import LeanCheckError, locate_lean
from tests.fake_colab import FakeColab


def _valid_attack_receipt(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema": r6f.SCHEMA_R6_ATTACK_RECEIPT,
        "kernel_authority": 0,
        "timestamp_utc": "2026-12-30T23:45:00Z",
        "run_id": "gpu-3-unit-test",
        "commit": "1bee717",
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


def _valid_sweep_summary() -> dict[str, object]:
    return {
        "schema": r6f.SCHEMA_R6_SWEEP_SUMMARY,
        "kernel_authority": 0,
        "timestamp_utc": "2026-12-31T10:52:00Z",
        "lane": "GPU-3",
        "total_cloud_cu": 0.0,
        "phase1_tally": {
            "total_modules": 3,
            "attackable_modules": 2,
            "not_attackable_modules": 1,
            "total_phase1_targets": 44,
            "attackable_targets": 25,
            "not_attackable_targets": 19,
            "broken_lean_verified_count": 1,
            "candidate_unverified_count": 0,
        },
        "phase1_records": [
            {
                "id": "R6-01",
                "lane": "chain-1a",
                "classification": r6f.CLASSIFICATION_ATTACKABLE,
                "phase1_target_count": 6,
                "initial_verdict": r6f.VERDICT_NO_COUNTEREXAMPLE,
                "final_verdict": r6f.VERDICT_NO_COUNTEREXAMPLE,
                "units": 0.0,
                "epistemic_note": r6f.COMPUTED_NOT_PROVED_NOTE,
            },
            {
                "id": "R6-02",
                "lane": "chain-12-partb",
                "classification": r6f.CLASSIFICATION_ATTACKABLE,
                "phase1_target_count": 19,
                "initial_verdict": r6f.VERDICT_BROKEN_LEAN_VERIFIED,
                "final_verdict": r6f.VERDICT_NO_COUNTEREXAMPLE,
                "units": 0.0,
                "epistemic_note": r6f.COMPUTED_NOT_PROVED_NOTE,
                "exact_witness": {"card_S": 2, "actual_lhs_exact": "4/sqrt(6)"},
                "lean_verdict": {
                    "accepted": True,
                    "lean_version": "4.37.0",
                    "axioms": ["Classical.choice", "Quot.sound", "propext"],
                    "has_sorry": False,
                },
            },
            {
                "id": "R6-03",
                "lane": "chain-3",
                "classification": r6f.CLASSIFICATION_NOT_ATTACKABLE,
                "phase1_target_count": 19,
                "initial_verdict": r6f.VERDICT_NOT_ATTACKABLE,
                "final_verdict": r6f.VERDICT_NOT_ATTACKABLE,
                "units": 0.0,
                "epistemic_note": "NOT_NUMERICALLY_ATTACKABLE (infinite-dim Type III_1).",
            },
        ],
        "phase2_open_conjectures_survey": {
            "total_inventoried": 1,
            "genuinely_open_finite_attackable": 0,
            "decision": "STOP",
            "cloud_cu_spent": 0.0,
            "items": [
                {
                    "id": 1,
                    "name": "Riemann Hypothesis",
                    "numerically_falsifiable_small_d": False,
                    "decision": "SKIP_0CU",
                }
            ],
        },
    }


def _healthy_slots() -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=5000.0),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2000.0),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2000.0),
    )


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
                slot_balance_cu=3505.0,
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
        bad = _valid_attack_receipt(u1_balance_cu=5000.0)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_attack_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad = _valid_attack_receipt(kernel_authority=1)
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.assert_r6_attack_receipt_valid(bad)

    def test_sweep_summary_validator_accepts_valid_summary(self) -> None:
        r6f.validate_r6_sweep_summary(_valid_sweep_summary())

    def test_sweep_summary_validator_rejects_module_split_mismatch(self) -> None:
        bad = copy.deepcopy(_valid_sweep_summary())
        # Keep attackable + not_attackable == total_modules (3) while swapping counts (1+2 vs actual 2+1)
        bad["phase1_tally"]["attackable_modules"] = 1  # type: ignore[index]
        bad["phase1_tally"]["not_attackable_modules"] = 2  # type: ignore[index]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_r6_sweep_summary(bad)

    def test_sweep_summary_validator_rejects_broken_count_mismatch(self) -> None:
        bad = copy.deepcopy(_valid_sweep_summary())
        bad["phase1_tally"]["broken_lean_verified_count"] = 0  # type: ignore[index]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_r6_sweep_summary(bad)

    def test_sweep_summary_validator_rejects_phase2_go_when_zero_open(self) -> None:
        bad = copy.deepcopy(_valid_sweep_summary())
        bad["phase2_open_conjectures_survey"]["decision"] = "GO"  # type: ignore[index]
        with self.assertRaises(r6f.R6FalsifierError):
            r6f.validate_r6_sweep_summary(bad)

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

        for bad_kwargs in (
            {"units": 10.1, "planted_neg_lean_verified": 4, "planted_neg_total": 4,
             "positive_false_positives": 0, "gpu_speedup_over_cpu_x": 20.0, "session_stopped_cleanly": True},
            {"units": 1.0, "planted_neg_lean_verified": 3, "planted_neg_total": 4,
             "positive_false_positives": 0, "gpu_speedup_over_cpu_x": 20.0, "session_stopped_cleanly": True},
            {"units": 1.0, "planted_neg_lean_verified": 4, "planted_neg_total": 4,
             "positive_false_positives": 1, "gpu_speedup_over_cpu_x": 20.0, "session_stopped_cleanly": True},
            {"units": 1.0, "planted_neg_lean_verified": 4, "planted_neg_total": 4,
             "positive_false_positives": 0, "gpu_speedup_over_cpu_x": 3.2, "session_stopped_cleanly": True},
        ):
            self.assertEqual(r6f.evaluate_pilot_go_stop(bad_kwargs)["decision"], "STOP")

    def test_verify_lean_refutation_source_rejects_forbidden_tokens(self) -> None:
        r6f.scan_forbidden_lean_tokens("theorem ok : 1 + 1 = 2 := rfl\n")
        for bad_src in (
            "theorem bad : True := by sorry\n",
            "theorem bad : 1 = 1 := by native_decide\n",
            "axiom cheat : False\ntheorem bad : False := cheat\n",
        ):
            with self.assertRaises(r6f.R6FalsifierError):
                r6f.scan_forbidden_lean_tokens(bad_src)


class TestR6DomainAttackersAndScript(unittest.TestCase):
    """Domain-level tests for all 4 Round-6 attack families, CHAIN-12 2-chain check & remote script."""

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

    def test_chain12_two_chain_4d_action_exact_rational_refutation(self) -> None:
        res = r6f.check_chain12_two_chain_4d_action()
        self.assertEqual(res["chain1_4d_units_of_c4"], 1)
        self.assertEqual(res["chain2_4d_units_of_c4"], 1)
        self.assertEqual(res["chain3_4d_units_of_c4"], 10)
        self.assertEqual(res["chain2_2d_units_of_c2"], 0)
        self.assertTrue(res["refutes_claimed_zero_in_4d"])

    def test_colab_pilot_gpu_script_has_fp64_watchdog_and_zero_pii(self) -> None:
        script = r6f.build_colab_r6_pilot_gpu_script(batch_size=1024, ttl_minutes=20)
        compile(script, "<gpu3_r6_pilot_worker>", "exec")
        self.assertIn("JAX_ENABLE_X64", script)
        self.assertIn("@jax.jit", script)
        self.assertIn("runtime.unassign()", script)
        self.assertIn("pilot_go_checks_passed", script)
        self.assertIn("__R6_RESULT_JSON__:", script)
        self.assertNotIn("balance_cu", script)

    def test_execute_r6_pilot_u1_rejects_bad_spec_cap_and_sku(self) -> None:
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


class TestR6SweepSummaryArtifact(unittest.TestCase):
    """Validates the committed Round-6 GPU-3 sweep summary JSON directly (zero GPU/Lean required)."""

    def test_committed_gpu3_sweep_summary_json_is_valid_and_consistent(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        summary_path = (
            repo_root / "docs" / "research" / "2026-12-31_gpu3_r6_counterexample_sweep_summary.json"
        )
        if not summary_path.is_file():
            self.skipTest("docs/research/ not staged in isolated guard_mutation sandbox")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        r6f.validate_r6_sweep_summary(summary)

        tally = summary["phase1_tally"]
        self.assertEqual(tally["total_modules"], 29)
        self.assertEqual(tally["total_lean_files"], 35)
        self.assertEqual(tally["attackable_modules"], 20)
        self.assertEqual(tally["not_attackable_modules"], 9)
        self.assertEqual(tally["total_phase1_targets"], 649)
        self.assertEqual(tally["attackable_targets"], 441)
        self.assertEqual(tally["not_attackable_targets"], 208)
        self.assertEqual(tally["broken_lean_verified_count"], 2)
        self.assertEqual(tally["candidate_unverified_count"], 0)
        self.assertEqual(summary["total_cloud_cu"], 0.0)
        self.assertEqual(summary["phase2_open_conjectures_survey"]["total_inventoried"], 15)
        self.assertEqual(
            summary["phase2_open_conjectures_survey"]["genuinely_open_finite_attackable"], 0
        )
        self.assertEqual(summary["phase2_open_conjectures_survey"]["decision"], "STOP")


class TestR6StatementFalsifierLean(unittest.TestCase):
    """Stock Lean v4.37.0 verification & V3.1 R6GpuQueue FakeColab lifecycle tests."""

    def test_chain12_two_chain_factor_verified_in_stock_lean_v437(self) -> None:
        try:
            locate_lean()
        except LeanCheckError:
            self.skipTest("Lean v4.37.0 binary not installed in this environment")
        decl, src = r6f.emit_chain12_two_chain_ratio_lean()
        lv = r6f.verify_lean_refutation_source(src, decl)
        self.assertTrue(lv["accepted"])
        self.assertFalse(lv["has_sorry"])
        self.assertEqual(lv["axioms"], [])
        self.assertEqual(lv["lean_version"], "4.37.0")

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

    def test_execute_r6_pilot_u1_fakecolab_lifecycle_with_lean(self) -> None:
        try:
            locate_lean()
        except LeanCheckError:
            self.skipTest("Lean v4.37.0 binary not installed in this environment")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = root / "pilot.md"
            spec.write_text("# GPU-3 Pilot Spec\nQuestion / GO / STOP\n", encoding="utf-8")

            cloud = FakeColab()
            fake_gpu_raw = {
                "schema": "physproof-gpu3-r6-pilot-gpu-raw/v1",
                "epistemic_class": "CLASS_C_NUMERICAL_CANDIDATE",
                "jax_version": "0.5.0-fake",
                "jax_enable_x64": True,
                "devices": ["cuda:0"],
                "seed": 20261230,
                "batch_size": 65536,
                "pilot_go_checks_passed": 4.0,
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

            led = R6SpendLedger(root / "r6_test_ledger.json")
            bal_calls = {"u1": [5000.0, 4999.95]}

            def _balance_reader(slot: str) -> float:
                seq = bal_calls.get(slot, [2000.0])
                return seq.pop(0) if len(seq) > 1 else seq[0]

            receipt = r6f.execute_r6_pilot_u1(
                artifact_dir=root / "art_run",
                pilot_spec_path=spec,
                sku="h100",
                max_cu=10.0,
                ttl_minutes=20,
                batch_size=65536,
                commit="1bee717",
                ledger=led,
                allow_test_ledger=True,
                slots=_healthy_slots(),
                utc_date="2026-12-31",
                balance_reader=_balance_reader,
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
