#!/usr/bin/env python3
"""Unit tests (positive + negative controls) for `campaigns/r8_teach_exam.py`.

Strictly uses synthetic in-memory fixtures and `tempfile.TemporaryDirectory()`.
Never reads or opens `round8/exam/` or `round8/goals/`, and never invokes local Lean.
Pure Python >= 3.10 standard library (zero PyTorch required).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from campaigns.r8_teach_baselines import GoalRecord, PremiseRecord, SplitLeakageError, TwoStepSearchFinder
from campaigns.r8_teach_exam import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    DEFAULT_LEAN_NUM_THREADS,
    EPISTEMIC_LABEL,
    EXAM_ARMS,
    KERNEL_AUTHORITY,
    MAX_ABSTENTION_SCALAR_PARAMS,
    MAX_CALIBRATION_GRID_SIZE,
    MAX_INFRA_RETRIES,
    REQUIRED_PROVER_MODEL,
    AbstentionGateConfig,
    AbstentionGateError,
    BlindingViolationError,
    CandidateIndexMismatchError,
    FreezeManifestError,
    GenerationSplitError,
    LowDofAbstentionGate,
    TeachExamError,
    TeachExamGoal,
    TeachGoalLeanVerifier,
    assert_disjoint_from_exam,
    assert_low_dof_abstention_gate,
    assert_strict_neon_xhigh,
    assert_zero_extra_tool_calls,
    build_blind_prover_prompt,
    build_interleaved_arm_schedule,
    build_matched_generation_splits,
    build_teach_freeze_manifest,
    calibrate_abstention_gate_on_practice,
    check_teach_candidate_structure_and_pin,
    compute_abstention_config_sha256,
    detect_goal_namespaces,
    evaluate_t2_four_arm_results,
    evaluate_t3_generations,
    format_retrieval_packet,
    main as exam_cli_main,
    parse_print_axioms_multiline_strict,
    should_abstain,
    verify_axiom_tier,
    verify_teach_freeze_manifest,
)
from campaigns.r8_teach_extract import (
    SNAPSHOT_COMMIT,
    SorryAxLeakageError,
    T3ContaminationError,
    compute_ubiquitous_filter,
    compute_normalized_type_graph_hash,
    save_ubiquitous_filter,
)
from guards.model_policy import ModelPolicyViolationError


def _fake_sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_expr_graph(const_name: str, extra_const: str = "Nat") -> dict[str, object]:
    return {
        "root": 0,
        "node_count": 3,
        "edge_count": 2,
        "truncated": False,
        "nodes": [
            {"id": 0, "kind": "forallE", "binder_info": "default"},
            {"id": 1, "kind": "const", "name": const_name},
            {"id": 2, "kind": "const", "name": extra_const},
        ],
        "edges": [
            [0, 1, "forall_dom"],
            [0, 2, "forall_body"],
        ],
    }


def _make_synthetic_corpus_and_practice() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    corpus: list[dict[str, object]] = [
        {
            "name": "PhysProof.Quantum.bell_bound",
            "module": "PhysProof.Quantum.Bell",
            "kind": "theorem",
            "statement": "theorem bell_bound (x : Real) : PhysProof.Quantum.CHSH x <= 2",
            "constants": ["PhysProof.Quantum.CHSH", "Real"],
            "module_imports": ["Mathlib.Data.Real.Basic"],
            "decl_index": 0,
            "type_graph": _make_expr_graph("PhysProof.Quantum.CHSH"),
        },
        {
            "name": "TauCeti.Metric.geodesic_norm",
            "module": "TauCeti.Metric.Basic",
            "kind": "theorem",
            "statement": "theorem geodesic_norm (g : TauCeti.Metric.Tensor) : TauCeti.Metric.norm g >= 0",
            "constants": ["TauCeti.Metric.Tensor", "TauCeti.Metric.norm"],
            "module_imports": ["Mathlib.Data.Real.Basic"],
            "decl_index": 0,
            "type_graph": _make_expr_graph("TauCeti.Metric.Tensor"),
        },
        {
            "name": "PhysProof.Thermo.entropy_mono",
            "module": "PhysProof.Thermo.Entropy",
            "kind": "theorem",
            "statement": "theorem entropy_mono (s : Real) : PhysProof.Thermo.entropy s >= 0",
            "constants": ["PhysProof.Thermo.entropy", "Real"],
            "module_imports": ["Mathlib.Data.Real.Basic"],
            "decl_index": 0,
            "type_graph": _make_expr_graph("PhysProof.Thermo.entropy"),
        },
        {
            "name": "Mathlib.Algebra.add_comm_helper",
            "module": "Mathlib.Algebra.Order",
            "kind": "theorem",
            "statement": "theorem add_comm_helper (a b : Nat) : a + b = b + a",
            "constants": ["Nat", "HAdd.hAdd"],
            "module_imports": [],
            "decl_index": 0,
            "type_graph": _make_expr_graph("HAdd.hAdd"),
        },
    ]

    practice: list[dict[str, object]] = [
        {
            "goal_id": "prac_pp_1",
            "statement": "theorem prac_pp_1 (x : Real) : PhysProof.Quantum.CHSH x <= 2",
            "source_module": "PhysProof.Practice.P1",
            "imports": ["PhysProof.Quantum.Bell"],
            "constants": ["PhysProof.Quantum.CHSH", "Real"],
            "split": "practice",
            "gold_premises": ["PhysProof.Quantum.bell_bound"],
        },
        {
            "goal_id": "prac_tc_2",
            "statement": "theorem prac_tc_2 (g : TauCeti.Metric.Tensor) : TauCeti.Metric.norm g >= 0",
            "source_module": "TauCeti.Practice.P2",
            "imports": ["TauCeti.Metric.Basic"],
            "constants": ["TauCeti.Metric.Tensor", "TauCeti.Metric.norm"],
            "split": "practice",
            "gold_premises": ["TauCeti.Metric.geodesic_norm"],
        },
        {
            "goal_id": "prac_ml_3",
            "statement": "theorem prac_ml_3 (n : Nat) : n + 0 = n",
            "source_module": "Mathlib.Practice.P3",
            "imports": ["Mathlib.Algebra.Order"],
            "constants": ["Nat"],
            "split": "practice",
            "gold_premises": ["Mathlib.Data.Nat.add_zero_missing"],
        },
        {
            "goal_id": "prac_ml_4",
            "statement": "theorem prac_ml_4 (m : Nat) : m * 1 = m",
            "source_module": "Mathlib.Practice.P4",
            "imports": ["Mathlib.Algebra.Order"],
            "constants": ["Nat"],
            "split": "practice",
            "gold_premises": ["Mathlib.Data.Nat.mul_one_missing"],
        },
    ]
    return corpus, practice


class _MockScoreFinder:
    """Deterministic synthetic neural finder returning controllable high/low confidence hits."""

    def __init__(self, hits_by_goal: dict[str, list[tuple[str, float]]], name: str = "neural_mock") -> None:
        self.hits_by_goal = hits_by_goal
        self.name = name

    def rank(self, goal: GoalRecord, k: int = 10, *, allowed_candidates=None) -> list[tuple[str, float]]:
        items = list(self.hits_by_goal.get(goal.goal_id, []))
        if allowed_candidates is not None:
            allowed = set(allowed_candidates)
            items = [pair for pair in items if pair[0] in allowed]
        return items[:k]


class TestLowDofAbstentionGate(unittest.TestCase):
    def test_abstention_config_and_should_abstain_positive_control(self) -> None:
        cfg = AbstentionGateConfig(
            finder_name="neural_gated",
            min_top1_score=0.55,
            min_top1_top2_margin=0.10,
            allow_custom_physproof_tauceti=True,
            max_scalar_params=MAX_ABSTENTION_SCALAR_PARAMS,
        )
        verdict = assert_low_dof_abstention_gate(cfg)
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["scalar_param_count"], 2)

        goal_pp = GoalRecord(
            goal_id="g_pp",
            statement="theorem g_pp : PhysProof.Quantum.CHSH x <= 2",
            imports=("PhysProof.Quantum.Bell",),
            constants=("PhysProof.Quantum.CHSH",),
        )
        abstain, reason = should_abstain(
            [("PhysProof.Quantum.bell_bound", 0.90), ("Mathlib.Other", 0.40)],
            goal_pp,
            cfg,
        )
        self.assertFalse(abstain)
        self.assertEqual(reason, "pass_physproof")

        goal_tc = GoalRecord(
            goal_id="g_tc",
            statement="theorem g_tc : TauCeti.Metric.norm g >= 0",
            imports=("TauCeti.Metric.Basic",),
            constants=("TauCeti.Metric.norm",),
        )
        abstain_tc, reason_tc = should_abstain(
            [("TauCeti.Metric.geodesic_norm", 0.85), ("Mathlib.Other", 0.50)],
            goal_tc,
            cfg,
        )
        self.assertFalse(abstain_tc)
        self.assertEqual(reason_tc, "pass_tauceti")

        # Single hit above min_top1_score passes (margin only checked when len(hits) >= 2)
        abstain_one, _ = should_abstain([("PhysProof.Quantum.bell_bound", 0.70)], goal_pp, cfg)
        self.assertFalse(abstain_one)

        # Wrapper API check
        mock_finder = _MockScoreFinder({"g_pp": [("PhysProof.Quantum.bell_bound", 0.90), ("Other", 0.30)]})
        gate = LowDofAbstentionGate(mock_finder, cfg)
        self.assertEqual(len(gate.rank(goal_pp, k=5)), 2)

    def test_abstention_rejects_over_2_scalar_params(self) -> None:
        with self.assertRaises(AbstentionGateError):
            assert_low_dof_abstention_gate(
                AbstentionGateConfig(finder_name="bad", max_scalar_params=3)
            )
        with self.assertRaises(AbstentionGateError):
            assert_low_dof_abstention_gate(
                AbstentionGateConfig(
                    finder_name="bad_extra",
                    extra_scalar_params={"min_top1_top5_margin": 0.2},
                )
            )
        with self.assertRaises(AbstentionGateError):
            assert_low_dof_abstention_gate(
                {
                    "finder_name": "bad_dict",
                    "min_top1_score": 0.5,
                    "min_top1_top2_margin": 0.1,
                    "max_top10_entropy": 1.2,
                }
            )

    def test_abstention_rejects_nonfinite_and_negative_margin_thresholds(self) -> None:
        for bad_score in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(AbstentionGateError):
                assert_low_dof_abstention_gate(
                    AbstentionGateConfig(finder_name="bad", min_top1_score=bad_score)
                )
        for bad_margin in (float("nan"), float("inf"), -0.01):
            with self.assertRaises(AbstentionGateError):
                assert_low_dof_abstention_gate(
                    AbstentionGateConfig(finder_name="bad", min_top1_top2_margin=bad_margin)
                )

    def test_should_abstain_enforces_empty_low_score_and_narrow_margin(self) -> None:
        cfg = AbstentionGateConfig(
            finder_name="neural_gated",
            min_top1_score=0.60,
            min_top1_top2_margin=0.15,
        )
        goal = GoalRecord(goal_id="g1", statement="theorem g1 : True", constants=("PhysProof.X",))

        ab_empty, r_empty = should_abstain([], goal, cfg)
        self.assertTrue(ab_empty)
        self.assertEqual(r_empty, "empty_hits")

        ab_low, r_low = should_abstain([("A", 0.50), ("B", 0.10)], goal, cfg)
        self.assertTrue(ab_low)
        self.assertIn("low_top1_score", r_low)

        ab_margin, r_margin = should_abstain([("A", 0.80), ("B", 0.72)], goal, cfg)
        self.assertTrue(ab_margin)
        self.assertIn("low_top1_top2_margin", r_margin)

        ab_nan, r_nan = should_abstain([("A", float("nan")), ("B", 0.1)], goal, cfg)
        self.assertTrue(ab_nan)
        self.assertEqual(r_nan, "non_finite_top1_score")

    def test_detect_goal_namespaces_recognizes_physproof_tauceti_and_mathlib(self) -> None:
        both = detect_goal_namespaces(
            "import Mathlib.Data.Real.Basic\nimport PhysProof.QFT\nimport TauCeti.Core\n"
            "theorem t : PhysProof.QFT.State -> TauCeti.Core.Energy := by sorry"
        )
        self.assertTrue(both["has_physproof"])
        self.assertTrue(both["has_tauceti"])
        self.assertTrue(both["has_mathlib"])
        self.assertTrue(both["has_custom_domain"])
        self.assertEqual(both["namespaces"], ["Mathlib", "PhysProof", "TauCeti"])

        tc_only = detect_goal_namespaces({"source_module": "TauCeti.Order.Main", "statement": "theorem x : True"})
        self.assertFalse(tc_only["has_physproof"])
        self.assertTrue(tc_only["has_tauceti"])
        self.assertTrue(tc_only["has_custom_domain"])

        ml_only = detect_goal_namespaces({"imports": ["Mathlib.Topology.Basic"], "statement": "theorem y : True"})
        self.assertFalse(ml_only["has_custom_domain"])
        self.assertTrue(ml_only["has_mathlib"])

    def test_calibrate_abstention_gate_positive_control_both_neural_and_two_step(self) -> None:
        corpus, practice = _make_synthetic_corpus_and_practice()
        neural_mock = _MockScoreFinder(
            {
                "prac_pp_1": [("PhysProof.Quantum.bell_bound", 0.92), ("PhysProof.Thermo.entropy_mono", 0.25)],
                "prac_tc_2": [("TauCeti.Metric.geodesic_norm", 0.88), ("PhysProof.Thermo.entropy_mono", 0.30)],
                "prac_ml_3": [("Mathlib.Algebra.add_comm_helper", 0.20), ("PhysProof.Thermo.entropy_mono", 0.19)],
                "prac_ml_4": [("Mathlib.Algebra.add_comm_helper", 0.18), ("PhysProof.Thermo.entropy_mono", 0.17)],
            },
            name="neural_gated",
        )
        cal_neural = calibrate_abstention_gate_on_practice(neural_mock, practice, corpus)
        self.assertEqual(cal_neural["grid_size"], 20)
        self.assertLessEqual(cal_neural["grid_size"], MAX_CALIBRATION_GRID_SIZE)
        # Should abstain on the 2 low-score noise goals, achieving higher utility than always-show
        self.assertGreater(cal_neural["practice_utility"], cal_neural["always_show_utility"])
        self.assertAlmostEqual(cal_neural["practice_abstain_rate"], 0.5, places=6)
        self.assertAlmostEqual(cal_neural["practice_recall_when_shown"], 1.0, places=6)
        self.assertEqual(
            cal_neural["config_sha256"],
            compute_abstention_config_sha256(cal_neural["config"]),
        )

        # Identical calibration pipeline works for `two_step_gated` control arm
        two_step = TwoStepSearchFinder(corpus)
        cal_two_step = calibrate_abstention_gate_on_practice(
            two_step, practice, corpus, finder_name="two_step_gated"
        )
        self.assertEqual(cal_two_step["finder_name"], "two_step_gated")
        self.assertEqual(cal_two_step["grid_size"], 20)
        self.assertTrue(assert_low_dof_abstention_gate(cal_two_step["config"])["ok"])

    def test_calibrate_abstention_gate_rejects_oversized_grid_and_exam_split_leakage(self) -> None:
        corpus, practice = _make_synthetic_corpus_and_practice()
        two_step = TwoStepSearchFinder(corpus)

        # 64 x 64 = 4,096 combos MUST fail closed (> MAX_CALIBRATION_GRID_SIZE = 36)
        big_q = tuple(i / 63.0 for i in range(64))
        with self.assertRaises(AbstentionGateError):
            calibrate_abstention_gate_on_practice(
                two_step,
                practice,
                corpus,
                score_quantiles=big_q,
                margin_quantiles=big_q,
            )

        # Exam split leakage MUST fail closed
        leaked_exam = [dict(practice[0], split="exam")]
        with self.assertRaises(SplitLeakageError):
            calibrate_abstention_gate_on_practice(two_step, leaked_exam, corpus)


class TestPreEvalFreezeManifest(unittest.TestCase):
    def _build_temp_freeze(self, tmp_dir: Path) -> tuple[dict[str, object], dict[str, Path]]:
        files: dict[str, Path] = {}
        rel_map: dict[str, str] = {}
        for key, content in (
            ("primary_checkpoint", b"synthetic-ckpt-bytes-v1"),
            ("vocab", b'{"token_to_id":{"<PAD>":0}}'),
            ("ubiquitous_filter", b'{"ubiquitous_constants":["Eq"]}'),
            ("tactic_meta_constants", b'{"tactic_meta_constants":["Mathlib.Tactic.Ring.mul_pf"]}'),
            ("practice_40_goals", b'{"goal_id":"p1"}\n'),
            ("sealed_exam_120_goals", b'{"goal_id":"e1"}\n'),
        ):
            rel = f"locks/{key}.dat"
            fp = tmp_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(content)
            files[key] = fp
            rel_map[key] = rel

        neural_cfg = AbstentionGateConfig(
            finder_name="neural_gated", min_top1_score=0.55, min_top1_top2_margin=0.08
        )
        two_step_cfg = AbstentionGateConfig(
            finder_name="two_step_gated", min_top1_score=12.0, min_top1_top2_margin=2.0
        )
        manifest = build_teach_freeze_manifest(
            primary_model_arch="hybrid_reranker",
            primary_seed_or_ensemble="ensemble_3seed_20270101_20270102_20270103",
            primary_checkpoint_sha256=hashlib.sha256(files["primary_checkpoint"].read_bytes()).hexdigest(),
            neural_abstention_config=neural_cfg,
            two_step_abstention_config=two_step_cfg,
            vocab_sha256=hashlib.sha256(files["vocab"].read_bytes()).hexdigest(),
            ubiquitous_filter_sha256=hashlib.sha256(files["ubiquitous_filter"].read_bytes()).hexdigest(),
            tactic_meta_constants_sha256=hashlib.sha256(
                files["tactic_meta_constants"].read_bytes()
            ).hexdigest(),
            practice_40_goals_sha256=hashlib.sha256(files["practice_40_goals"].read_bytes()).hexdigest(),
            sealed_exam_120_goals_sha256=hashlib.sha256(
                files["sealed_exam_120_goals"].read_bytes()
            ).hexdigest(),
            prover_model=REQUIRED_PROVER_MODEL,
            locked_files=rel_map,
        )
        return manifest, files

    def test_build_and_verify_freeze_manifest_positive_control_with_disk_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-freeze-") as td:
            root = Path(td)
            manifest, files = self._build_temp_freeze(root)
            res = verify_teach_freeze_manifest(manifest, verify_files_on_disk=True, base_dir=root)
            self.assertTrue(res["ok"])
            self.assertEqual(res["prover_model"], REQUIRED_PROVER_MODEL)
            self.assertEqual(len(res["verified_disk_files"]), 6)

            # Also passes when verified via explicit file_paths mapping
            res2 = verify_teach_freeze_manifest(
                {k: v for k, v in manifest.items() if k not in ("locked_files", "manifest_sha256")},
                verify_files_on_disk=True,
                file_paths=files,
            )
            self.assertTrue(res2["ok"])

    def test_verify_freeze_rejects_missing_two_step_gated_or_abstention_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-freeze-neg1-") as td:
            manifest, _ = self._build_temp_freeze(Path(td))

            bad_missing = json.loads(json.dumps(manifest))
            del bad_missing["abstention_configs"]["two_step_gated"]
            bad_missing["abstention_thresholds_sha256"] = compute_abstention_config_sha256(
                bad_missing["abstention_configs"]
            )
            del bad_missing["manifest_sha256"]
            with self.assertRaises(FreezeManifestError):
                verify_teach_freeze_manifest(bad_missing, verify_files_on_disk=False)

            bad_sha = json.loads(json.dumps(manifest))
            bad_sha["abstention_configs"]["two_step_gated"]["min_top1_score"] = 999.0
            del bad_sha["manifest_sha256"]
            with self.assertRaises(FreezeManifestError):
                verify_teach_freeze_manifest(bad_sha, verify_files_on_disk=False)

    def test_verify_freeze_rejects_disk_hash_mismatch_and_malformed_sha(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-freeze-neg2-") as td:
            root = Path(td)
            manifest, files = self._build_temp_freeze(root)

            # Mutate locked checkpoint file on disk -> must fail closed!
            files["primary_checkpoint"].write_bytes(b"tampered-weights")
            with self.assertRaises(FreezeManifestError):
                verify_teach_freeze_manifest(manifest, verify_files_on_disk=True, base_dir=root)

            # Malformed SHA-256 string -> must fail closed!
            bad_hex = json.loads(json.dumps(manifest))
            bad_hex["vocab_sha256"] = "not-a-64-hex-sha"
            del bad_hex["manifest_sha256"]
            with self.assertRaises(FreezeManifestError):
                verify_teach_freeze_manifest(bad_hex, verify_files_on_disk=False)

    def test_verify_freeze_rejects_banned_and_non_xhigh_prover_models(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-freeze-neg3-") as td:
            manifest, _ = self._build_temp_freeze(Path(td))
            for bad_model in (
                "Gemini Flash",
                "Gemini Carbon (High)",
                "Gemini Argon",
                "Gemini Hydrogen",
                "Gemini Neon (High)",
                "inherit",
                "deepseek-ai/DeepSeek-Prover-V2-7B",
            ):
                bad = json.loads(json.dumps(manifest))
                bad["prover_model"] = bad_model
                del bad["manifest_sha256"]
                with self.assertRaises(ModelPolicyViolationError):
                    verify_teach_freeze_manifest(bad, verify_files_on_disk=False)

    def test_verify_freeze_rejects_epistemic_invariant_violations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-freeze-neg4-") as td:
            manifest, _ = self._build_temp_freeze(Path(td))
            for key, bad_val in (
                ("kernel_authority", 1),
                ("epistemic_label", "proved"),
                ("autonomous_rsi_default_enabled", True),
            ):
                bad = json.loads(json.dumps(manifest))
                bad[key] = bad_val
                del bad["manifest_sha256"]
                with self.assertRaises(FreezeManifestError):
                    verify_teach_freeze_manifest(bad, verify_files_on_disk=False)


class TestFourArmBlindExamPrimitivesAndVerifier(unittest.TestCase):
    def test_interleaved_arm_schedule_deterministic_and_back_to_back(self) -> None:
        gids = [f"exam_{i:03d}" for i in range(12)]
        sched1 = build_interleaved_arm_schedule(gids, seed=20270101)
        sched2 = build_interleaved_arm_schedule(gids, seed=20270101)
        self.assertEqual(sched1, sched2)
        self.assertEqual(len(sched1), 48)
        for g_idx, gid in enumerate(gids):
            block = sched1[4 * g_idx : 4 * (g_idx + 1)]
            self.assertEqual({slot["goal_id"] for slot in block}, {gid})
            self.assertEqual({slot["arm"] for slot in block}, set(EXAM_ARMS))
        with self.assertRaises(TeachExamError):
            build_interleaved_arm_schedule(["g1", "g1"])

    def test_format_retrieval_packet_and_blind_prompt_parity_and_proof_stripping(self) -> None:
        self.assertEqual(format_retrieval_packet([]), "")
        hits = [
            {
                "name": "PhysProof.Q.lemma1",
                "module": "PhysProof.Q",
                "kind": "theorem",
                "statement": "theorem lemma1 (n : Nat) : n = n := by rfl",
            },
            {
                "name": "TauCeti.M.def1",
                "module": "TauCeti.M",
                "kind": "def",
                "statement": "def def1 (n : Nat) : Nat := by exact n",
            },
        ]
        pkt = format_retrieval_packet(hits, max_k=10, max_chars=4500)
        self.assertIn("PhysProof.Q.lemma1", pkt)
        self.assertNotIn("by rfl", pkt)
        self.assertNotIn("by exact n", pkt)
        self.assertLessEqual(len(pkt), 4500)

        # Identical prompt wrapper across arms (no arm name leak)
        goal_code = "theorem demo (n : Nat) : n = n := by\n  sorry"
        p_empty = build_blind_prover_prompt(goal_code, "", round_idx=1)
        p_pkt = build_blind_prover_prompt(goal_code, pkt, round_idx=1)
        for arm_name in EXAM_ARMS:
            self.assertNotIn(arm_name, p_empty)
            self.assertNotIn(arm_name, p_pkt)
        self.assertIn("finish", p_empty)
        self.assertNotIn("[RETRIEVED_PREMISES]", p_empty)
        self.assertIn("[RETRIEVED_PREMISES]", p_pkt)

        p_r2 = build_blind_prover_prompt(goal_code, pkt, round_idx=2, prior_error="type mismatch")
        self.assertIn("type mismatch", p_r2)

    def test_format_retrieval_packet_rejects_leaked_proof_key(self) -> None:
        with self.assertRaises(BlindingViolationError):
            format_retrieval_packet([{"name": "A", "proof_body": "by omega"}])

    def test_assert_zero_extra_tool_calls_positive_control(self) -> None:
        clean_transcript = [
            {"role": "assistant", "content": [{"type": "text", "text": "thinking"}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "finish"}}]},
            {"type": "tool_use", "name": "finish"},
            {"functionCall": {"name": "finish"}},
            "finish",
        ]
        res = assert_zero_extra_tool_calls(clean_transcript)
        self.assertTrue(res["ok"])
        self.assertEqual(res["observed_tools"], ["finish"])
        self.assertEqual(res["disallowed_tools"], [])

    def test_assert_zero_extra_tool_calls_rejects_any_non_finish_tool(self) -> None:
        for bad_transcript in (
            [{"tool_name": "read_file"}],
            [{"tool_calls": [{"function": {"name": "run_command"}}, {"function": {"name": "finish"}}]}],
            [{"content": [{"type": "tool_use", "name": "grep_search"}]}],
            [{"functionCall": {"name": "search_web"}}],
            ["bash", "finish"],
        ):
            with self.assertRaises(BlindingViolationError):
                assert_zero_extra_tool_calls(bad_transcript)

    def test_candidate_structure_accepts_finset_card_hash_s_and_pins_header(self) -> None:
        goal = TeachExamGoal(
            goal_id="finset_card_01",
            theorem_name="card_filter_le",
            statement_code="theorem card_filter_le (s : Finset Nat) : #(s.filter (· > 0)) ≤ #s",
            imports=("Mathlib.Data.Finset.Card",),
            tier="standard",
            stratum="mathlib",
        )
        candidate = (
            "import Mathlib.Data.Finset.Card\n\n"
            "theorem card_filter_le (s : Finset Nat) : #(s.filter (· > 0)) ≤ #s := by\n"
            "  have h1 : #(s.filter (· > 0)) ≤ #s := Finset.card_filter_le s (· > 0)\n"
            "  exact h1\n"
        )
        pre = check_teach_candidate_structure_and_pin(goal, candidate)
        self.assertTrue(pre["passed"], f"Expected #s Finset.card candidate to pass: {pre}")

        # Test TeachGoalLeanVerifier with mock runner (no local Lean invoked!)
        seen_cmds: list[list[str]] = []
        seen_envs: list[dict[str, str]] = []

        def fake_runner(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            seen_envs.append(dict(kwargs.get("env") or {}))
            out = "'card_filter_le' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        with tempfile.TemporaryDirectory(prefix="pp-r8-verif-") as td:
            verifier = TeachGoalLeanVerifier(
                physproof_env_dir=Path(td),
                lean_bin_override=Path("/usr/bin/true"),
                lean_path_override="/fake/olean/path",
                tmpdir=Path(td),
                subprocess_runner=fake_runner,
            )
            res = verifier.verify_candidate(goal, candidate)
            self.assertTrue(res["verified"], f"Expected verified=True, got {res}")
            self.assertEqual(res["axioms"], ["Classical.choice", "Quot.sound", "propext"])
            self.assertEqual(res["lean_num_threads"], DEFAULT_LEAN_NUM_THREADS)
            self.assertEqual(len(seen_cmds), 1)
            self.assertNotIn("build", seen_cmds[0])
            self.assertEqual(seen_envs[0]["LEAN_NUM_THREADS"], "6")
            self.assertEqual(seen_envs[0]["LEAN_PATH"], "/fake/olean/path")

    def test_candidate_structure_rejects_hash_cmds_axiom_sorry_and_header_tamper(self) -> None:
        goal = TeachExamGoal(
            goal_id="pin_01",
            theorem_name="demo_thm",
            statement_code="theorem demo_thm (n : Nat) : n + 0 = n",
            imports=("Mathlib.Data.Nat.Basic",),
            tier="standard",
        )
        bad_candidates = [
            # #eval smuggled in body
            "import Mathlib.Data.Nat.Basic\ntheorem demo_thm (n : Nat) : n + 0 = n := by\n  #eval 1 + 1\n  rfl\n",
            # #check smuggled in body
            "import Mathlib.Data.Nat.Basic\ntheorem demo_thm (n : Nat) : n + 0 = n := by\n  #check Nat\n  rfl\n",
            # axiom smuggled
            "import Mathlib.Data.Nat.Basic\ntheorem demo_thm (n : Nat) : n + 0 = n := by\n  axiom bad : False\n  exact bad.elim\n",
            # sorry smuggled
            "import Mathlib.Data.Nat.Basic\ntheorem demo_thm (n : Nat) : n + 0 = n := by\n  sorry\n",
            # Statement header tampered (weakened conclusion)
            "import Mathlib.Data.Nat.Basic\ntheorem demo_thm (n : Nat) : n = n := by\n  rfl\n",
            # Extra import smuggled
            "import Mathlib.Data.Nat.Basic\nimport Mathlib.Tactic\ntheorem demo_thm (n : Nat) : n + 0 = n := by\n  rfl\n",
        ]
        for cand in bad_candidates:
            pre = check_teach_candidate_structure_and_pin(goal, cand)
            self.assertFalse(pre["passed"], f"Expected prefilter rejection for:\n{cand}")

    def test_verifier_rejects_disallowed_axioms_and_spoofed_print_axioms(self) -> None:
        # Multiline parser positive + negative
        ok, axs, _ = parse_print_axioms_multiline_strict(
            "'PhysProof.f' depends on axioms: [propext,\n Quot.sound]", "PhysProof.f"
        )
        self.assertTrue(ok)
        self.assertEqual(axs, ["Quot.sound", "propext"])

        # Spoofed duplicate #print axioms lines -> rejected
        ok_dup, _, _ = parse_print_axioms_multiline_strict(
            "'PhysProof.f' does not depend on any axioms\n'PhysProof.f' depends on axioms: [sorryAx]\n",
            "PhysProof.f",
        )
        self.assertFalse(ok_dup)

        # Axiom tier enforcement
        ok_std, dis_std = verify_axiom_tier(["propext", "Classical.choice", "Quot.sound"], "standard")
        self.assertTrue(ok_std)
        self.assertEqual(dis_std, [])

        ok_sorry, dis_sorry = verify_axiom_tier(["propext", "sorryAx"], "standard")
        self.assertFalse(ok_sorry)
        self.assertEqual(dis_sorry, ["sorryAx"])

        ok_z0, dis_z0 = verify_axiom_tier(["propext"], "zero_axiom")
        self.assertFalse(ok_z0)
        self.assertEqual(dis_z0, ["propext"])

        # Verifier end-to-end rejection when Lean reports sorryAx
        goal = TeachExamGoal(
            goal_id="z0_01",
            theorem_name="pure_thm",
            statement_code="theorem pure_thm (n : Nat) : n = n",
            tier="zero_axiom",
        )
        cand = "theorem pure_thm (n : Nat) : n = n := by\n  rfl\n"

        def bad_ax_runner(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, stdout="'pure_thm' depends on axioms: [propext]\n", stderr=""
            )

        with tempfile.TemporaryDirectory(prefix="pp-r8-verif-bad-") as td:
            verifier = TeachGoalLeanVerifier(
                physproof_env_dir=Path(td),
                lean_bin_override=Path("/usr/bin/true"),
                lean_path_override="/fake/olean",
                tmpdir=Path(td),
                subprocess_runner=bad_ax_runner,
            )
            res = verifier.verify_candidate(goal, cand)
            self.assertFalse(res["verified"])
            self.assertEqual(res["gate_verdicts"]["axiom_tier_check"], "fail")


class TestT2FourArmEvaluation(unittest.TestCase):
    def _make_goals_meta(self, n_phys: int = 80, n_math: int = 40) -> list[dict[str, str]]:
        out = [{"goal_id": f"pp_{i:03d}", "stratum": "physproof"} for i in range(n_phys)]
        out.extend({"goal_id": f"ml_{i:03d}", "stratum": "mathlib"} for i in range(n_math))
        return out

    def _make_attempt(
        self,
        gid: str,
        arm: str,
        *,
        solved: bool,
        abstained: bool = False,
        infra_retries: int = 0,
        infra_failed: bool = False,
        prover_model: str = REQUIRED_PROVER_MODEL,
        transcript: list[object] | None = None,
    ) -> dict[str, object]:
        return {
            "goal_id": gid,
            "arm": arm,
            "solved": solved,
            "abstained": abstained,
            "infra_retries": infra_retries,
            "infra_failed": infra_failed,
            "prover_model": prover_model,
            "transcript": [{"tool_name": "finish"}] if transcript is None else transcript,
            "prompt_tokens": 1200 if not abstained and arm != "no_search" else 700,
            "completion_tokens": 300,
            "rounds_used": 0 if infra_failed else 1,
        }

    def test_evaluate_t2_positive_yes_verdict_and_strata_reporting(self) -> None:
        goals = self._make_goals_meta(80, 40)
        attempts: list[dict[str, object]] = []
        for idx, g in enumerate(goals):
            gid = g["goal_id"]
            is_pp = g["stratum"] == "physproof"
            # On physproof: neural_gated solves 60/80, all 3 controls solve 40/80 (20-0 wins -> p < 1e-5)
            # On mathlib: neural_gated solves 25/40 (abstained on 20), controls solve 24/40 (+1 net >= 0)
            if is_pp:
                p_idx = idx
                ctrl_ok = p_idx < 40
                neural_ok = p_idx < 60
                abst = False
            else:
                m_idx = idx - 80
                ctrl_ok = m_idx < 24
                neural_ok = m_idx < 25
                abst = m_idx >= 20
            attempts.append(self._make_attempt(gid, "no_search", solved=ctrl_ok))
            attempts.append(self._make_attempt(gid, "two_step_ungated", solved=ctrl_ok))
            attempts.append(self._make_attempt(gid, "two_step_gated", solved=ctrl_ok, abstained=abst))
            attempts.append(self._make_attempt(gid, "neural_gated", solved=neural_ok, abstained=abst))

        report = evaluate_t2_four_arm_results(attempts, goals)
        self.assertEqual(report["verdict"], "YES")
        self.assertTrue(report["meets_t2_gate"])
        self.assertEqual(report["n_goals"], 120)
        self.assertEqual(report["strata_counts"], {"physproof": 80, "mathlib": 40})
        self.assertAlmostEqual(report["arm_summaries"]["neural_gated"]["strata"]["physproof"]["solve_rate"], 0.75)
        self.assertAlmostEqual(report["arm_summaries"]["neural_gated"]["strata"]["mathlib"]["solve_rate"], 0.625)
        self.assertAlmostEqual(report["abstention_rates"]["neural_gated"], 20.0 / 120.0, places=6)
        self.assertFalse(report["infra_sensitivity_flips_pass"])

    def test_evaluate_t2_verdict_classifications_beats_old_not_no_search_and_abstention_only_and_no(self) -> None:
        goals = self._make_goals_meta(20, 10)

        # Case 1: BEATS_OLD_SEARCH_NOT_NO_SEARCH (beats two_step_*, ties no_search)
        att1: list[dict[str, object]] = []
        for idx, g in enumerate(goals):
            gid = g["goal_id"]
            att1.append(self._make_attempt(gid, "no_search", solved=(idx < 20)))
            att1.append(self._make_attempt(gid, "two_step_ungated", solved=(idx < 8)))
            att1.append(self._make_attempt(gid, "two_step_gated", solved=(idx < 10)))
            att1.append(self._make_attempt(gid, "neural_gated", solved=(idx < 20)))
        r1 = evaluate_t2_four_arm_results(att1, goals)
        self.assertEqual(r1["verdict"], "BEATS_OLD_SEARCH_NOT_NO_SEARCH")
        self.assertFalse(r1["meets_t2_gate"])

        # Case 2: ABSTENTION_GATE_ONLY_GAIN (beats no_search & two_step_ungated, ties two_step_gated)
        att2: list[dict[str, object]] = []
        for idx, g in enumerate(goals):
            gid = g["goal_id"]
            att2.append(self._make_attempt(gid, "no_search", solved=(idx < 8)))
            att2.append(self._make_attempt(gid, "two_step_ungated", solved=(idx < 8)))
            att2.append(self._make_attempt(gid, "two_step_gated", solved=(idx < 20)))
            att2.append(self._make_attempt(gid, "neural_gated", solved=(idx < 20)))
        r2 = evaluate_t2_four_arm_results(att2, goals)
        self.assertEqual(r2["verdict"], "ABSTENTION_GATE_ONLY_GAIN")
        self.assertFalse(r2["meets_t2_gate"])

        # Case 3: NO (stratum regression on mathlib blocks YES even with huge physproof win)
        att3: list[dict[str, object]] = []
        for idx, g in enumerate(goals):
            gid = g["goal_id"]
            if g["stratum"] == "physproof":
                ctrl_ok = idx < 5
                neural_ok = idx < 20
            else:
                # Mathlib regression: ctrl solves 8/10, neural solves 5/10 (-3 net)
                m_i = idx - 20
                ctrl_ok = m_i < 8
                neural_ok = m_i < 5
            for arm in ("no_search", "two_step_ungated", "two_step_gated"):
                att3.append(self._make_attempt(gid, arm, solved=ctrl_ok))
            att3.append(self._make_attempt(gid, "neural_gated", solved=neural_ok))
        r3 = evaluate_t2_four_arm_results(att3, goals)
        self.assertEqual(r3["verdict"], "NO")
        self.assertFalse(r3["meets_t2_gate"])

    def test_evaluate_t2_rejects_blinding_violation_banned_model_and_excess_infra_retries(self) -> None:
        goals = self._make_goals_meta(2, 1)

        def _base_attempts() -> list[dict[str, object]]:
            rows: list[dict[str, object]] = []
            for g in goals:
                for arm in EXAM_ARMS:
                    rows.append(self._make_attempt(g["goal_id"], arm, solved=True))
            return rows

        # Extra tool call -> BlindingViolationError
        bad_tool = _base_attempts()
        bad_tool[0]["transcript"] = [{"tool_name": "read_file"}, {"tool_name": "finish"}]
        with self.assertRaises(BlindingViolationError):
            evaluate_t2_four_arm_results(bad_tool, goals)

        # Banned model -> ModelPolicyViolationError
        bad_model = _base_attempts()
        bad_model[0]["prover_model"] = "Gemini Carbon (High)"
        with self.assertRaises(ModelPolicyViolationError):
            evaluate_t2_four_arm_results(bad_model, goals)

        # Excess infra retries (> 2) -> TeachExamError
        bad_retry = _base_attempts()
        bad_retry[0]["infra_retries"] = MAX_INFRA_RETRIES + 1
        with self.assertRaises(TeachExamError):
            evaluate_t2_four_arm_results(bad_retry, goals)

    def test_evaluate_t2_worst_case_sensitivity_blocks_infra_manufactured_pass(self) -> None:
        goals = self._make_goals_meta(16, 4)
        attempts: list[dict[str, object]] = []
        for idx, g in enumerate(goals):
            gid = g["goal_id"]
            if g["stratum"] == "physproof":
                # neural solves 14/16, controls solve 6/16; BUT 6 of the control misses were
                # unresolved infra failures! Primary = 8-0 (p=0.0078 -> YES), Worst-case = 2-0 (p=0.5 -> NO)!
                neural_ok = idx < 14
                ctrl_ok = idx < 6
                ctrl_infra_fail = 6 <= idx < 12
            else:
                neural_ok = True
                ctrl_ok = True
                ctrl_infra_fail = False
            for arm in ("no_search", "two_step_ungated", "two_step_gated"):
                attempts.append(
                    self._make_attempt(gid, arm, solved=ctrl_ok, infra_failed=ctrl_infra_fail)
                )
            attempts.append(self._make_attempt(gid, "neural_gated", solved=neural_ok))

        report = evaluate_t2_four_arm_results(attempts, goals)
        self.assertEqual(report["primary_verdict"], "YES")
        self.assertEqual(report["worst_case_verdict"], "NO")
        self.assertTrue(report["infra_sensitivity_flips_pass"])
        self.assertEqual(report["verdict"], "NO")
        self.assertFalse(report["meets_t2_gate"])


class TestGenerationSplitsAndT3Evaluator(unittest.TestCase):
    def _make_records(self, prefix: str, count: int, *, mod_prefix: str, kind: str = "theorem") -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for i in range(count):
            name = f"{mod_prefix}.M{i}.{prefix}_{i}"
            rows.append(
                {
                    "name": name,
                    "module": f"{mod_prefix}.M{i}",
                    "kind": kind,
                    "statement": f"theorem {prefix}_{i} : True",
                    "used_theorems": ["Nat.add_comm"],
                    "type_graph": _make_expr_graph(f"{prefix}_Const_{i}"),
                }
            )
        return rows

    def test_build_matched_generation_splits_positive_control_g2_and_g3(self) -> None:
        base_train = self._make_records("base", 20, mod_prefix="PhysProof.Base")
        new_thms = self._make_records("new_thm", 55, mod_prefix="PhysProof.Area5")
        new_haves = self._make_records("new_have", 18, mod_prefix="PhysProof.Area5", kind="have")
        res_thms = self._make_records("res_thm", 120, mod_prefix="Mathlib.Reservoir")
        res_haves = self._make_records("res_have", 40, mod_prefix="Mathlib.Reservoir", kind="have")
        t3_manifest = {
            "goal_names": ["PhysProof.T3Eval.locked_goal"],
            "modules": ["PhysProof.T3Eval"],
            "donating_lanes": ["T3-LOCKED"],
            "type_graph_hashes": [_fake_sha("t3_eval_graph")],
        }
        res_g2 = build_matched_generation_splits(
            base_train,
            new_thms,
            new_haves,
            res_thms,
            res_haves,
            t3_manifest,
            exam_goal_names=["PhysProof.Exam.sealed_01"],
            exam_modules=["PhysProof.Exam"],
            exam_type_graph_hashes=[_fake_sha("exam_graph")],
            generation="G2",
            seed=20270101,
        )
        self.assertEqual(res_g2["status"], "ready")
        self.assertFalse(res_g2["skip_gpu_training"])
        self.assertTrue(res_g2["parity_verified"])
        self.assertEqual(len(res_g2["treatment_extra_theorems"]), 55)
        self.assertEqual(len(res_g2["control_extra_theorems"]), 55)
        self.assertEqual(len(res_g2["treatment_extra_haves"]), 18)
        self.assertEqual(len(res_g2["control_extra_haves"]), 18)

        # G3 with >= 100 cumulative
        new_thms_g3 = self._make_records("new_g3", 105, mod_prefix="PhysProof.Order5")
        res_g3 = build_matched_generation_splits(
            base_train,
            new_thms_g3,
            new_haves,
            res_thms,
            res_haves,
            t3_manifest,
            generation="G3",
            cumulative_added_theorems=105,
        )
        self.assertEqual(res_g3["status"], "ready")
        self.assertEqual(res_g3["ctrl_generation"], "G3_ctrl")
        self.assertEqual(len(res_g3["control_extra_theorems"]), 105)

    def test_build_matched_generation_splits_below_floor_returns_not_tested(self) -> None:
        base_train = self._make_records("base", 10, mod_prefix="PhysProof.Base")
        few_thms = self._make_records("new_thm", 30, mod_prefix="PhysProof.Area5")
        res_thms = self._make_records("res_thm", 60, mod_prefix="Mathlib.Reservoir")
        t3_manifest = {"goal_names": [], "modules": [], "donating_lanes": [], "type_graph_hashes": []}

        skip_g2 = build_matched_generation_splits(
            base_train, few_thms, [], res_thms, [], t3_manifest, generation="G2"
        )
        self.assertEqual(skip_g2["status"], "not_tested_insufficient_new_theorems")
        self.assertTrue(skip_g2["skip_gpu_training"])

        skip_g3 = build_matched_generation_splits(
            base_train,
            self._make_records("new_g3", 80, mod_prefix="PhysProof.Area6"),
            [],
            self._make_records("res_g3", 100, mod_prefix="Mathlib.Reservoir"),
            [],
            t3_manifest,
            generation="G3",
            cumulative_added_theorems=80,
        )
        self.assertEqual(skip_g3["status"], "not_tested_insufficient_new_theorems")
        self.assertTrue(skip_g3["skip_gpu_training"])

    def test_build_matched_generation_splits_rejects_t3_eval_and_exam_contamination_and_small_reservoir(self) -> None:
        base_train = self._make_records("base", 5, mod_prefix="PhysProof.Base")
        new_thms = self._make_records("new_thm", 50, mod_prefix="PhysProof.Area5")
        res_thms = self._make_records("res_thm", 60, mod_prefix="Mathlib.Reservoir")
        t3_manifest = {
            "goal_names": [new_thms[0]["name"]],
            "modules": [],
            "donating_lanes": [],
            "type_graph_hashes": [],
        }
        with self.assertRaises(T3ContaminationError):
            build_matched_generation_splits(base_train, new_thms, [], res_thms, [], t3_manifest, generation="G2")

        clean_t3 = {"goal_names": [], "modules": [], "donating_lanes": [], "type_graph_hashes": []}
        # Exam goal name overlap -> GenerationSplitError
        with self.assertRaises(GenerationSplitError):
            build_matched_generation_splits(
                base_train,
                new_thms,
                [],
                res_thms,
                [],
                clean_t3,
                exam_goal_names=[str(new_thms[3]["name"])],
                generation="G2",
            )

        # Exam type_graph hash overlap -> GenerationSplitError
        leaked_hash = compute_normalized_type_graph_hash(new_thms[2]["type_graph"])  # type: ignore[arg-type]
        with self.assertRaises(GenerationSplitError):
            build_matched_generation_splits(
                base_train,
                new_thms,
                [],
                res_thms,
                [],
                clean_t3,
                exam_type_graph_hashes=[leaked_hash],
                generation="G2",
            )

        # Undersized Mathlib reservoir -> GenerationSplitError
        with self.assertRaises(GenerationSplitError):
            build_matched_generation_splits(
                base_train, new_thms, [], res_thms[:10], [], clean_t3, generation="G2"
            )

        # sorryAx contaminated new theorem -> SorryAxLeakageError
        sorry_thms = [dict(new_thms[0], used_theorems=["sorryAx"])] + new_thms[1:]
        with self.assertRaises(SorryAxLeakageError):
            build_matched_generation_splits(
                base_train, sorry_thms, [], res_thms, [], clean_t3, generation="G2"
            )

    def test_evaluate_t3_generations_positive_control_and_below_floor(self) -> None:
        idx_sha = _fake_sha("frozen_pre_g1_candidate_index")
        gids = [f"t3_goal_{i:03d}" for i in range(40)]
        g1 = [0.40 + 0.01 * (i % 5) for i in range(40)]
        g3_ctrl = [0.43 + 0.01 * (i % 5) for i in range(40)]
        g3 = [0.55 + 0.01 * (i % 5) for i in range(40)]

        res_yes = evaluate_t3_generations(
            g1,
            g3,
            g3_ctrl,
            g2_added_theorems=55,
            g3_cumulative_added_theorems=110,
            t3_eval_goal_ids=gids,
            frozen_candidate_index_sha256=idx_sha,
            g3_candidate_index_sha256=idx_sha,
            n_boot=2000,
        )
        self.assertEqual(res_yes["verdict"], "YES")
        self.assertTrue(res_yes["meets_t3_gate"])
        self.assertTrue(res_yes["candidate_index_frozen_verified"])

        # Below added-theorem floor -> fail-closed not_tested_insufficient_new_theorems
        res_floor = evaluate_t3_generations(
            g1,
            g3,
            g3_ctrl,
            g2_added_theorems=40,
            g3_cumulative_added_theorems=90,
            t3_eval_goal_ids=gids,
            frozen_candidate_index_sha256=idx_sha,
            g3_candidate_index_sha256=idx_sha,
            n_boot=500,
        )
        self.assertEqual(res_floor["verdict"], "not_tested_insufficient_new_theorems")
        self.assertFalse(res_floor["meets_t3_gate"])

        # G3 fails to beat G3_ctrl -> NO
        res_no = evaluate_t3_generations(
            g1,
            g3,
            g3,  # ctrl ties G3
            g2_added_theorems=55,
            g3_cumulative_added_theorems=110,
            t3_eval_goal_ids=gids,
            frozen_candidate_index_sha256=idx_sha,
            g3_candidate_index_sha256=idx_sha,
            n_boot=500,
        )
        self.assertEqual(res_no["verdict"], "NO")
        self.assertFalse(res_no["meets_t3_gate"])

    def test_evaluate_t3_generations_rejects_candidate_index_sha256_mismatch(self) -> None:
        gids = ["g1", "g2", "g3"]
        with self.assertRaises(CandidateIndexMismatchError):
            evaluate_t3_generations(
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
                [0.45, 0.55, 0.65],
                g2_added_theorems=55,
                g3_cumulative_added_theorems=110,
                t3_eval_goal_ids=gids,
                frozen_candidate_index_sha256=_fake_sha("frozen_pre_g1"),
                g3_candidate_index_sha256=_fake_sha("drifted_post_g3"),
                n_boot=200,
            )


class TestCliEndToEndAndBareStdlib(unittest.TestCase):
    def test_bare_stdlib_works_with_torch_simulated_none(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            cfg = AbstentionGateConfig(finder_name="two_step_gated", min_top1_score=0.2, min_top1_top2_margin=0.05)
            self.assertTrue(assert_low_dof_abstention_gate(cfg)["ok"])
            self.assertTrue(assert_strict_neon_xhigh(REQUIRED_PROVER_MODEL)["family"] == "neon")
            self.assertEqual(KERNEL_AUTHORITY, 0)
            self.assertEqual(EPISTEMIC_LABEL, "computed_not_proved")
            self.assertIs(AUTONOMOUS_RSI_DEFAULT_ENABLED, False)

    def test_cli_all_six_subcommands_end_to_end(self) -> None:
        corpus, practice = _make_synthetic_corpus_and_practice()
        with tempfile.TemporaryDirectory(prefix="pp-r8-exam-cli-") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in corpus) + "\n", encoding="utf-8"
            )
            (data_dir / "defs.jsonl").write_text("", encoding="utf-8")
            uf_spec = compute_ubiquitous_filter(corpus)
            save_ubiquitous_filter(uf_spec, data_dir / "ubiquitous_filter.json")
            prac_path = root / "practice.jsonl"
            prac_path.write_text(
                "\n".join(json.dumps(r) for r in practice) + "\n", encoding="utf-8"
            )

            # 1. calibrate-gate (for two_step_search, plus a second json for neural_gated)
            ts_gate_json = root / "two_step_gate.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = exam_cli_main(
                    [
                        "calibrate-gate",
                        "--finder",
                        "two_step_search",
                        "--data-dir",
                        str(data_dir),
                        "--practice-jsonl",
                        str(prac_path),
                        "--out-json",
                        str(ts_gate_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(ts_gate_json.is_file())

            neural_gate_json = root / "neural_gate.json"
            neural_gate_json.write_text(
                json.dumps(
                    AbstentionGateConfig(
                        finder_name="neural_gated", min_top1_score=0.5, min_top1_top2_margin=0.05
                    ).to_dict()
                ),
                encoding="utf-8",
            )

            # 2. freeze-manifest + 3. verify-freeze
            ckpt_p = root / "ckpt.bin"
            ckpt_p.write_bytes(b"ckpt")
            vocab_p = root / "vocab.json"
            vocab_p.write_text('{"token_to_id":{"<PAD>":0}}', encoding="utf-8")
            ubiq_p = data_dir / "ubiquitous_filter.json"
            tm_p = root / "tm.json"
            tm_p.write_text('{"tactic_meta_constants":[]}', encoding="utf-8")
            exam_p = root / "exam_dummy.jsonl"
            exam_p.write_text('{"goal_id":"e1"}\n', encoding="utf-8")
            manifest_p = root / "freeze_manifest.json"

            with contextlib.redirect_stdout(io.StringIO()):
                rc = exam_cli_main(
                    [
                        "freeze-manifest",
                        "--primary-model-arch",
                        "gnn",
                        "--primary-seed-or-ensemble",
                        "20270101",
                        "--primary-checkpoint-path",
                        str(ckpt_p),
                        "--neural-abstention-json",
                        str(neural_gate_json),
                        "--two-step-abstention-json",
                        str(ts_gate_json),
                        "--vocab-path",
                        str(vocab_p),
                        "--ubiquitous-filter-path",
                        str(ubiq_p),
                        "--tactic-meta-constants-path",
                        str(tm_p),
                        "--practice-40-goals-path",
                        str(prac_path),
                        "--sealed-exam-120-goals-path",
                        str(exam_p),
                        "--locked-file",
                        "primary_checkpoint=ckpt.bin",
                        "--out-json",
                        str(manifest_p),
                    ]
                )
            self.assertEqual(rc, 0)

            with contextlib.redirect_stdout(io.StringIO()):
                rc = exam_cli_main(
                    [
                        "verify-freeze",
                        "--manifest-json",
                        str(manifest_p),
                        "--base-dir",
                        str(root),
                        "--file-lock",
                        f"vocab={vocab_p}",
                    ]
                )
            self.assertEqual(rc, 0)

            # 4. eval-t2
            goals_meta = [{"goal_id": f"g{i}", "stratum": "physproof" if i < 12 else "mathlib"} for i in range(16)]
            attempts = []
            for i, gm in enumerate(goals_meta):
                for arm in EXAM_ARMS:
                    solved = True if arm == "neural_gated" else (i >= 12)
                    attempts.append(
                        {
                            "goal_id": gm["goal_id"],
                            "arm": arm,
                            "solved": solved,
                            "prover_model": REQUIRED_PROVER_MODEL,
                            "transcript": [{"tool_name": "finish"}],
                            "infra_retries": 0,
                            "infra_failed": False,
                        }
                    )
            gm_p = root / "goals_meta.jsonl"
            gm_p.write_text("\n".join(json.dumps(x) for x in goals_meta) + "\n", encoding="utf-8")
            att_p = root / "attempts.jsonl"
            att_p.write_text("\n".join(json.dumps(x) for x in attempts) + "\n", encoding="utf-8")
            t2_out = root / "t2_report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = exam_cli_main(
                    [
                        "eval-t2",
                        "--attempts-jsonl",
                        str(att_p),
                        "--goals-meta-jsonl",
                        str(gm_p),
                        "--out-json",
                        str(t2_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(t2_out.read_text(encoding="utf-8"))["verdict"], "YES")

            # 5. build-gen-splits
            base_p = root / "base.jsonl"
            new_p = root / "new_thms.jsonl"
            res_p = root / "res_thms.jsonl"
            t3_m_p = root / "t3_manifest.json"
            base_p.write_text(
                "\n".join(json.dumps({"name": f"B.{i}", "module": f"PhysProof.B{i}", "used_theorems": ["Nat.add_comm"]}) for i in range(5)) + "\n",
                encoding="utf-8",
            )
            new_p.write_text(
                "\n".join(json.dumps({"name": f"N.{i}", "module": f"PhysProof.N{i}", "used_theorems": ["Nat.add_comm"]}) for i in range(52)) + "\n",
                encoding="utf-8",
            )
            res_p.write_text(
                "\n".join(json.dumps({"name": f"R.{i}", "module": f"Mathlib.R{i}", "used_theorems": ["Nat.add_comm"]}) for i in range(60)) + "\n",
                encoding="utf-8",
            )
            t3_m_p.write_text(json.dumps({"goal_names": [], "modules": [], "donating_lanes": [], "type_graph_hashes": []}), encoding="utf-8")
            gs_out_dir = root / "gen_splits"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = exam_cli_main(
                    [
                        "build-gen-splits",
                        "--base-train-jsonl",
                        str(base_p),
                        "--new-proved-theorems-jsonl",
                        str(new_p),
                        "--mathlib-reservoir-theorems-jsonl",
                        str(res_p),
                        "--t3-eval-manifest-json",
                        str(t3_m_p),
                        "--generation",
                        "G2",
                        "--out-dir",
                        str(gs_out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                json.loads((gs_out_dir / "gen_splits_manifest.json").read_text(encoding="utf-8"))["status"],
                "ready",
            )

            # 6. eval-t3
            idx_sha = _fake_sha("frozen_idx_cli")
            t3_scores_p = root / "t3_scores.json"
            t3_scores_p.write_text(
                json.dumps(
                    {
                        "g1_scores": [0.40] * 30,
                        "g3_ctrl_scores": [0.43] * 30,
                        "g3_scores": [0.58] * 30,
                        "g2_added_theorems": 52,
                        "g3_cumulative_added_theorems": 108,
                        "t3_eval_goal_ids": [f"t3_{i}" for i in range(30)],
                        "frozen_candidate_index_sha256": idx_sha,
                        "g3_candidate_index_sha256": idx_sha,
                    }
                ),
                encoding="utf-8",
            )
            t3_out = root / "t3_report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = exam_cli_main(
                    [
                        "eval-t3",
                        "--scores-json",
                        str(t3_scores_p),
                        "--n-boot",
                        "500",
                        "--out-json",
                        str(t3_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(t3_out.read_text(encoding="utf-8"))["verdict"], "YES")


if __name__ == "__main__":
    unittest.main()
