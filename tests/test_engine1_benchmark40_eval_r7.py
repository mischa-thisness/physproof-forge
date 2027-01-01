#!/usr/bin/env python3
"""Pure-stdlib unit tests for ENGINE-1 Round 7 40-goal benchmark harness & Stage-B receipt."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from campaigns.engine1_benchmark40_eval_r7 import (
    FROZEN_STAGE_B_ARM,
    FROZEN_STAGE_B_ARM_ID,
    FROZEN_STAGE_B_CONFIG_SHA256,
    REQUIRED_MODEL_ID,
    STAGE_B_MAX_ROUNDS,
    STANDARD_ARMS,
    ArmConfig,
    Engine1EvalError,
    assert_strict_neon_xhigh,
    build_engine1_attempt_record,
    build_round1_prompt,
    build_shared_task_prompt,
    check_candidate_structure_and_pin,
    classify_stage_b_outcome,
    compare_arm_against_baseline,
    parse_print_axioms_multiline_strict,
    resolve_arm_config,
    search_imported_declarations,
    summarize_arm_attempts,
    validate_engine1_receipt,
    wilcoxon_signed_rank_summary,
)
from forge.benchmark40 import Benchmark40Goal, load_benchmark40_manifest
from forge.engine_loop import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    SUB_NEON_OPEN_WEIGHTS_DISABLED,
)
from forge.engine_runner import (
    build_expected_compiler_only_repair_prompt,
    exact_mcnemar_two_sided,
)
from forge.prover_swarm import normalize_statement_header
from guards.benchmark40_guard import HeldOutSplitLeakageError
from guards.model_policy import ModelPolicyViolationError
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths


def _make_goal(
    *,
    goal_id: str = "f3_t01_demo",
    split: str = "practice",
    difficulty: str = "easy",
    tier: str = "standard",
    area: str = "DemoArea",
    source_file: str = "PhysProof/Demo/Target.lean",
    source_module: str = "PhysProof.Demo.Target",
    theorem_name: str = "demo_target",
    imports: tuple[str, ...] = ("PhysProof.Demo.Helper",),
    context_lines: tuple[str, ...] = ("namespace DemoNs",),
    close_namespaces: tuple[str, ...] = ("DemoNs",),
    statement_code: str = "theorem demo_target (n : Nat) : helperWrap n = helperWrap n := by\n  sorry",
) -> Benchmark40Goal:
    decl_name, norm_hdr = normalize_statement_header(statement_code)
    assert decl_name == theorem_name
    hdr_sha = hashlib.sha256(norm_hdr.encode("utf-8")).hexdigest()
    return Benchmark40Goal(
        goal_id=goal_id,
        split=split,
        split_hash="0" * 64,
        difficulty=difficulty,
        difficulty_rationale="synthetic unit test fixture",
        area=area,
        tier=tier,
        source_commit_sha="0" * 40,
        source_commit_date="2026-12-31",
        first_proved_commit_sha="0" * 40,
        first_proved_date="2026-12-31",
        source_file=source_file,
        source_module=source_module,
        theorem_name=theorem_name,
        original_proof_lines=1,
        imports=imports,
        context_lines=context_lines,
        close_namespaces=close_namespaces,
        statement_code=statement_code,
        statement_header_sha256=hdr_sha,
        proof_stripped=True,
    )


def _valid_candidate(goal: Benchmark40Goal, tactic: str = "rfl") -> str:
    lines: list[str] = [f"import {m}" for m in goal.imports]
    lines.append("")
    lines.extend(goal.context_lines)
    lines.append("")
    body = goal.statement_code.replace("sorry", tactic)
    lines.append(body)
    lines.append("")
    for ns in goal.close_namespaces:
        lines.append(f"end {ns}")
    return "\n".join(lines) + "\n"


def _make_verify_result(*, verified: bool, decl: str = "DemoNs.demo_target") -> dict:
    return {
        "verified": verified,
        "rc": 0 if verified else 1,
        "elapsed_ms": 120.5,
        "full_decl_name": decl,
        "axioms": [] if verified else [],
        "gate_verdicts": {
            "prefilter_forbidden_tokens": "pass",
            "prefilter_imports_and_context": "pass",
            "prefilter_statement_pin": "pass",
            "stock_lean_v4_37": "pass" if verified else "fail",
            "axiom_tier_check": "pass" if verified else "fail",
        },
        "errors": [] if verified else ["lean_rc_1"],
        "failure_reason": "" if verified else "lean_rc_1",
        "raw_compiler_diagnostics": "" if verified else "STOCK_LEAN_TAIL:\ntype mismatch\n",
    }


def _make_synthetic_receipt(
    *,
    split: str,
    engine_arm_id: str,
    engine_arm_config: dict,
    max_rounds: int,
    final_b: int,
    final_c: int,
    r1_b: int = 0,
    r1_c: int = 0,
    goal_prefix: str = "syn_g",
) -> dict:
    outcome = classify_stage_b_outcome(
        final_b_engine_only=final_b,
        final_c_baseline_only=final_c,
        r1_b_engine_only=r1_b,
        r1_c_baseline_only=r1_c,
        alpha=0.05,
    )
    return {
        "schema": "physproof-engine1-benchmark40-comparison/v1",
        "split": split,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "model_canonical_id": REQUIRED_MODEL_ID,
        "engine_arm_id": engine_arm_id,
        "engine_arm_config": dict(engine_arm_config),
        "frozen_stage_b_arm_id": FROZEN_STAGE_B_ARM_ID,
        "frozen_stage_b_config_sha256": FROZEN_STAGE_B_CONFIG_SHA256,
        "max_rounds": max_rounds,
        "final_contingency": {
            "both_solved": [f"{goal_prefix}_both_1"],
            "engine_only": [f"{goal_prefix}_eng_{i}" for i in range(final_b)],
            "baseline_only": [f"{goal_prefix}_base_{i}" for i in range(final_c)],
            "neither_solved": [],
            "delta": final_b - final_c,
        },
        "cold_r1_contingency": {
            "both_solved": [f"{goal_prefix}_both_1"],
            "engine_only": [f"{goal_prefix}_r1_eng_{i}" for i in range(r1_b)],
            "baseline_only": [f"{goal_prefix}_r1_base_{i}" for i in range(r1_c)],
            "neither_solved": [],
            "delta": r1_b - r1_c,
        },
        "outcome": outcome,
    }


class TestEngine1Benchmark40EvalR7(unittest.TestCase):
    """Positive & fail-closed negative tests for ENGINE-1 Round 7 guards and statistics."""

    def setUp(self) -> None:
        self._td = Path(tempfile.mkdtemp(prefix="pp-eng1-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self._td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Model Policy & Frozen Stage-B Config Pin
    # ------------------------------------------------------------------
    def test_positive_strict_neon_xhigh_and_frozen_config(self) -> None:
        spec = assert_strict_neon_xhigh("Gemini Neon (XHigh)")
        self.assertEqual(spec["canonical_id"], REQUIRED_MODEL_ID)
        self.assertEqual(FROZEN_STAGE_B_ARM_ID, "compiled_search_2hop_z0lessons")
        self.assertEqual(
            FROZEN_STAGE_B_CONFIG_SHA256,
            "dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c",
        )
        self.assertEqual(resolve_arm_config("frozen"), FROZEN_STAGE_B_ARM)
        self.assertEqual(
            resolve_arm_config("baseline").config_sha256,
            "4b0c0bf0013acb55259fb5e45e32239c6e02954e0220e4b8d5c73581a9aa0088",
        )
        self.assertTrue(FROZEN_STAGE_B_ARM.compiled_search)
        self.assertTrue(FROZEN_STAGE_B_ARM.search_expand_defs)
        self.assertTrue(FROZEN_STAGE_B_ARM.lessons_zero_axiom_only)
        self.assertFalse(FROZEN_STAGE_B_ARM.lessons)
        self.assertFalse(FROZEN_STAGE_B_ARM.counterexample_first)

    def test_negative_non_xhigh_model_rejected(self) -> None:
        with self.assertRaises(ModelPolicyViolationError):
            assert_strict_neon_xhigh("Gemini Neon (High)")
        with self.assertRaises(ModelPolicyViolationError):
            assert_strict_neon_xhigh("Gemini Carbon (High)")
        with self.assertRaises(ModelPolicyViolationError):
            assert_strict_neon_xhigh("Gemini Flash")

    # ------------------------------------------------------------------
    # 2. Multiline Strict `#print axioms` Parser
    # ------------------------------------------------------------------
    def test_positive_print_axioms_multiline_parser(self) -> None:
        ok0, ax0, err0 = parse_print_axioms_multiline_strict(
            "'DemoNs.demo_target' does not depend on any axioms\n",
            "DemoNs.demo_target",
        )
        self.assertTrue(ok0)
        self.assertEqual(ax0, [])
        self.assertEqual(err0, "ok")

        wrapped = (
            "'DemoNs.demo_target' depends on axioms: [propext,\n"
            " Classical.choice,\n"
            " Quot.sound]\n"
        )
        ok1, ax1, err1 = parse_print_axioms_multiline_strict(wrapped, "DemoNs.demo_target")
        self.assertTrue(ok1)
        self.assertEqual(ax1, ["Classical.choice", "Quot.sound", "propext"])
        self.assertEqual(err1, "ok")

    def test_negative_print_axioms_spoofed_duplicate_rejected(self) -> None:
        spoofed = (
            "'DemoNs.demo_target' does not depend on any axioms\n"
            "'DemoNs.demo_target' depends on axioms: [sorryAx]\n"
        )
        ok, _ax, err = parse_print_axioms_multiline_strict(spoofed, "DemoNs.demo_target")
        self.assertFalse(ok)
        self.assertIn("print_axioms_strict_mismatch", err)

    # ------------------------------------------------------------------
    # 3. Static Candidate Structure, Forbidden Tokens & Statement Pin
    # ------------------------------------------------------------------
    def test_positive_candidate_structure_and_pin(self) -> None:
        g = _make_goal()
        cand = _valid_candidate(g, tactic="rfl")
        res = check_candidate_structure_and_pin(g, cand)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["forbidden_hits"], [])
        self.assertEqual(res["gate_verdicts"]["prefilter_forbidden_tokens"], "pass")
        self.assertEqual(res["gate_verdicts"]["prefilter_imports_and_context"], "pass")
        self.assertEqual(res["gate_verdicts"]["prefilter_statement_pin"], "pass")

    def test_negative_candidate_forbidden_tokens_rejected(self) -> None:
        g = _make_goal()
        for bad_tactic in ("native_decide", "sorry", "admit"):
            res = check_candidate_structure_and_pin(g, _valid_candidate(g, tactic=bad_tactic))
            self.assertFalse(res["passed"])
            self.assertEqual(res["gate_verdicts"]["prefilter_forbidden_tokens"], "fail")
            self.assertIn(bad_tactic, res["forbidden_hits"])

    def test_negative_candidate_imports_mismatch_rejected(self) -> None:
        g = _make_goal()
        cand = "import Mathlib.Data.Nat.Basic\n" + _valid_candidate(g, tactic="rfl")
        res = check_candidate_structure_and_pin(g, cand)
        self.assertFalse(res["passed"])
        self.assertEqual(res["gate_verdicts"]["prefilter_imports_and_context"], "fail")
        self.assertTrue(any(e.startswith("imports_mismatch:") for e in res["errors"]))

    def test_negative_candidate_self_import_rejected(self) -> None:
        g = _make_goal()
        cand = _valid_candidate(g, tactic="rfl").replace(
            "import PhysProof.Demo.Helper",
            "import PhysProof.Demo.Helper\nimport PhysProof.Demo.Target",
        )
        res = check_candidate_structure_and_pin(g, cand)
        self.assertFalse(res["passed"])
        self.assertTrue(
            any(e.startswith("forbidden_self_import:") for e in res["errors"]),
            res["errors"],
        )

    def test_negative_candidate_statement_pin_mismatch_rejected(self) -> None:
        g = _make_goal()
        weakened = _valid_candidate(g, tactic="trivial").replace(
            "theorem demo_target (n : Nat) : helperWrap n = helperWrap n := by",
            "theorem demo_target (n : Nat) : True := by",
        )
        res = check_candidate_structure_and_pin(g, weakened)
        self.assertFalse(res["passed"])
        self.assertEqual(res["gate_verdicts"]["prefilter_statement_pin"], "fail")
        self.assertTrue(any("statement_header_sha256_mismatch" in e for e in res["errors"]))

    # ------------------------------------------------------------------
    # 4. Anti-Leakage Compiled Search & Prompt Builder
    # ------------------------------------------------------------------
    def _build_temp_physproof_src(self) -> Path:
        root = self._td / "src_tree"
        (root / "PhysProof" / "Demo").mkdir(parents=True, exist_ok=True)
        (root / "PhysProof" / "Validation").mkdir(parents=True, exist_ok=True)
        (root / "PhysProof" / "Demo" / "SecondHop.lean").write_text(
            "def innerKernel (n : Nat) : Nat := n + 1\n\n"
            "theorem innerKernel_pos (n : Nat) : 0 < innerKernel n := by\n"
            "  SECRET_PROOF_BODY_TOKEN\n",
            encoding="utf-8",
        )
        (root / "PhysProof" / "Demo" / "Helper.lean").write_text(
            "import PhysProof.Demo.SecondHop\n"
            "import PhysProof.Validation.RootGates\n\n"
            "def helperWrap (n : Nat) : Nat := innerKernel n\n\n"
            "private theorem helperWrap_private (n : Nat) : helperWrap n = helperWrap n := by\n"
            "  PRIVATE_BODY_TOKEN\n\n"
            "theorem demo_target (n : Nat) : helperWrap n = helperWrap n := by\n"
            "  SAME_NAME_EXCLUDED_TOKEN\n",
            encoding="utf-8",
        )
        (root / "PhysProof" / "Validation" / "RootGates.lean").write_text(
            "theorem helperWrap_validation_secret (n : Nat) : True := by trivial\n",
            encoding="utf-8",
        )
        (root / "PhysProof" / "Demo" / "Target.lean").write_text(
            "theorem target_secret_helper (n : Nat) : helperWrap n = helperWrap n := by rfl\n",
            encoding="utf-8",
        )
        return root

    def test_positive_compiled_search_and_prompt_builder(self) -> None:
        src_root = self._build_temp_physproof_src()
        g = _make_goal()
        sr = search_imported_declarations(
            g,
            physproof_src_dir=src_root,
            top_k=16,
            max_depth=3,
            expand_defs=True,
        )
        self.assertTrue(sr["source_file_excluded"])
        self.assertTrue(sr["source_module_excluded"])
        self.assertTrue(sr["proof_bodies_stripped"])
        hit_names = {h["name"] for h in sr["hits"]}
        self.assertIn("helperWrap", hit_names)
        self.assertIn("innerKernel_pos", hit_names)
        self.assertNotIn("helperWrap_private", hit_names)
        self.assertNotIn("demo_target", hit_names)
        self.assertNotIn("helperWrap_validation_secret", hit_names)
        joined_sigs = "\n".join(h["signature"] for h in sr["hits"])
        self.assertNotIn("SECRET_PROOF_BODY_TOKEN", joined_sigs)
        self.assertNotIn("PRIVATE_BODY_TOKEN", joined_sigs)

        prompt, meta = build_round1_prompt(g, FROZEN_STAGE_B_ARM, physproof_src_dir=src_root)
        self.assertIn(build_shared_task_prompt(g).strip(), prompt)
        self.assertIn("COMPILED_IMPORT_SEARCH", prompt)
        self.assertNotIn("LESSONS_STANDARD", prompt)
        self.assertNotIn("LESSONS_ZERO_AXIOM", prompt)
        self.assertEqual(meta["arm_id"], FROZEN_STAGE_B_ARM_ID)

        # Verify zero_axiom tier activates LESSONS_ZERO_AXIOM under frozen arm
        g_z0 = _make_goal(goal_id="f3_t02_z0", tier="zero_axiom")
        p_z0, _ = build_round1_prompt(g_z0, FROZEN_STAGE_B_ARM, physproof_src_dir=src_root)
        self.assertIn("LESSONS_ZERO_AXIOM", p_z0)

    def test_negative_search_direct_source_module_import_rejected(self) -> None:
        src_root = self._build_temp_physproof_src()
        g = _make_goal(imports=("PhysProof.Demo.Target",))
        with self.assertRaises(Engine1EvalError):
            search_imported_declarations(g, physproof_src_dir=src_root)

    def test_negative_search_source_file_path_leak_rejected(self) -> None:
        src_root = self._build_temp_physproof_src()
        g = _make_goal(
            imports=("PhysProof.Demo.Helper",),
            source_module="PhysProof.Demo.DifferentAlias",
            source_file="PhysProof/Demo/Helper.lean",
        )
        with self.assertRaises(Engine1EvalError):
            search_imported_declarations(g, physproof_src_dir=src_root)

    def test_negative_prompt_source_file_leakage_rejected(self) -> None:
        g = _make_goal(
            source_file="PhysProof/Demo/Target.lean",
            source_module="PhysProof.Demo.Target",
            statement_code="theorem demo_target : True := by\n  -- PhysProof/Demo/Target.lean\n  sorry",
        )
        with self.assertRaises(Engine1EvalError):
            build_round1_prompt(g, STANDARD_ARMS["baseline"])

    # ------------------------------------------------------------------
    # 5. Attempt Records, Aborted Runs, Verbatim Repair & Paired Comparison
    # ------------------------------------------------------------------
    def test_positive_attempt_record_and_aborted_accounting(self) -> None:
        g = _make_goal()
        arm = STANDARD_ARMS["baseline"]
        p1, meta1 = build_round1_prompt(g, arm)
        rec_ok = build_engine1_attempt_record(
            split="practice",
            arm=arm,
            goal=g,
            round_idx=1,
            model_id=REQUIRED_MODEL_ID,
            prompt_text=p1,
            candidate_code=_valid_candidate(g, "rfl"),
            verify_result=_make_verify_result(verified=True),
            component_meta=meta1,
            aborted=False,
        )
        self.assertTrue(rec_ok["verified"])
        self.assertFalse(rec_ok["aborted"])

        rec_abort_fail = build_engine1_attempt_record(
            split="practice",
            arm=arm,
            goal=g,
            round_idx=1,
            model_id=REQUIRED_MODEL_ID,
            prompt_text=p1,
            candidate_code="",
            verify_result=_make_verify_result(verified=False),
            component_meta=meta1,
            aborted=True,
            abort_reason="worker_timeout",
        )
        self.assertFalse(rec_abort_fail["verified"])
        self.assertTrue(rec_abort_fail["aborted"])
        summ = summarize_arm_attempts([g], [rec_abort_fail], arm_id="baseline", max_rounds=3)
        self.assertEqual(summ["aborted_attempts"], 1)
        self.assertEqual(summ["solved_count"], 0)

    def test_negative_aborted_attempt_cannot_be_verified(self) -> None:
        g = _make_goal()
        arm = STANDARD_ARMS["baseline"]
        p1, meta1 = build_round1_prompt(g, arm)
        rec = build_engine1_attempt_record(
            split="practice",
            arm=arm,
            goal=g,
            round_idx=1,
            model_id=REQUIRED_MODEL_ID,
            prompt_text=p1,
            candidate_code=_valid_candidate(g, "rfl"),
            verify_result=_make_verify_result(verified=True),
            component_meta=meta1,
            aborted=True,
            abort_reason="aborted_after_timeout",
        )
        self.assertFalse(rec["verified"])
        self.assertTrue(rec["aborted"])

    def _build_two_round_attempts(self, g: Benchmark40Goal, arm: ArmConfig, *, solve_r2: bool) -> list[dict]:
        src_root = self._build_temp_physproof_src()
        p1, meta1 = build_round1_prompt(g, arm, physproof_src_dir=src_root)
        r1 = build_engine1_attempt_record(
            split="practice",
            arm=arm,
            goal=g,
            round_idx=1,
            model_id=REQUIRED_MODEL_ID,
            prompt_text=p1,
            candidate_code=_valid_candidate(g, "simp"),
            verify_result=_make_verify_result(verified=False),
            component_meta=meta1,
        )
        p2 = build_expected_compiler_only_repair_prompt(
            r1, round1_prompt_text=p1, next_round_idx=2
        )
        r2 = build_engine1_attempt_record(
            split="practice",
            arm=arm,
            goal=g,
            round_idx=2,
            model_id=REQUIRED_MODEL_ID,
            prompt_text=p2,
            candidate_code=_valid_candidate(g, "rfl"),
            verify_result=_make_verify_result(verified=solve_r2),
            component_meta=meta1,
        )
        return [r1, r2]

    def test_positive_summarize_and_compare_arms(self) -> None:
        g = _make_goal()
        base_atts = self._build_two_round_attempts(g, STANDARD_ARMS["baseline"], solve_r2=False)
        eng_atts = self._build_two_round_attempts(g, FROZEN_STAGE_B_ARM, solve_r2=True)
        comp = compare_arm_against_baseline(
            [g],
            baseline_attempts=base_atts,
            engine_attempts=eng_atts,
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            max_rounds=3,
            token_budget_per_goal=120_000,
            total_token_budget=1_200_000,
        )
        self.assertEqual(comp["baseline"]["solved_count"], 0)
        self.assertEqual(comp["engine"]["solved_count"], 1)
        self.assertEqual(comp["final_contingency"]["engine_only"], [g.goal_id])
        self.assertEqual(comp["outcome"]["verdict_code"], "INCONCLUSIVE_NO_SIGNIFICANT_GAIN")
        ws = wilcoxon_signed_rank_summary([10.0, -5.0, 20.0])
        self.assertEqual(ws["n_nonzero"], 3)

    def test_negative_non_verbatim_repair_prompt_rejected(self) -> None:
        g = _make_goal()
        atts = self._build_two_round_attempts(g, STANDARD_ARMS["baseline"], solve_r2=True)
        atts[1]["prompt_text"] = atts[1]["prompt_text"] + "\nManual hint: use rfl\n"
        with self.assertRaises(Engine1EvalError):
            summarize_arm_attempts([g], atts, arm_id="baseline", max_rounds=3)

    def test_negative_token_budget_per_goal_exceeded_rejected(self) -> None:
        g = _make_goal()
        atts = self._build_two_round_attempts(g, STANDARD_ARMS["baseline"], solve_r2=True)
        with self.assertRaises(Engine1EvalError):
            summarize_arm_attempts(
                [g], atts, arm_id="baseline", max_rounds=3, token_budget_per_goal=10
            )

    def test_negative_shared_round1_task_block_mismatch_rejected(self) -> None:
        g = _make_goal()
        base_atts = self._build_two_round_attempts(g, STANDARD_ARMS["baseline"], solve_r2=False)
        eng_atts = self._build_two_round_attempts(g, FROZEN_STAGE_B_ARM, solve_r2=True)
        # Alter the shared task header in engine's R1 prompt and keep R2 verbatim relative to mutated R1
        eng_atts[0]["prompt_text"] = eng_atts[0]["prompt_text"].replace(
            "Goal ID:", "Altered Goal ID:"
        )
        eng_atts[1]["prompt_text"] = build_expected_compiler_only_repair_prompt(
            eng_atts[0], round1_prompt_text=eng_atts[0]["prompt_text"], next_round_idx=2
        )
        with self.assertRaises(Engine1EvalError):
            compare_arm_against_baseline(
                [g],
                baseline_attempts=base_atts,
                engine_attempts=eng_atts,
                engine_arm_id=FROZEN_STAGE_B_ARM_ID,
                max_rounds=3,
            )

    # ------------------------------------------------------------------
    # 6. Pre-Registered Exact McNemar & Stage-B Outcome Classification
    # ------------------------------------------------------------------
    def test_positive_mcnemar_and_outcome_classification(self) -> None:
        # 6-0 -> p = 0.03125 < 0.05 -> ENGINE_HELPS_FINAL
        mc60 = exact_mcnemar_two_sided(6, 0, alpha=0.05)
        self.assertAlmostEqual(mc60["p_value_two_sided"], 0.03125, places=6)
        self.assertTrue(mc60["significant_at_alpha"])
        out60 = classify_stage_b_outcome(
            final_b_engine_only=6, final_c_baseline_only=0, r1_b_engine_only=0, r1_c_baseline_only=0
        )
        self.assertEqual(out60["verdict_code"], "ENGINE_HELPS_FINAL")

        # 8-1 -> p = 0.0390625 < 0.05 -> ENGINE_HELPS_FINAL
        out81 = classify_stage_b_outcome(
            final_b_engine_only=8, final_c_baseline_only=1, r1_b_engine_only=0, r1_c_baseline_only=0
        )
        self.assertEqual(out81["verdict_code"], "ENGINE_HELPS_FINAL")

        # 0-6 -> ENGINE_HURTS
        out06 = classify_stage_b_outcome(
            final_b_engine_only=0, final_c_baseline_only=6, r1_b_engine_only=0, r1_c_baseline_only=0
        )
        self.assertEqual(out06["verdict_code"], "ENGINE_HURTS")

        # 2-2 tie -> TIE_OR_NO_GAIN
        out22 = classify_stage_b_outcome(
            final_b_engine_only=2, final_c_baseline_only=2, r1_b_engine_only=1, r1_c_baseline_only=1
        )
        self.assertEqual(out22["verdict_code"], "TIE_OR_NO_GAIN")

        # 1-3 -> TIE_OR_NO_GAIN
        out13 = classify_stage_b_outcome(
            final_b_engine_only=1, final_c_baseline_only=3, r1_b_engine_only=0, r1_c_baseline_only=1
        )
        self.assertEqual(out13["verdict_code"], "TIE_OR_NO_GAIN")

        # Final tie + R1 6-0 -> ENGINE_HELPS_COLD_R1_ONLY
        out_r1 = classify_stage_b_outcome(
            final_b_engine_only=0, final_c_baseline_only=0, r1_b_engine_only=6, r1_c_baseline_only=0
        )
        self.assertEqual(out_r1["verdict_code"], "ENGINE_HELPS_COLD_R1_ONLY")

    def test_negative_inconclusive_imbalance_not_claimed_as_win(self) -> None:
        for b, c, expected_p in ((5, 0, 0.0625), (4, 0, 0.125), (4, 1, 0.375), (3, 0, 0.25)):
            out = classify_stage_b_outcome(
                final_b_engine_only=b,
                final_c_baseline_only=c,
                r1_b_engine_only=0,
                r1_c_baseline_only=0,
                alpha=0.05,
            )
            self.assertAlmostEqual(
                out["final_mcnemar"]["p_value_two_sided"], expected_p, places=6
            )
            self.assertFalse(out["final_mcnemar"]["significant_at_alpha"])
            self.assertEqual(out["verdict_code"], "INCONCLUSIVE_NO_SIGNIFICANT_GAIN")

    # ------------------------------------------------------------------
    # 7. Fail-Closed Receipt Validation & Anti-Leakage
    # ------------------------------------------------------------------
    def test_positive_validate_practice_and_heldout_receipts(self) -> None:
        r_prac = _make_synthetic_receipt(
            split="practice",
            engine_arm_id="compiled_search",
            engine_arm_config=STANDARD_ARMS["compiled_search"].to_dict(),
            max_rounds=2,
            final_b=6,
            final_c=0,
        )
        v_prac = validate_engine1_receipt(r_prac)
        self.assertTrue(v_prac["ok"])

        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=6,
            final_c=0,
        )
        v_held = validate_engine1_receipt(r_held)
        self.assertTrue(v_held["ok"])

    def test_negative_practice_receipt_heldout_leakage_rejected(self) -> None:
        mf = load_benchmark40_manifest(verify=True)
        heldout_id = next(g["goal_id"] for g in mf["goals"] if g["split"] == "held_out_test")
        r_prac = _make_synthetic_receipt(
            split="practice",
            engine_arm_id="compiled_search",
            engine_arm_config=STANDARD_ARMS["compiled_search"].to_dict(),
            max_rounds=2,
            final_b=1,
            final_c=0,
        )
        r_prac["final_contingency"]["engine_only"] = [heldout_id]
        with self.assertRaises(HeldOutSplitLeakageError):
            validate_engine1_receipt(r_prac, manifest=mf)

    def test_negative_heldout_receipt_wrong_arm_rejected(self) -> None:
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id="lessons",
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=6,
            final_c=0,
        )
        with self.assertRaises(Engine1EvalError):
            validate_engine1_receipt(r_held)

    def test_negative_heldout_receipt_config_sha_tamper_rejected(self) -> None:
        bad_cfg = FROZEN_STAGE_B_ARM.to_dict()
        bad_cfg["config_sha256"] = "0" * 64
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=bad_cfg,
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=6,
            final_c=0,
        )
        with self.assertRaises(Engine1EvalError):
            validate_engine1_receipt(r_held)

    def test_negative_receipt_verdict_tamper_rejected(self) -> None:
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=4,
            final_c=1,
        )
        r_held["outcome"]["verdict_code"] = "ENGINE_HELPS_FINAL"
        with self.assertRaises(Engine1EvalError):
            validate_engine1_receipt(r_held)

    def test_negative_heldout_receipt_max_rounds_mismatch_rejected(self) -> None:
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=5,
            final_b=6,
            final_c=0,
        )
        with self.assertRaises(Engine1EvalError):
            validate_engine1_receipt(r_held)

    def test_negative_receipt_nonzero_kernel_authority_rejected(self) -> None:
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=6,
            final_c=0,
        )
        r_held["kernel_authority"] = 1
        with self.assertRaises(Engine1EvalError):
            validate_engine1_receipt(r_held)

    def test_zero_pii_guard_rejects_local_path_in_receipt(self) -> None:
        r_held = _make_synthetic_receipt(
            split="held_out_test",
            engine_arm_id=FROZEN_STAGE_B_ARM_ID,
            engine_arm_config=FROZEN_STAGE_B_ARM.to_dict(),
            max_rounds=STAGE_B_MAX_ROUNDS,
            final_b=0,
            final_c=0,
        )
        r_held["note"] = "/home/user/secret/path"
        self.assertTrue(len(find_pii_or_local_paths(json.dumps(r_held))) > 0)
        with self.assertRaises(ValueError):
            validate_engine1_receipt(r_held)

    def test_committed_stage_b_raw_output_receipt_valid(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        raw_path = repo_root / "docs" / "research" / "2026-12-31_engine1_benchmark40_raw_output.json"
        self.assertTrue(raw_path.is_file(), f"Missing committed Stage-B raw output: {raw_path}")
        raw_text = raw_path.read_text(encoding="utf-8")
        self.assertNotIn("/home/", raw_text)
        self.assertEqual(find_pii_or_local_paths(raw_text), [])
        assert_zero_pii(raw_text, context="committed_stage_b_raw_output")

        doc = json.loads(raw_text)
        verdict = validate_engine1_receipt(doc)
        self.assertTrue(verdict["ok"])
        self.assertEqual(doc["split"], "held_out_test")
        self.assertEqual(doc["engine_arm_id"], FROZEN_STAGE_B_ARM_ID)
        self.assertEqual(doc["engine_arm_config"]["config_sha256"], FROZEN_STAGE_B_CONFIG_SHA256)
        self.assertEqual(doc["max_rounds"], STAGE_B_MAX_ROUNDS)
        self.assertEqual(doc["baseline"]["solved_count"], 9)
        self.assertEqual(doc["engine"]["solved_count"], 13)
        self.assertEqual(len(doc["final_contingency"]["engine_only"]), 5)
        self.assertEqual(len(doc["final_contingency"]["baseline_only"]), 1)
        self.assertAlmostEqual(
            doc["outcome"]["final_mcnemar"]["p_value_two_sided"], 0.21875, places=6
        )
        self.assertEqual(doc["outcome"]["verdict_code"], "INCONCLUSIVE_NO_SIGNIFICANT_GAIN")
        self.assertEqual(doc["isolation_audit"]["total_subagents"], 25)
        self.assertEqual(doc["isolation_audit"]["total_isolation_violations"], 0)
        self.assertEqual(doc["aborted_run_disclosure"]["total_aborted_attempts"], 0)
        self.assertEqual(len(doc["per_attempt_records"]), 84)


if __name__ == "__main__":
    unittest.main()
