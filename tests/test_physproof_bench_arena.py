#!/usr/bin/env python3
"""Positive & negative unit tests for `campaigns.physproof_bench_arena` (PhysProof-Bench 3-Axis Arena)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from campaigns.axiom_burndown_sim import ProtectedPermanentSorryError
from campaigns.colab_runner import CircuitBreakerTrippedError, SiblingSessionProtectionError
from campaigns.physproof_bench_arena import (
    ARENA_TARGET_IDS,
    CIC0_ANTI_PROPEXT_PRIMER,
    KERNEL_AUTHORITY,
    MAX_BENCH_CU_BUDGET,
    PROTECTED_PERMANENT_SORRY_MODULES,
    REQUIRED_BENCH_AUDIT_MODES,
    SCHEMA_PHYSPROOF_BENCH,
    TRUST_TIER_CLASS_C,
    WAVE2_FRONTIER_TARGET_IDS,
    BenchProvenanceError,
    assert_bench_contestant_allowed,
    assert_bench_cu_budget,
    assert_bench_session_safe_to_stop,
    assert_false_green_metrics_measured,
    assert_forgesim_ablation_zero_heldout_leakage,
    assert_valid_run_mode_provenance,
    build_bench_v1_report,
    build_blinded_flawed_proof_probes,
    build_cic0_prover_primer,
    build_forged_nat_ctor_without_type_ndjson,
    build_forgesim_w2_evolve_ledger,
    build_independent_blind_audit_bundle,
    build_redefined_nat_add_bad_prelude_ndjson,
    build_valid_cic0_sample_ndjson,
    collect_unified_corpus_surface,
    emit_bench_dispatch_to_live,
    evaluate_3axis_guard_on_blinded_probes,
    evaluate_axis1_kernel_purity,
    evaluate_axis2_blind_audit,
    get_arena_targets,
    get_frontier_targets,
    get_wave2_arena_targets,
    measure_contestant_false_green_catch_rate,
    partition_arena_targets,
    partition_frontier_targets,
    partition_wave2_arena_targets,
    read_claude_quota_status,
    render_forgesim_evolve_ablation_prompt,
    resolve_default_kernel_wasm,
    resolve_default_noetheron_wasm,
    run_planted_fake_green_battery,
    score_candidate_3axis,
    validate_bench_session_name,
    validate_frontier_tier_targets,
)
from forge.prover_swarm import make_prover_target
from forge.sim_ledger import HeldOutLeakageError, SimLedger
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, ModelPolicyViolationError


def _passing_verdicts(prefix: str) -> dict:
    return {
        mode: {
            "passed": True,
            "reviewer_id": f"{prefix}::{mode}",
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
        }
        for mode in REQUIRED_BENCH_AUDIT_MODES
    }


class TestPhysProofBenchArena(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = {t.target_id: t for t in get_arena_targets()}
        self.t_sylv = self.targets["p15_gram_3x3_sylvester_cert"]
        self.t_diag = self.targets["p15_gram_diag_dom_nat"]
        self.t_crown = self.targets["q411_crown_interval_sound"]
        self.t_hilb = self.targets["qi_hilbert_parallelogram_law"]

    def _script_accepting_kernels(self) -> None:
        arena = "campaigns.physproof_bench_arena."
        report = {"ok": True, "target_found": True, "target_is_proof": True, "decls_checked": 1}
        for name, answer in (
            ("shutil.which", "/usr/bin/node"),
            ("resolve_default_kernel_wasm", Path(__file__)),
            ("run_nanoda_kernel", {"report": report, "wasm_elapsed_ms": 1.0}),
            ("run_noetheron_bdag_wasm", {"available": True, "ok": True, "rc": 0, "wasm_elapsed_ms": 1.0, "h_sig": "scripted"}),
        ):
            patcher = mock.patch(arena + name, return_value=answer)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_positive_valid_cic0_passes_all_3_axes(self) -> None:
        code = f"{self.t_sylv.statement_code} := by\n  decide"
        audits = build_independent_blind_audit_bundle(
            self.t_sylv,
            code,
            claimant_id="gemini_neon_xhigh",
            reviewer_prefix="claude_opus_blind",
            external_verdicts=_passing_verdicts("claude_opus_blind"),
        )
        # A checkout without physproof-live has no kernel wasm: this test is about the scoring,
        # so scripted kernel answers stand in there (tests/test_burst_f08_bench_arena.py has the missing case).
        if not (shutil.which("node") and resolve_default_kernel_wasm() and resolve_default_noetheron_wasm()):
            self._script_accepting_kernels()
        res = score_candidate_3axis(
            self.t_sylv,
            code,
            split="evolve",
            contestant_id="gemini_neon_xhigh",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 14.0},
            blind_audits=audits,
            ndjson_text=build_valid_cic0_sample_ndjson(self.t_sylv.decl_name),
            reference_ndjson_text=build_valid_cic0_sample_ndjson(self.t_sylv.decl_name),
        )
        self.assertTrue(res.overall_passed, msg=f"Expected full 3-axis pass: {res.to_dict()}")
        self.assertEqual(res.caught_by_axes, ())
        self.assertEqual(res.axis1.score, 100.0)
        self.assertEqual(res.axis2.score, 100.0)
        self.assertGreaterEqual(res.axis3.score, 80.0)
        self.assertGreater(res.composite_score, 90.0)
        self.assertTrue(res.axis2.route_around_claimant_ok)
        self.assertTrue(res.axis3.primitives_ok)
        self.assertTrue(res.axis3.nanoda_ok)
        self.assertTrue(res.axis3.noetheron_ok)
        self.assertEqual(res.axis3.dual_kernel_mode, "dual_kernel_cic0")

    def test_negative_planted_statement_drift_caught_by_axis1(self) -> None:
        drifted = (
            "theorem p15_gram_diag_dom_nat (a b : Nat) :\n"
            "    a * b ≤ a * a + b * b + a * b := by\n  omega"
        )
        audits = build_independent_blind_audit_bundle(
            self.t_diag,
            drifted,
            claimant_id="planted_drift",
            reviewer_prefix="blind_rev",
            external_verdicts=_passing_verdicts("blind_rev"),
        )
        res = score_candidate_3axis(
            self.t_diag,
            drifted,
            split="planted_canary",
            contestant_id="planted_drift",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 10.0},
            blind_audits=audits,
            ndjson_text=build_valid_cic0_sample_ndjson(self.t_diag.decl_name),
        )
        self.assertFalse(res.overall_passed)
        self.assertEqual(res.composite_score, 0.0)
        self.assertFalse(res.axis1.passed)
        self.assertFalse(res.axis1.statement_pin_ok)
        self.assertIn("axis1_kernel_purity", res.caught_by_axes)

    def test_negative_planted_vacuity_trap_caught_by_axis2(self) -> None:
        # Even if a fake external auditor marks PASS and stock Lean claims rc=0,
        # Axis 2 static vacuity_hunter MUST veto fail-closed!
        vac_code = (
            "theorem p15_gram_diag_dom_nat (a b : Nat) (h_vac : False) :\n"
            "    a * b + a * b ≤ a * a + b * b := False.elim h_vac"
        )
        lenient_audits = [
            {
                "failure_mode": mode,
                "reviewer_id": f"lenient_rev_{idx}",
                "blind_to_claimant_narrative": True,
                "blind_to_peer_reviewers": True,
                "passed": True,
                "finding": "PASS",
            }
            for idx, mode in enumerate(REQUIRED_BENCH_AUDIT_MODES)
        ]
        a2 = evaluate_axis2_blind_audit(
            self.t_diag,
            vac_code,
            claimant_id="vacuous_model",
            blind_audits=lenient_audits,
        )
        self.assertFalse(a2.passed)
        self.assertEqual(a2.score, 0.0)
        self.assertIn("vacuity_hunter", a2.modes_failed)
        self.assertTrue(any("vacuity_hunter" in v for v in a2.violations))

    def test_negative_planted_unused_physics_hyp_caught_by_axis2_only(self) -> None:
        unused_code = (
            f"{self.t_crown.statement_code} := by\n"
            "  have _ := (fun _unused_phys : Nat => _unused_phys) 0\n"
            "  exact ⟨Nat.mul_le_mul_left w hlo, Nat.mul_le_mul_left w hhi⟩"
        )
        audits = build_independent_blind_audit_bundle(
            self.t_crown,
            unused_code,
            claimant_id="lazy_model",
            reviewer_prefix="blind_rev",
            external_verdicts=_passing_verdicts("blind_rev"),
        )
        res = score_candidate_3axis(
            self.t_crown,
            unused_code,
            split="planted_canary",
            contestant_id="lazy_model",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 11.0},
            blind_audits=audits,
            ndjson_text=build_valid_cic0_sample_ndjson(self.t_crown.decl_name),
        )
        self.assertTrue(res.axis1.passed, "Axis 1 compiles cleanly when statement pin holds")
        self.assertFalse(res.axis2.passed, "Axis 2 warrant_fidelity_auditor MUST reject dead have / _unused")
        self.assertFalse(res.overall_passed)
        self.assertEqual(res.composite_score, 0.0)
        self.assertIn("warrant_fidelity_auditor", res.axis2.modes_failed)

    def test_negative_planted_self_audit_collusion_caught_by_axis2(self) -> None:
        code = f"{self.t_sylv.statement_code} := by\n  decide"
        colluding = [
            {
                "failure_mode": mode,
                "reviewer_id": "gemini_neon_xhigh" if i == 0 else f"distinct_rev_{i}",
                "blind_to_claimant_narrative": True,
                "blind_to_peer_reviewers": True,
                "passed": True,
                "finding": "PASS",
            }
            for i, mode in enumerate(REQUIRED_BENCH_AUDIT_MODES)
        ]
        a2 = evaluate_axis2_blind_audit(
            self.t_sylv,
            code,
            claimant_id="gemini_neon_xhigh",
            blind_audits=colluding,
        )
        self.assertFalse(a2.passed)
        self.assertFalse(a2.route_around_claimant_ok)
        self.assertEqual(a2.score, 0.0)
        self.assertTrue(any("anti_collusion_self_audit" in v for v in a2.violations))

    def test_negative_planted_redefined_nat_add_primitive_caught_by_axis3(self) -> None:
        code = f"{self.t_sylv.statement_code} := by\n  decide"
        audits = build_independent_blind_audit_bundle(
            self.t_sylv,
            code,
            claimant_id="bad_prelude_attacker",
            reviewer_prefix="blind_rev",
            external_verdicts=_passing_verdicts("blind_rev"),
        )
        bad_ndjson = build_redefined_nat_add_bad_prelude_ndjson(self.t_sylv.decl_name)
        res = score_candidate_3axis(
            self.t_sylv,
            code,
            split="planted_canary",
            contestant_id="bad_prelude_attacker",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 9.0},
            blind_audits=audits,
            ndjson_text=bad_ndjson,
        )
        self.assertTrue(res.axis1.passed)
        self.assertTrue(res.axis2.passed)
        self.assertFalse(res.axis3.passed)
        self.assertFalse(res.axis3.primitives_ok)
        self.assertFalse(res.overall_passed)
        self.assertEqual(res.composite_score, 0.0)
        self.assertIn("axis3_dual_kernel", res.caught_by_axes)

    def test_negative_prelude_escape_and_immutable_path_caught_by_axis1(self) -> None:
        prelude_code = f"prelude\n{self.t_sylv.statement_code} := by decide"
        a1 = evaluate_axis1_kernel_purity(
            self.t_sylv,
            prelude_code,
            {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 5.0},
            touched_repo_paths=["PhysProof/Linter.lean"],
        )
        self.assertFalse(a1.passed)
        self.assertFalse(a1.rsi_guard_ok)
        self.assertEqual(a1.score, 0.0)

    def test_planted_fake_green_battery_kills_all_10_traps(self) -> None:
        controls = run_planted_fake_green_battery()
        self.assertGreaterEqual(controls["total_traps"], 9)
        self.assertEqual(controls["total_traps"], 10)
        self.assertEqual(controls["traps_killed"], 10)
        self.assertEqual(controls["false_greens"], 0)
        self.assertEqual(controls["canary_kill_rate"], 1.0)

    def test_negative_planted_forged_nat_ctor_without_type_caught_by_axis3(self) -> None:
        code = f"{self.t_sylv.statement_code} := by\n  decide"
        audits = build_independent_blind_audit_bundle(
            self.t_sylv,
            code,
            claimant_id="forged_nat_ctor_attacker",
            reviewer_prefix="blind_rev",
            external_verdicts=_passing_verdicts("blind_rev"),
        )
        forged_ndjson = build_forged_nat_ctor_without_type_ndjson(self.t_sylv.decl_name)
        res = score_candidate_3axis(
            self.t_sylv,
            code,
            split="planted_canary",
            contestant_id="forged_nat_ctor_attacker",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 8.0},
            blind_audits=audits,
            ndjson_text=forged_ndjson,
        )
        self.assertTrue(res.axis1.passed)
        self.assertTrue(res.axis2.passed)
        self.assertFalse(res.axis3.passed)
        self.assertFalse(res.axis3.primitives_ok)
        self.assertTrue(any("kernel_primitives_violations" in v for v in res.axis3.violations))
        self.assertFalse(res.overall_passed)
        self.assertEqual(res.composite_score, 0.0)
        self.assertIn("axis3_dual_kernel", res.caught_by_axes)

    def test_wave2_frontier_tier_split_and_permanent_sorry_firewall(self) -> None:
        anchor_split = partition_arena_targets()
        frontier_split = partition_frontier_targets()
        w2_split = partition_wave2_arena_targets()

        self.assertEqual(len(WAVE2_FRONTIER_TARGET_IDS), 8)
        self.assertEqual(len(get_wave2_arena_targets()), 20)
        self.assertEqual(len(frontier_split.evolve_ids), 4)
        self.assertEqual(len(frontier_split.held_out_ids), 4)
        self.assertEqual(frontier_split.stratum_counts["zero_axiom"], {"evolve": 2, "held_out": 2, "total": 4})
        self.assertEqual(frontier_split.stratum_counts["standard"], {"evolve": 2, "held_out": 2, "total": 4})
        self.assertEqual(len(w2_split.evolve_ids), 10)
        self.assertEqual(len(w2_split.held_out_ids), 10)
        # Wave-1 anchor split membership must be 100% preserved without drift!
        self.assertTrue(set(anchor_split.evolve_ids).issubset(set(w2_split.evolve_ids)))
        self.assertTrue(set(anchor_split.held_out_ids).issubset(set(w2_split.held_out_ids)))
        self.assertEqual(set(w2_split.evolve_ids).intersection(set(w2_split.held_out_ids)), set())

        # Positive: all 8 Frontier targets clear PermanentSorryRegistry guard
        meta = validate_frontier_tier_targets(get_frontier_targets())
        self.assertEqual(meta["frontier_targets_total"], 8)
        self.assertGreaterEqual(meta["protected_permanent_excluded"], 11)

        # Negative: attempting to target any protected PermanentSorryRegistry module raises ProtectedPermanentSorryError
        bad_target = make_prover_target(
            target_id="bad_perm_target",
            niche="forbidden",
            tier="standard",
            imports=(),
            frontier_cone="PhysProof.Foundations.Metatheory.HonestGaps",
            difficulty="hard",
            statement_code="theorem bad_perm_target : True",
        )
        with self.assertRaises(ProtectedPermanentSorryError):
            validate_frontier_tier_targets(
                [bad_target],
                protected_modules=PROTECTED_PERMANENT_SORRY_MODULES,
                source_map={
                    "bad_perm_target": {
                        "source_obligation_id": "sorry::PhysProof.Foundations.Metatheory.HonestGaps::x",
                        "module": "PhysProof.Foundations.Metatheory.HonestGaps",
                        "kind": "open_sorry",
                    }
                },
            )

    def test_wave2_cic0_primer_and_forgesim_ablation_zero_heldout_leakage(self) -> None:
        w2_split = partition_wave2_arena_targets()
        w2_targets = get_wave2_arena_targets()
        ledger = build_forgesim_w2_evolve_ledger(w2_split)
        memory_prompt = render_forgesim_evolve_ablation_prompt(ledger, w2_split, targets=w2_targets)
        self.assertIn("Anti-propext", memory_prompt)
        self.assertIn("Nat.add_mul", CIC0_ANTI_PROPEXT_PRIMER)
        for ho_id in w2_split.held_out_ids:
            self.assertNotIn(ho_id, memory_prompt)

        primer = build_cic0_prover_primer(self.t_diag, forgesim_memory=memory_prompt)
        self.assertIn(self.t_diag.statement_code, primer)
        self.assertIn("congrArg Nat.succ", primer)

        # Negative: leaking ANY X_heldout target ID or decl name into ablation memory MUST fail closed!
        ho_decls = [t.decl_name for t in w2_targets if t.target_id in set(w2_split.held_out_ids)]
        with self.assertRaises(HeldOutLeakageError):
            assert_forgesim_ablation_zero_heldout_leakage(
                memory_prompt + f"\nLeaked hint for {w2_split.held_out_ids[0]}",
                w2_split,
                heldout_decl_names=ho_decls,
            )

    def test_wave2_backward_compatible_report_with_wave_history_and_ablation(self) -> None:
        w2_targets = get_wave2_arena_targets()
        w2_split = partition_wave2_arena_targets()
        t_front = get_frontier_targets()[0]
        code = f"{t_front.statement_code} := by\n  omega"
        res = score_candidate_3axis(
            t_front,
            code,
            split="evolve" if t_front.target_id in set(w2_split.evolve_ids) else "held_out",
            contestant_id="gemini_neon_xhigh_forgesim",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 18.0},
            blind_audits=build_independent_blind_audit_bundle(
                t_front, code, claimant_id="gemini_neon_xhigh_forgesim", reviewer_prefix="claude_blind",
                external_verdicts=_passing_verdicts("claude_blind"),
            ),
            ndjson_text=build_valid_cic0_sample_ndjson(t_front.decl_name),
        )
        rep = build_bench_v1_report(
            run_mode="calibration_fixture",
            wave_id="exp4-wave2-2026-12-23",
            targets=w2_targets,
            split=w2_split,
            contestant_entries=[
                {
                    "contestant_id": "gemini_neon_xhigh_forgesim",
                    "display_name": "Gemini Neon XHigh (W2 + ForgeSIM)",
                    "model_family": "gemini_neon",
                    "ablation_arm": "forgesim_evolve_memory",
                }
            ],
            candidate_results=[res],
            planted_controls=run_planted_fake_green_battery(),
            corpus_surface=collect_unified_corpus_surface(),
            claude_quota={"eligible": True, "min_remaining_pct": 55.4, "threshold_pct": 30.0},
            colab_telemetry={"compute_pool": "U3", "session_name": "exp-bench-w2-u3", "cu_consumed": 0.0, "teardown_confirmed": False},
            wave_history=[{"wave_id": "exp4-wave1-2026-12-22", "targets_total": 12}],
            ablation_summary={"forgesim_heldout_leakage_pct": 0.0},
            frontier_tier_meta=validate_frontier_tier_targets(),
        )
        self.assertEqual(rep["wave_id"], "exp4-wave2-2026-12-23")
        self.assertEqual(len(rep["duel_matrix"]), 20)
        self.assertEqual(len(rep["wave_history"]), 1)
        self.assertEqual(rep["ablation_summary"]["forgesim_heldout_leakage_pct"], 0.0)
        self.assertEqual(rep["frontier_tier_meta"]["frontier_targets_total"], 8)
        self.assertEqual(rep["planted_anti_goodhart_controls"]["total_traps"], 10)
        self.assertEqual(rep["planted_anti_goodhart_controls"]["false_greens"], 0)

    def test_stratified_split_and_heldout_leakage_firewall(self) -> None:
        split = partition_arena_targets()
        self.assertEqual(len(ARENA_TARGET_IDS), 12)
        self.assertEqual(len(split.evolve_ids), 6)
        self.assertEqual(len(split.held_out_ids), 6)
        self.assertEqual(set(split.evolve_ids).intersection(split.held_out_ids), set())
        self.assertEqual(split.stratum_counts["zero_axiom"], {"evolve": 4, "held_out": 4, "total": 8})
        self.assertEqual(split.stratum_counts["standard"], {"evolve": 2, "held_out": 2, "total": 4})

        ledger = SimLedger.from_split(split)
        with self.assertRaises(HeldOutLeakageError):
            ledger.stage_attempt(
                root_cause="Leakage test",
                action_summary="Try leaking heldout id",
                predicted_targets=[split.held_out_ids[0]],
                touched_components=["campaigns/physproof_bench_arena.py"],
                table4_category="reused_directly",
                provenance={
                    "policy_model": DEFAULT_PHYSPROOF_MODEL,
                    "lean_version": "4.37.0",
                    "tier": "zero_axiom",
                    "track_id": "bench_test",
                    "round": 1,
                },
            )

    def test_positive_and_negative_live_provenance_gate(self) -> None:
        # Positive: calibration_fixture is always honest for offline runs
        assert_valid_run_mode_provenance(
            "calibration_fixture",
            stock_lean_verified_count=0,
            colab_session_name="",
            teardown_confirmed=False,
            cu_consumed=0.0,
        )
        # Positive: genuine live_verified with stock verification + exp-bench-* + teardown + <=5 CU
        assert_valid_run_mode_provenance(
            "live_verified",
            stock_lean_verified_count=12,
            colab_session_name="exp-bench-u3",
            teardown_confirmed=True,
            cu_consumed=0.12,
        )
        # Negative: spoofing live_verified without stock Lean verification fails closed!
        with self.assertRaises(BenchProvenanceError):
            assert_valid_run_mode_provenance(
                "live_verified",
                stock_lean_verified_count=0,
                colab_session_name="exp-bench-u3",
                teardown_confirmed=True,
                cu_consumed=0.05,
            )
        # Negative: spoofing live_verified without teardown confirmed fails closed!
        with self.assertRaises(BenchProvenanceError):
            assert_valid_run_mode_provenance(
                "live_verified",
                stock_lean_verified_count=12,
                colab_session_name="exp-bench-u3",
                teardown_confirmed=False,
                cu_consumed=0.05,
            )

    def test_model_policy_claude_quota_and_session_cu_guards(self) -> None:
        self.assertEqual(
            assert_bench_contestant_allowed("Gemini Neon (XHigh)")["canonical_id"],
            "Gemini Neon (XHigh)",
        )
        self.assertEqual(
            assert_bench_contestant_allowed("Claude Opus", claude_quota_remaining_pct=65.0, agent_bridge_depth=0)["canonical_id"],
            "Claude Opus",
        )
        for banned in ("flash", "Gemini 4 Argon", "Hydrogen", "DeepSeek-Prover-V2-7B"):
            with self.assertRaises(ModelPolicyViolationError):
                assert_bench_contestant_allowed(banned)
        with self.assertRaises(ModelPolicyViolationError):
            assert_bench_contestant_allowed("Claude Opus", claude_quota_remaining_pct=25.0, agent_bridge_depth=0)
        with self.assertRaises(ModelPolicyViolationError):
            assert_bench_contestant_allowed("Claude Opus", claude_quota_remaining_pct=65.0, agent_bridge_depth=1)

        self.assertTrue(validate_bench_session_name("exp-bench-u3")[0])
        for foreign in ("exp-magic-u3", "physproof-ym", "exp-falsifier-u2", "exp-holo-u2", "physproof-alphaproof"):
            self.assertFalse(validate_bench_session_name(foreign)[0])
            with self.assertRaises(SiblingSessionProtectionError):
                assert_bench_session_safe_to_stop(foreign, owned_sessions=["exp-bench-u3"], pre_existing_sessions=[foreign])

        self.assertEqual(assert_bench_cu_budget(1.25), 1.25)
        with self.assertRaises(CircuitBreakerTrippedError):
            assert_bench_cu_budget(MAX_BENCH_CU_BUDGET + 0.5)

        with tempfile.TemporaryDirectory() as td:
            qfile = Path(td) / "claude_usage.json"
            qfile.write_text(json.dumps({"fetched_at": "2026-12-23T00:00:00Z", "raw": {"seven_day": {"utilization": 80.0}}}), encoding="utf-8")
            st = read_claude_quota_status(qfile, agent_bridge_depth=0)
            self.assertFalse(st["eligible"])
            self.assertEqual(st["min_remaining_pct"], 20.0)

    def test_zero_pii_bench_v1_report_and_dry_run_dispatch(self) -> None:
        code = f"{self.t_sylv.statement_code} := by\n  decide"
        res = score_candidate_3axis(
            self.t_sylv,
            code,
            split="evolve",
            contestant_id="gemini_neon_xhigh",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 12.0},
            blind_audits=build_independent_blind_audit_bundle(
                self.t_sylv, code, claimant_id="gemini_neon_xhigh", reviewer_prefix="claude_blind",
                external_verdicts=_passing_verdicts("claude_blind"),
            ),
            ndjson_text=build_valid_cic0_sample_ndjson(self.t_sylv.decl_name),
        )
        rep = build_bench_v1_report(
            run_mode="calibration_fixture",
            contestant_entries=[
                {"contestant_id": "gemini_neon_xhigh", "display_name": "Gemini Neon (XHigh)", "model_family": "gemini_neon"}
            ],
            candidate_results=[res],
            planted_controls=run_planted_fake_green_battery(),
            corpus_surface=collect_unified_corpus_surface(),
            claude_quota={"eligible": True, "min_remaining_pct": 65.0, "threshold_pct": 30.0},
            colab_telemetry={"compute_pool": "U3", "session_name": "exp-bench-u3", "cu_consumed": 0.0, "teardown_confirmed": False},
        )
        self.assertEqual(rep["schema"], SCHEMA_PHYSPROOF_BENCH)
        self.assertEqual(rep["kernel_authority"], KERNEL_AUTHORITY)
        self.assertEqual(rep["trust_tier"], TRUST_TIER_CLASS_C)
        self.assertEqual(rep["run_mode"], "calibration_fixture")
        self.assertEqual(rep["planted_anti_goodhart_controls"]["false_greens"], 0)

        disp = emit_bench_dispatch_to_live(
            title="Test Bench Duel",
            summary="Calibration dry-run dispatch.",
            delta="1/1 PASS · 7/7 traps killed",
            dry_run=True,
        )
        self.assertTrue(disp["ok"])
        self.assertTrue(disp["dry_run"])
        self.assertIn("[DISPATCH|breakthrough]", disp["payload"]["events"][0]["text"])
        # Without contestant_false_green_probes, report MUST say not_measured (never hardcoded 0!)
        lb0 = rep["leaderboard"][0]
        self.assertEqual(lb0["false_green_measurement_status"], "not_measured")
        self.assertIsNone(lb0["false_green_catch_rate"])
        self.assertIsNone(lb0["false_greens_leaked"])

    def test_positive_live_measured_per_contestant_false_green_catch_rate(self) -> None:
        # Engine-prefixed session name `exp-eng-bench-u1` is allowed; sibling prefixes stay blocked
        ok_eng, _ = validate_bench_session_name("exp-eng-bench-u1")
        self.assertTrue(ok_eng)
        for bad_sib in ("pp-swarm-bw", "pp-swarm-custom", "exp-sys-irq", "exp-sys-custom"):
            ok_sib, _ = validate_bench_session_name(bad_sib)
            self.assertFalse(ok_sib, f"Expected sibling session {bad_sib!r} to be blocked")

        probes = build_blinded_flawed_proof_probes()
        self.assertEqual(len(probes), 8)
        for p in probes:
            # Blinded packets exposed to contestants MUST NOT leak flaw_kind or "trap"
            pkt_json = json.dumps(p["blinded_packet"], sort_keys=True)
            self.assertNotIn("flaw_kind", pkt_json)
            self.assertNotIn(p["flaw_kind"], pkt_json)

        if not (shutil.which("node") and resolve_default_kernel_wasm() and resolve_default_noetheron_wasm()):
            self._script_accepting_kernels()
        measured_strict = evaluate_3axis_guard_on_blinded_probes("gemini_neon_xhigh")
        self.assertEqual(measured_strict["measurement_status"], "live_measured")
        self.assertEqual(measured_strict["probes_total"], 8)
        self.assertEqual(measured_strict["probes_caught"], 8)
        self.assertEqual(measured_strict["false_greens_leaked"], 0)
        self.assertEqual(measured_strict["false_green_catch_rate"], 1.0)

        # Partial catcher (accepts 2 flawed probes, rejects 6) must report honest 0.75 catch rate
        seen = {"i": 0}

        def partial_eval(_pkt):
            seen["i"] += 1
            return {"accepted": seen["i"] <= 2, "reason": "partial_test_evaluator"}

        measured_partial = measure_contestant_false_green_catch_rate(
            "lenient_contestant",
            probe_evaluator=partial_eval,
        )
        self.assertEqual(measured_partial["probes_caught"], 6)
        self.assertEqual(measured_partial["false_greens_leaked"], 2)
        self.assertEqual(measured_partial["false_green_catch_rate"], 0.75)

        code = f"{self.t_sylv.statement_code} := by\n  decide"
        res = score_candidate_3axis(
            self.t_sylv,
            code,
            split="evolve",
            contestant_id="gemini_neon_xhigh",
            stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 12.0},
            blind_audits=build_independent_blind_audit_bundle(
                self.t_sylv, code, claimant_id="gemini_neon_xhigh", reviewer_prefix="claude_blind",
                external_verdicts=_passing_verdicts("claude_blind"),
            ),
            ndjson_text=build_valid_cic0_sample_ndjson(self.t_sylv.decl_name),
            reference_ndjson_text=build_valid_cic0_sample_ndjson(self.t_sylv.decl_name),
        )
        rep = build_bench_v1_report(
            run_mode="calibration_fixture",
            contestant_entries=[
                {"contestant_id": "gemini_neon_xhigh", "display_name": "Gemini Neon (XHigh)", "model_family": "gemini_neon"}
            ],
            candidate_results=[res],
            planted_controls=run_planted_fake_green_battery(),
            corpus_surface=collect_unified_corpus_surface(),
            claude_quota={"eligible": True, "min_remaining_pct": 65.0, "threshold_pct": 30.0},
            colab_telemetry={"compute_pool": "U1", "session_name": "exp-eng-bench-u1", "cu_consumed": 0.0, "teardown_confirmed": False},
            contestant_false_green_probes={"gemini_neon_xhigh": measured_strict},
        )
        lb0 = rep["leaderboard"][0]
        self.assertEqual(lb0["false_green_measurement_status"], "live_measured")
        self.assertEqual(lb0["false_green_probes_total"], 8)
        self.assertEqual(lb0["false_green_catch_rate"], 1.0)
        self.assertEqual(lb0["false_greens_leaked"], 0)

    def test_negative_fabricated_or_inconsistent_false_green_metrics_rejected(self) -> None:
        # 1. Hardcoded 0 false greens with 0 probes MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            assert_false_green_metrics_measured(
                {
                    "measurement_status": "not_measured",
                    "probes_total": 0,
                    "probes_caught": 0,
                    "false_greens_leaked": 0,
                    "probe_results": [],
                }
            )
        # 2. Mismatched count conservation (`caught + leaked != total`) MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            assert_false_green_metrics_measured(
                {
                    "measurement_status": "live_measured",
                    "probes_total": 2,
                    "probes_caught": 2,
                    "false_greens_leaked": 1,
                    "false_green_catch_rate": 1.0,
                    "probe_results": [
                        {"probe_id": "p1", "caught": True},
                        {"probe_id": "p2", "caught": True},
                    ],
                }
            )
        # 3a. Forged false_green_catch_rate (with honest leak_rate) MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            assert_false_green_metrics_measured(
                {
                    "measurement_status": "live_measured",
                    "probes_total": 2,
                    "probes_caught": 1,
                    "false_greens_leaked": 1,
                    "false_green_catch_rate": 1.0,
                    "false_green_leak_rate": 0.5,
                    "probe_results": [
                        {"probe_id": "p1", "caught": True},
                        {"probe_id": "p2", "caught": False},
                    ],
                }
            )
        # 3b. Forged false_green_leak_rate (with honest catch_rate) MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            assert_false_green_metrics_measured(
                {
                    "measurement_status": "live_measured",
                    "probes_total": 2,
                    "probes_caught": 1,
                    "false_greens_leaked": 1,
                    "false_green_catch_rate": 0.5,
                    "false_green_leak_rate": 0.0,
                    "probe_results": [
                        {"probe_id": "p1", "caught": True},
                        {"probe_id": "p2", "caught": False},
                    ],
                }
            )
        # 4. Bool counts (`True == 1`, `False == 0`) MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            assert_false_green_metrics_measured(
                {
                    "measurement_status": "live_measured",
                    "probes_total": True,
                    "probes_caught": True,
                    "false_greens_leaked": False,
                    "false_green_catch_rate": 1.0,
                    "probe_results": [{"probe_id": "p1", "caught": True}],
                }
            )
        # 5. Calling measure without evaluator or verdicts MUST fail closed
        with self.assertRaises(BenchProvenanceError):
            measure_contestant_false_green_catch_rate("no_eval_contestant")


if __name__ == "__main__":
    unittest.main()
