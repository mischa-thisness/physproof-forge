"""Positive & negative unit tests for FORGE-3 40-goal hash-locked benchmark & guards."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

from forge.benchmark40 import (
    DEFAULT_MANIFEST_PATH,
    assert_sim_ledger_benchmark40_clean,
    build_public_summary,
    create_benchmark40_sim_ledger,
    get_held_out_test_goals,
    get_practice_goals,
    load_benchmark40_goals,
    load_benchmark40_manifest,
    safe_stage_practice_attempt,
)
from forge.prover_swarm import (
    BENCHMARK_TARGETS,
    assert_statement_pin_preserved,
)
from forge.sim_ledger import HeldOutLeakageError
from guards.benchmark40_guard import (
    ALLOWED_DIFFICULTIES,
    EXCLUDED_EXISTING_BENCHMARK_IDS,
    HELD_OUT_SPLIT_SHA256,
    KERNEL_AUTHORITY,
    MANIFEST_SHA256,
    MAX_COMMIT_DATE,
    MIN_COMMIT_DATE,
    PRACTICE_SPLIT_SHA256,
    REQUIRED_GOAL_COUNT,
    SCHEMA_BENCHMARK40,
    SPLIT_SALT,
    HeldOutSplitLeakageError,
    ManifestIntegrityError,
    ProofLeakageError,
    assert_benchmark40_manifest_valid,
    assert_no_existing_benchmark_overlap,
    assert_no_held_out_split_leakage,
    assert_post_dec1_provenance,
    assert_proof_stripped_and_clean,
    assign_hash_locked_split,
    compute_goal_split_hash,
    compute_manifest_sha256,
    guard_practice_cache_write,
)
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL
from guards.pple_receipt import assert_zero_pii

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rehash_manifest(manifest: dict) -> dict:
    """Recompute manifest_sha256 after a controlled test mutation (without altering frozen constants)."""
    out = copy.deepcopy(manifest)
    out["manifest_sha256"] = compute_manifest_sha256(out)
    return out


class TestForge3Benchmark40Positive(unittest.TestCase):
    def test_pure_stdlib_and_zero_kernel_authority(self) -> None:
        stdlib = set(sys.stdlib_module_names)
        allowed_local = {"forge", "guards"}
        for rel in ("guards/benchmark40_guard.py", "forge/benchmark40.py"):
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], stdlib | allowed_local)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".")[0], stdlib | allowed_local)
        self.assertEqual(KERNEL_AUTHORITY, 0)

    def test_frozen_manifest_valid_and_deterministic_hash_split(self) -> None:
        manifest = load_benchmark40_manifest(DEFAULT_MANIFEST_PATH, verify=True)
        verdict = assert_benchmark40_manifest_valid(manifest)
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["total_goals"], REQUIRED_GOAL_COUNT)
        self.assertEqual(verdict["practice_count"], 20)
        self.assertEqual(verdict["held_out_test_count"], 20)
        self.assertEqual(verdict["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(verdict["practice_split_sha256"], PRACTICE_SPLIT_SHA256)
        self.assertEqual(verdict["heldout_split_sha256"], HELD_OUT_SPLIT_SHA256)

        # Independently verify SHA-256(f"{SPLIT_SALT}:{goal_id}") reproducibility
        recomputed = assign_hash_locked_split(manifest["goals"], split_salt=SPLIT_SALT)
        self.assertEqual(recomputed["practice_split_sha256"], PRACTICE_SPLIT_SHA256)
        self.assertEqual(recomputed["heldout_split_sha256"], HELD_OUT_SPLIT_SHA256)
        for g in manifest["goals"]:
            expected_h = hashlib.sha256(f"{SPLIT_SALT}:{g['goal_id']}".encode("utf-8")).hexdigest()
            self.assertEqual(g["split_hash"], expected_h)
            self.assertEqual(g["split"], recomputed["split_by_id"][g["goal_id"]])
            self.assertTrue(g["proof_stripped"])
            self.assertGreaterEqual(g["source_commit_date"], MIN_COMMIT_DATE)
            self.assertLessEqual(g["source_commit_date"], MAX_COMMIT_DATE)
            self.assertGreaterEqual(g["first_proved_date"], MIN_COMMIT_DATE)
            self.assertLessEqual(g["first_proved_date"], MAX_COMMIT_DATE)

        for diff in ALLOWED_DIFFICULTIES:
            self.assertEqual(verdict["per_difficulty_counts"][diff]["total"], 10)
            self.assertEqual(verdict["per_difficulty_counts"][diff]["practice"], 5)
            self.assertEqual(verdict["per_difficulty_counts"][diff]["held_out_test"], 5)

    def test_distinct_files_zero_overlap_and_prover_target_pinning(self) -> None:
        goals = load_benchmark40_goals(DEFAULT_MANIFEST_PATH, verify=True)
        self.assertEqual(len(goals), 40)
        self.assertEqual(len({g.source_file for g in goals}), 40)
        self.assertGreaterEqual(len({g.area for g in goals}), 15)

        existing_ids = {t.target_id for t in BENCHMARK_TARGETS} | set(EXCLUDED_EXISTING_BENCHMARK_IDS)
        for g in goals:
            self.assertNotIn(g.goal_id, existing_ids)
            self.assertNotIn(g.theorem_name, existing_ids)
            pt = g.to_prover_target()
            self.assertEqual(pt.target_id, g.goal_id)
            self.assertEqual(pt.decl_name, g.theorem_name)
            self.assertEqual(pt.statement_sha256, g.statement_header_sha256)
            assert_statement_pin_preserved(pt, g.statement_code)
            stub = g.render_lean_stub()
            self.assertIn(g.statement_code, stub)
            self.assertNotIn(f"import {g.source_module}", stub)
            assert_zero_pii(stub, context=f"stub:{g.goal_id}")

    def test_practice_accessor_and_sim_ledger_positive_workflow(self) -> None:
        practice = get_practice_goals()
        self.assertEqual(len(practice), 20)
        self.assertTrue(all(g.split == "practice" for g in practice))

        held = get_held_out_test_goals(sealed_eval_ack=True)
        self.assertEqual(len(held), 20)
        self.assertTrue(all(g.split == "held_out_test" for g in held))
        self.assertTrue({g.goal_id for g in practice}.isdisjoint({g.goal_id for g in held}))

        ledger, split = create_benchmark40_sim_ledger()
        self.assertEqual(len(split.evolve_ids), 20)
        self.assertEqual(len(split.held_out_ids), 20)

        p0 = practice[0]
        staged = safe_stage_practice_attempt(
            ledger,
            root_cause="Practice target algebraic simplification gap",
            action_summary="Try direct rewrite on practice goal",
            predicted_targets=[p0.goal_id],
            touched_components=["forge/benchmark40.py"],
            table4_category="inherited_and_extended",
            provenance={
                "policy_model": DEFAULT_PHYSPROOF_MODEL,
                "lean_version": "4.37.0",
                "tier": p0.tier,
                "track_id": "forge3_practice_eval",
                "round": 1,
            },
            stratum=p0.difficulty,
        )
        ledger.commit_attempt_outcome(
            attempt_id=staged.attempt_id,
            passed_targets=[p0.goal_id],
            total=20,
            observation_summary="Practice goal compiled under stock Lean v4.37.0",
        )
        assert_sim_ledger_benchmark40_clean(ledger)

    def test_public_summary_seals_held_out_ids_and_passes_zero_pii(self) -> None:
        summary = build_public_summary()
        self.assertEqual(summary["schema"], SCHEMA_BENCHMARK40)
        self.assertTrue(summary["held_out_test_closed"])
        self.assertEqual(summary["practice_count"], 20)
        self.assertEqual(summary["held_out_test_count"], 20)
        self.assertEqual(len(summary["practice_goal_ids"]), 20)
        serialized = json.dumps(summary, sort_keys=True)
        assert_zero_pii(serialized, context="test_public_summary")
        for g in get_held_out_test_goals(sealed_eval_ack=True):
            self.assertNotIn(g.goal_id, serialized)
            self.assertNotIn(g.theorem_name, serialized)

    def test_guard_practice_cache_write_accepts_practice_payload(self) -> None:
        manifest = load_benchmark40_manifest(verify=True)
        p_ids = [g["goal_id"] for g in manifest["goals"] if g["split"] == "practice"]
        guard_practice_cache_write(
            {"cache_type": "prompt_rules", "goal_ids": p_ids[:3], "notes": "practice-only"},
            manifest=manifest,
            sink_name="test_tuning_cache",
        )


class TestForge3Benchmark40NegativeControls(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = load_benchmark40_manifest(DEFAULT_MANIFEST_PATH, verify=True)
        self.practice_goal = next(g for g in self.manifest["goals"] if g["split"] == "practice")
        self.held_out_goal = next(g for g in self.manifest["goals"] if g["split"] == "held_out_test")

    def test_held_out_accessor_closed_without_ack(self) -> None:
        with self.assertRaises(HeldOutSplitLeakageError):
            get_held_out_test_goals()
        with self.assertRaises(HeldOutSplitLeakageError):
            get_held_out_test_goals(sealed_eval_ack=False)

    def test_held_out_goal_id_blocked_from_sim_and_tuning_cache(self) -> None:
        with self.assertRaises(HeldOutSplitLeakageError):
            guard_practice_cache_write(
                {"predicted_targets": [self.held_out_goal["goal_id"]]},
                manifest=self.manifest,
                sink_name="rule_mining_cache",
            )
        ledger, _ = create_benchmark40_sim_ledger()
        with self.assertRaises(HeldOutSplitLeakageError):
            safe_stage_practice_attempt(
                ledger,
                root_cause="Attempted write on held-out goal",
                action_summary="Should fail closed",
                predicted_targets=[self.held_out_goal["goal_id"]],
                touched_components=["forge/benchmark40.py"],
                table4_category="inherited_and_extended",
                provenance={
                    "policy_model": DEFAULT_PHYSPROOF_MODEL,
                    "lean_version": "4.37.0",
                    "tier": self.held_out_goal["tier"],
                    "track_id": "forge3_neg",
                    "round": 1,
                },
                manifest=self.manifest,
            )
        # SimLedger itself ALSO independently blocks held-out targets
        with self.assertRaises(HeldOutLeakageError):
            ledger.stage_attempt(
                root_cause="Direct bypass attempt",
                action_summary="Should still fail closed in SimLedger",
                predicted_targets=[self.held_out_goal["goal_id"]],
                touched_components=["forge/benchmark40.py"],
                table4_category="inherited_and_extended",
                provenance={
                    "policy_model": DEFAULT_PHYSPROOF_MODEL,
                    "lean_version": "4.37.0",
                    "tier": "standard",
                    "track_id": "forge3_neg_direct",
                    "round": 1,
                },
            )

    def test_held_out_theorem_name_and_hash_leakage_blocked(self) -> None:
        with self.assertRaises(HeldOutSplitLeakageError):
            guard_practice_cache_write(
                {"note": f"tuning prompt mentions {self.held_out_goal['theorem_name']}"},
                manifest=self.manifest,
                sink_name="prompt_cache",
            )
        with self.assertRaises(HeldOutSplitLeakageError):
            guard_practice_cache_write(
                {"hash_ref": self.held_out_goal["split_hash"]},
                manifest=self.manifest,
                sink_name="hash_cache",
            )
        with self.assertRaises(HeldOutSplitLeakageError):
            assert_no_held_out_split_leakage(
                {"x": "anything"},
                held_out_ids=[],
                sink_name="unguarded_cache",
            )

    def test_proof_stripped_flag_false_rejected(self) -> None:
        bad = copy.deepcopy(self.practice_goal)
        bad["proof_stripped"] = False
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad)

    def test_leaked_proof_body_and_hint_keys_rejected(self) -> None:
        bad_tactic = copy.deepcopy(self.practice_goal)
        bad_tactic["statement_code"] = bad_tactic["statement_code"].replace(
            ":= by\n  sorry",
            ":= by\n  simp\n  sorry",
        )
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_tactic)

        bad_key = copy.deepcopy(self.practice_goal)
        bad_key["proof_hint"] = "apply ring"
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_key)

    def test_self_module_import_and_unsafe_context_rejected(self) -> None:
        bad_imp = copy.deepcopy(self.practice_goal)
        bad_imp["imports"] = list(bad_imp["imports"]) + [bad_imp["source_module"]]
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_imp)

        bad_ctx = copy.deepcopy(self.practice_goal)
        bad_ctx["context_lines"] = list(bad_ctx["context_lines"]) + ["lemma helper : True := trivial"]
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_ctx)

    def test_escape_hatch_and_vacuous_statement_rejected(self) -> None:
        bad_esc = copy.deepcopy(self.practice_goal)
        bad_esc["statement_code"] = "theorem demo_bad (h : native_decide = 1) : 1 = 1 := by\n  sorry"
        bad_esc["theorem_name"] = "demo_bad"
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_esc)

        bad_vac = copy.deepcopy(self.practice_goal)
        bad_vac["statement_code"] = "theorem demo_vac (h : False) : 1 = 2 := by\n  sorry"
        bad_vac["theorem_name"] = "demo_vac"
        with self.assertRaises(ProofLeakageError):
            assert_proof_stripped_and_clean(bad_vac)

    def test_pre_dec1_commit_date_and_bad_sha_rejected(self) -> None:
        old_goal = copy.deepcopy(self.practice_goal)
        old_goal["source_commit_date"] = "2026-11-30"
        with self.assertRaises(ManifestIntegrityError):
            assert_post_dec1_provenance(old_goal)

        bad_sha = copy.deepcopy(self.practice_goal)
        bad_sha["source_commit_sha"] = "not-a-sha"
        with self.assertRaises(ManifestIntegrityError):
            assert_post_dec1_provenance(bad_sha)

        third_party = copy.deepcopy(self.practice_goal)
        third_party["source_file"] = "PhysProof/ThirdParty/DeepMind/Foo.lean"
        with self.assertRaises(ManifestIntegrityError):
            assert_post_dec1_provenance(third_party)

    def test_existing_benchmark_overlap_rejected(self) -> None:
        dup_goals = [copy.deepcopy(self.practice_goal)]
        dup_goals[0]["goal_id"] = "p15_gram_diag_dom_nat"
        with self.assertRaises(ManifestIntegrityError):
            assert_no_existing_benchmark_overlap(dup_goals)

        dup_unseen = [copy.deepcopy(self.practice_goal)]
        dup_unseen[0]["theorem_name"] = "unseen_cic0_weighted_am_gm_nat"
        with self.assertRaises(ManifestIntegrityError):
            assert_no_existing_benchmark_overlap(dup_unseen)

    def test_wrong_goal_count_rejected(self) -> None:
        short = copy.deepcopy(self.manifest)
        short["goals"] = short["goals"][:-1]
        short = _rehash_manifest(short)
        with self.assertRaises(ManifestIntegrityError):
            assert_benchmark40_manifest_valid(short, expected_manifest_sha256=None)

    def test_imbalanced_difficulty_tiers_rejected(self) -> None:
        skewed = copy.deepcopy(self.manifest["goals"])
        m_idx = next(i for i, g in enumerate(skewed) if g["difficulty"] == "medium")
        skewed[m_idx]["difficulty"] = "easy"
        with self.assertRaises(ManifestIntegrityError):
            assign_hash_locked_split(skewed, split_salt=SPLIT_SALT)

    def test_tampered_split_assignment_rejected(self) -> None:
        tampered = copy.deepcopy(self.manifest)
        # Swap a practice goal and a held_out_test goal in the same difficulty tier
        p_idx = next(i for i, g in enumerate(tampered["goals"]) if g["difficulty"] == "easy" and g["split"] == "practice")
        h_idx = next(i for i, g in enumerate(tampered["goals"]) if g["difficulty"] == "easy" and g["split"] == "held_out_test")
        tampered["goals"][p_idx]["split"] = "held_out_test"
        tampered["goals"][h_idx]["split"] = "practice"
        tampered = _rehash_manifest(tampered)
        with self.assertRaises(ManifestIntegrityError):
            assert_benchmark40_manifest_valid(
                tampered,
                expected_manifest_sha256=None,
                expected_practice_sha256=None,
                expected_heldout_sha256=None,
            )

    def test_tampered_split_hash_rejected(self) -> None:
        tampered = copy.deepcopy(self.manifest)
        tampered["goals"][0]["split_hash"] = "0" * 64
        tampered = _rehash_manifest(tampered)
        with self.assertRaises(ManifestIntegrityError):
            assert_benchmark40_manifest_valid(tampered, expected_manifest_sha256=None)

    def test_tampered_manifest_sha256_rejected(self) -> None:
        tampered = copy.deepcopy(self.manifest)
        tampered["manifest_sha256"] = "f" * 64
        with self.assertRaises(ManifestIntegrityError):
            assert_benchmark40_manifest_valid(tampered, expected_manifest_sha256=None)

        # Also check frozen MANIFEST_SHA256 catches a rehashed edit to metadata
        rehashed = copy.deepcopy(self.manifest)
        rehashed["goals"][0]["difficulty_rationale"] = "Altered rationale text."
        rehashed = _rehash_manifest(rehashed)
        with self.assertRaises(ManifestIntegrityError):
            assert_benchmark40_manifest_valid(rehashed)

    def test_sim_ledger_scan_catches_sneaked_held_out_reference(self) -> None:
        ledger, _ = create_benchmark40_sim_ledger()
        # Simulate a corrupted/tampered ledger with a held-out theorem name injected in memory
        ledger.problems.append(
            {
                "id": "P99",
                "root_cause": f"Leaked reference to {self.held_out_goal['theorem_name']}",
                "table4_category": "inherited_and_extended",
                "stratum": "hard",
                "opened_round": 1,
                "attempts": [],
            }
        )
        with self.assertRaises(HeldOutSplitLeakageError):
            assert_sim_ledger_benchmark40_clean(ledger, manifest=self.manifest)


if __name__ == "__main__":
    unittest.main()
