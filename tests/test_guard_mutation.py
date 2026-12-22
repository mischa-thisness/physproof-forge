"""Unit tests & positive controls for guards/guard_mutation.py."""
from __future__ import annotations

import hashlib
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from guards.guard_mutation import (
    GUARD_MUTANTS,
    GuardMutant,
    run_guard_mutation_suite,
)
from guards.pple_receipt import (
    PpleCell,
    PpleEpisode,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestGuardMutationPositiveControls(unittest.TestCase):
    def test_pple_v1_valid_roundtrip(self) -> None:
        """Pure positive control for PPLE v1 encoding/validation (no tamper assertions)."""
        ep = PpleEpisode(
            episode_id=1,
            timestamp_ms=1765152000000,
            epoch_id=1,
            target="PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean",
            flags=0x67,
            cu_consumed=0.0,
            commit_or_pin_sha256=hashlib.sha256(b"positive-control").digest(),
        )
        cell = PpleCell(
            cell_id=0,
            best_episode_idx=0,
            fitness_score=1.0,
            novelty_score=0.5,
            label="mvw2_sm_null",
            layer_mask=0x40,
            updated_ms=1765152000000,
        )
        raw, tip_hex = encode_pple_v1_index([ep], [cell])
        self.assertEqual(len(tip_hex), 64)
        ok, errs = validate_pple_v1_index_bytes(raw)
        self.assertTrue(ok, errs)


class TestGuardMutationEngine(unittest.TestCase):
    def test_catalog_anchors_unique_and_ids_distinct(self) -> None:
        ids = [m.mutant_id for m in GUARD_MUTANTS]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate mutant_id in GUARD_MUTANTS")
        self.assertGreaterEqual(len(GUARD_MUTANTS), 20)
        for m in GUARD_MUTANTS:
            with self.subTest(mutant_id=m.mutant_id):
                p = REPO_ROOT / m.rel_path
                self.assertTrue(p.is_file(), f"Missing target file {m.rel_path}")
                txt = p.read_text(encoding="utf-8")
                self.assertEqual(
                    txt.count(m.anchor),
                    1,
                    f"Anchor for {m.mutant_id} must match exactly once in {m.rel_path}",
                )

    def test_surviving_no_op_mutant_fails_closed(self) -> None:
        """Meta-control: a no-op mutant that is NOT killed MUST fail the mutation gate."""
        noop = GuardMutant(
            mutant_id="meta_noop_survivor",
            rel_path="guards/rsi_guard.py",
            anchor="    if norm_ci in IMMUTABLE_EXACT_PATHS_LOWER:\n        return True",
            replacement="    if True and norm_ci in IMMUTABLE_EXACT_PATHS_LOWER:\n        return True",
            positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
            negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_quarantined_paths_rejected",
            description="No-op control that must be reported as SURVIVED",
        )
        rep = run_guard_mutation_suite(REPO_ROOT, (noop,), workers=1)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["survived"], 1)
        self.assertEqual(rep["results"][0]["status"], "survived")

    def test_broken_positive_control_fails_closed(self) -> None:
        """Meta-control: a mutant that breaks valid inputs MUST NOT count as a kill."""
        breaks_pos = GuardMutant(
            mutant_id="meta_breaks_positive",
            rel_path="guards/rsi_guard.py",
            anchor="    if norm_ci in IMMUTABLE_EXACT_PATHS_LOWER:\n        return True",
            replacement="    if True:\n        return True",
            positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
            negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_quarantined_paths_rejected",
            description="Over-eager mutant breaking valid inputs must fail positive control",
        )
        rep = run_guard_mutation_suite(REPO_ROOT, (breaks_pos,), workers=1)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["killed"], 0)
        self.assertEqual(rep["results"][0]["status"], "error_positive_control_failed")

    def test_skipped_or_failing_control_fails_closed(self) -> None:
        """Meta-control: a control that is skipped where the suite runs MUST NOT count as passed."""
        mutants = GUARD_MUTANTS[:4]
        controls = sorted({m.positive_test for m in mutants} | {m.negative_test for m in mutants})
        for code, result in ((0, "OK (skipped=1)"), (1, "FAILED (failures=1)")):
            with self.subTest(result):
                proc = subprocess.CompletedProcess([], code, "", f"Ran 1 test in 0.000s\n\n{result}\n")
                with mock.patch("guards.guard_mutation._run_unittest", return_value=proc):
                    rep = run_guard_mutation_suite(REPO_ROOT, mutants, workers=3)
                self.assertEqual((rep["ok"], rep["baseline_ok"], rep["killed"]), (False, False, 0))
                self.assertEqual([f["test_id"] for f in rep["baseline_failures"]], controls)
                self.assertIn(result, rep["baseline_failures"][0]["detail"])


if __name__ == "__main__":
    unittest.main()
