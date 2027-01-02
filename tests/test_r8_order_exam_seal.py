#!/usr/bin/env python3
"""Unit tests for the Round 8 ORDER pre-exam SHA-256 seal artifact.

Validates closed-world schema integrity, 64-hex SHA-256 format, bundle digest
reproducibility, and strict zero-PII / zero-local-path hygiene of
`docs/research/2027-01-01_r8_order_exam_sha256.json` without requiring the
sealed private exam directory to exist in CI.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unittest

from guards.pple_receipt import find_pii_or_local_paths


REPO_ROOT = Path(__file__).resolve().parent.parent
SEAL_PATH = REPO_ROOT / "docs" / "research" / "2027-01-01_r8_order_exam_sha256.json"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
UTC_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
BASENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.py$")

EXPECTED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "round",
        "job",
        "lane",
        "epistemic_label",
        "kernel_authority",
        "sealed_at_utc",
        "seal_revision_note",
        "counts",
        "sealed_files",
        "bundle_sha256",
        "verification_receipt",
    }
)

EXPECTED_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "exam_spacetime_families",
        "exam_non_spacetime_families",
        "total_exam_families",
        "o3_dimensions",
        "trap4_twin_families",
        "supported_sizes",
    }
)

EXPECTED_FILE_KEYS: frozenset[str] = frozenset({"filename", "sha256", "byte_size", "role"})

EXPECTED_FILENAMES: tuple[str, ...] = (
    "r8_order_exam_worlds.py",
    "trap4_twin_generators.py",
    "test_r8_order_exam_worlds.py",
)

ALLOWED_ROLES: frozenset[str] = frozenset(
    {
        "sealed_exam_worlds",
        "trap4_twin_generators",
        "sealed_exam_verification_suite",
    }
)

EXPECTED_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "test_suite_passed",
        "tests_run",
        "tests_failed",
        "tests_errors",
        "dual_check_pairs_per_product",
        "dual_check_mismatches",
        "strict_partial_order_all_valid",
        "trap1_matched_f2_verified",
        "trap2_permutation_and_blind_io_verified",
        "trap4_independence_verified",
        "trap4_thousand_order_verified",
        "stdlib_only_verified",
    }
)


class TestR8OrderExamSeal(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(SEAL_PATH.is_file(), f"Missing seal artifact: {SEAL_PATH.name}")
        self.raw_text = SEAL_PATH.read_text(encoding="utf-8")
        self.data = json.loads(self.raw_text)

    def test_closed_world_schema_and_metadata(self) -> None:
        self.assertIsInstance(self.data, dict)
        self.assertEqual(set(self.data.keys()), EXPECTED_TOP_KEYS)
        self.assertEqual(self.data["schema"], "physproof-r8-order-exam-seal/v1")
        self.assertEqual(self.data["round"], "round8")
        self.assertEqual(self.data["job"], "ORDER")
        self.assertEqual(self.data["lane"], "r8-order-1b")
        self.assertEqual(self.data["epistemic_label"], "computed_not_proved")
        self.assertEqual(self.data["kernel_authority"], 0)
        self.assertRegex(self.data["sealed_at_utc"], UTC_TS_RE)
        self.assertIsInstance(self.data["seal_revision_note"], str)
        self.assertTrue(self.data["seal_revision_note"].strip())

    def test_counts_consistency(self) -> None:
        counts = self.data["counts"]
        self.assertIsInstance(counts, dict)
        self.assertEqual(set(counts.keys()), EXPECTED_COUNT_KEYS)
        n_space = counts["exam_spacetime_families"]
        n_fake = counts["exam_non_spacetime_families"]
        n_total = counts["total_exam_families"]
        n_twins = counts["trap4_twin_families"]
        for val in (n_space, n_fake, n_total, n_twins):
            self.assertIsInstance(val, int)
            self.assertNotIsInstance(val, bool)
            self.assertGreater(val, 0)
        self.assertEqual(n_space + n_fake, n_total)
        self.assertEqual(counts["o3_dimensions"], [2, 3, 4, 5])
        self.assertEqual(n_twins, 3)
        self.assertEqual(counts["supported_sizes"], [128, 256, 512, 1024, 2048])

    def test_sealed_files_hashes_and_bundle_digest(self) -> None:
        sealed_files = self.data["sealed_files"]
        self.assertIsInstance(sealed_files, list)
        self.assertEqual(len(sealed_files), len(EXPECTED_FILENAMES))
        seen_names: list[str] = []
        seen_hashes: set[str] = set()
        bundle_lines: list[str] = []

        for entry in sealed_files:
            self.assertIsInstance(entry, dict)
            self.assertEqual(set(entry.keys()), EXPECTED_FILE_KEYS)
            fname = entry["filename"]
            digest = entry["sha256"]
            size = entry["byte_size"]
            role = entry["role"]

            self.assertIsInstance(fname, str)
            self.assertRegex(fname, BASENAME_RE)
            self.assertNotIn("/", fname)
            self.assertNotIn("\\", fname)
            self.assertNotIn("..", fname)

            self.assertIsInstance(digest, str)
            self.assertRegex(digest, HEX64_RE)
            self.assertIsInstance(size, int)
            self.assertNotIsInstance(size, bool)
            self.assertGreater(size, 0)
            self.assertIn(role, ALLOWED_ROLES)

            seen_names.append(fname)
            seen_hashes.add(digest)
            bundle_lines.append(f"{fname}:{digest}:{size}\n")

        self.assertEqual(tuple(seen_names), EXPECTED_FILENAMES)
        self.assertEqual(len(seen_hashes), len(EXPECTED_FILENAMES))

        bundle_hex = self.data["bundle_sha256"]
        self.assertIsInstance(bundle_hex, str)
        self.assertRegex(bundle_hex, HEX64_RE)
        recomputed = hashlib.sha256("".join(bundle_lines).encode("ascii")).hexdigest()
        self.assertEqual(bundle_hex, recomputed)

    def test_verification_receipt_fields(self) -> None:
        receipt = self.data["verification_receipt"]
        self.assertIsInstance(receipt, dict)
        self.assertEqual(set(receipt.keys()), EXPECTED_RECEIPT_KEYS)
        self.assertIs(receipt["test_suite_passed"], True)
        self.assertIsInstance(receipt["tests_run"], int)
        self.assertGreater(receipt["tests_run"], 0)
        self.assertEqual(receipt["tests_failed"], 0)
        self.assertEqual(receipt["tests_errors"], 0)
        self.assertIsInstance(receipt["dual_check_pairs_per_product"], int)
        self.assertGreaterEqual(receipt["dual_check_pairs_per_product"], 10_000)
        self.assertEqual(receipt["dual_check_mismatches"], 0)
        for flag in (
            "strict_partial_order_all_valid",
            "trap1_matched_f2_verified",
            "trap2_permutation_and_blind_io_verified",
            "trap4_independence_verified",
            "trap4_thousand_order_verified",
            "stdlib_only_verified",
        ):
            self.assertIs(receipt[flag], True, f"Receipt flag must be True: {flag}")

    def test_zero_pii_and_zero_local_paths(self) -> None:
        self.assertEqual(find_pii_or_local_paths(self.raw_text), [])
        for forbidden_substr in (
            "/home/",
            "/Users/",
            "C:\\",
            "/tmp/",
            "round8/exam",
            "physproof-coordination",
        ):
            self.assertNotIn(
                forbidden_substr,
                self.raw_text,
                f"Local or sealed directory reference leaked into seal JSON: {forbidden_substr!r}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
