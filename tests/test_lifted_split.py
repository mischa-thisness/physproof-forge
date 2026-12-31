"""Positive and negative tests for split-per-identity pure-CIC_0 export & browser 3-axis limits."""
from __future__ import annotations

import json
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

from control.lifted_sdp_batch import find_certificate_fast
from forge.lifted_split import (
    BROWSER_MAX_RAM_MB,
    BROWSER_MAX_RAW_BYTES,
    BROWSER_MAX_VERIFY_MS,
    SplitBundleError,
    check_browser_3axis_limits,
    verify_split_bundle_consistency,
    verify_split_bundle_with_nanoda,
    write_split_bundle,
)
from tests.test_kernel_primitives import needs_kernel
from tests.test_lifted_certificate import toy


class TestBrowser3AxisLimits(unittest.TestCase):
    def test_within_limits_passes(self) -> None:
        ok, viols = check_browser_3axis_limits(
            raw_bytes=BROWSER_MAX_RAW_BYTES,
            ram_mb=BROWSER_MAX_RAM_MB,
            verify_ms=BROWSER_MAX_VERIFY_MS,
        )
        self.assertTrue(ok)
        self.assertEqual(viols, [])

    def test_each_axis_exceeded_fails_closed(self) -> None:
        ok1, v1 = check_browser_3axis_limits(raw_bytes=BROWSER_MAX_RAW_BYTES + 1, ram_mb=100.0, verify_ms=1000.0)
        self.assertFalse(ok1)
        self.assertTrue(any("raw_bytes_exceeded" in v for v in v1))

        ok2, v2 = check_browser_3axis_limits(raw_bytes=1024, ram_mb=BROWSER_MAX_RAM_MB + 0.1, verify_ms=1000.0)
        self.assertFalse(ok2)
        self.assertTrue(any("ram_mb_exceeded" in v for v in v2))

        ok3, v3 = check_browser_3axis_limits(raw_bytes=1024, ram_mb=100.0, verify_ms=BROWSER_MAX_VERIFY_MS + 1.0)
        self.assertFalse(ok3)
        self.assertTrue(any("verify_ms_exceeded" in v for v in v3))


class TestSplitPerIdentityBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = toy(eps=64, error=F(1, 8), idle=True)
        cls.cert = find_certificate_fast(cls.system, backend="stdlib")

    def _stage(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        bdir = Path(td.name) / "split"
        write_split_bundle(bdir, self.system, self.cert, "toy")
        return bdir

    def test_split_bundle_consistency_passes(self) -> None:
        bdir = self._stage()
        cons = verify_split_bundle_consistency(bdir, self.system, "toy")
        self.assertEqual(cons["identity_count"], 8)
        self.assertEqual(cons["loop"], "toy")

    def test_missing_identity_file_rejected(self) -> None:
        bdir = self._stage()
        (bdir / "id_main.ndjson").unlink()
        with self.assertRaisesRegex(SplitBundleError, "missing identity file"):
            verify_split_bundle_consistency(bdir, self.system, "toy")

    def test_swapped_identity_files_rejected(self) -> None:
        bdir = self._stage()
        safe0 = (bdir / "id_safe_0.ndjson").read_text(encoding="utf-8")
        (bdir / "id_main.ndjson").write_text(safe0, encoding="utf-8")
        with self.assertRaisesRegex(SplitBundleError, "statement mismatch"):
            verify_split_bundle_consistency(bdir, self.system, "toy")

    def test_tampered_claim_pin_rejected(self) -> None:
        bdir = self._stage()
        mp = bdir / "manifest.json"
        doc = json.loads(mp.read_text(encoding="utf-8"))
        doc["claim_pin"] = "0" * 64
        mp.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(SplitBundleError, "claim_pin"):
            verify_split_bundle_consistency(bdir, self.system, "toy")

    def test_wrong_system_rejected(self) -> None:
        bdir = self._stage()
        other = toy(eps=32, error=F(1, 8), idle=True)
        with self.assertRaises(SplitBundleError):
            verify_split_bundle_consistency(bdir, other, "toy")

    @needs_kernel
    def test_split_bundle_verified_axiom_free_in_nanoda(self) -> None:
        bdir = self._stage()
        rec = verify_split_bundle_with_nanoda(bdir, self.system, "toy")
        self.assertTrue(rec["all_zero_axiom"])
        self.assertTrue(rec["browser_3axis_ok"])
        self.assertEqual(rec["identity_count"], 8)


if __name__ == "__main__":
    unittest.main()
