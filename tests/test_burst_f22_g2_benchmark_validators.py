"""The Gate G2-Phase2 validators must reject reports they cannot vouch for."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.test_g2_benchmarks import _sample_colab_report, _sample_sbi_report
from wave2.benchmarks import colab_class_smelli_bench as colab
from wave2.benchmarks import rtx5090_sbi_calibration as sbi_cal

_STANDALONE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import colab_class_smelli_bench as b
print(json.dumps(b.validate_colab_bench_report(json.loads(sys.argv[2]))))
try:
    b.run_linux_benchmark()
except RuntimeError as exc:
    print(exc)
"""


class TestColabValidator(unittest.TestCase):
    def test_file_copied_without_guards_does_not_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(colab.__file__, tmp)
            out = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _STANDALONE, tmp, json.dumps(_sample_colab_report())],
                capture_output=True, text=True, cwd=tmp, timeout=60, check=True,
            ).stdout.splitlines()
        ok, errs = json.loads(out[0])
        self.assertFalse(ok)
        self.assertTrue(any("pii_guard_unavailable" in e for e in errs), errs)
        self.assertIn("PII guard unavailable", out[1])

    def test_wrong_or_missing_reference_chisq_rejected(self) -> None:
        good = _sample_colab_report()
        self.assertEqual(colab.validate_colab_bench_report(good), (True, []))
        for bad in (1095.587041, 695.5871, float("nan"), None, "695.587041"):
            rep = copy.deepcopy(good)
            rep["candl_bench"]["reference_chisq"] = bad
            ok, errs = colab.validate_colab_bench_report(rep)
            self.assertFalse(ok, bad)
            self.assertTrue(any("reference_chisq" in e for e in errs), errs)


class TestRtx5090Environment(unittest.TestCase):
    def test_report_from_other_hardware_rejected(self) -> None:
        self.assertEqual(sbi_cal.validate_sbi_calibration_report(_sample_sbi_report()), (True, []))
        for key, bad in (
            ("cuda_available", False),
            ("device", "cpu"),
            ("gpu_name", "cpu-fallback"),
            ("gpu_name", "Tesla T4"),
        ):
            rep = _sample_sbi_report()
            rep["environment"][key] = bad
            ok, errs = sbi_cal.validate_sbi_calibration_report(rep)
            self.assertFalse(ok, (key, bad))
            self.assertTrue(any(key in e for e in errs), errs)
        rep = _sample_sbi_report()
        del rep["environment"]
        self.assertFalse(sbi_cal.validate_sbi_calibration_report(rep)[0])

    def test_run_without_cuda_stops_before_training(self) -> None:
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with mock.patch.dict(sys.modules, {"torch": torch, "sbi": types.ModuleType("sbi")}), mock.patch.object(
            sbi_cal, "_run_single_suite", side_effect=AssertionError("suite started")
        ):
            with self.assertRaisesRegex(RuntimeError, "RTX 5090"):
                sbi_cal.run_rtx5090_calibration()


if __name__ == "__main__":
    unittest.main()
