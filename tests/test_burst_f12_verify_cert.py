"""control.verify_cert must also reject a corrupt certificate when `python -O` removes asserts."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from control.q411_crown import (
    DuffingZOHParams,
    DyadicLayer,
    DyadicMLP,
    LyapCertSpec,
    QBox1,
    QBox2,
    QuadLyap,
    spec_sha256,
)

ROOT = Path(__file__).resolve().parents[1]


class TestBurstF12VerifyCert(unittest.TestCase):
    def test_corrupt_certificate_is_rejected_with_and_without_optimisation(self) -> None:
        # A controller that always outputs 0, and a tree with one leaf that covers nothing.
        spec = LyapCertSpec(
            params=DuffingZOHParams(65536, 32768, 1040384, 4194304),
            controller=DyadicMLP(
                hidden=[DyadicLayer(weights=[[0, 0]], bias=[0])], out_weights=[0], out_bias=0
            ),
            quad_lyap=QuadLyap(1793024, 613376, 808448),
            neural_lyap=None,
            domain=QBox2(QBox1(-786432, 786432), QBox1(-1048576, 1048576)),
            ball=QBox2(QBox1(-65536, 65536), QBox1(-65536, 65536)),
            sublevel_c=524288,
            eta=160,
        )
        bundle = {
            "spec": asdict(spec),
            "tree": {"kind": "insideBall"},
            "summary": {"sha256": spec_sha256(spec)},
        }
        with tempfile.TemporaryDirectory() as td:
            cert = Path(td) / "duffing_cert.json"
            cert.write_text(json.dumps(bundle), encoding="utf-8")
            for flags in ([], ["-O"]):
                proc = subprocess.run(
                    [sys.executable, "-B", *flags, "-m", "control.verify_cert", str(cert)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertNotIn('"ok": true', proc.stdout)
                self.assertIn("failed", proc.stderr)


if __name__ == "__main__":
    unittest.main()
