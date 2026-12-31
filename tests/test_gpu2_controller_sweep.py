"""Tests for GPU-2 controller sweep serialization, worker script builders, and local verification."""
from __future__ import annotations

import ast
import shutil
import unittest
from fractions import Fraction as F
from pathlib import Path

from campaigns.gpu2_controller_sweep import (
    KERNEL_AUTHORITY,
    build_campaign_worker_source,
    build_pilot_worker_source,
    bundle_forge_modules,
    deserialize_certificate,
    deserialize_system,
    serialize_certificate,
    serialize_system,
    verify_proposed_certificate_locally,
)
from control.lifted_certificate import Circuit, check
from control.lifted_sdp_batch import find_certificate_fast
from forge.nanoda_fastpath import resolve_default_kernel_wasm

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_loop():
    c = Circuit(("x",))
    x = c.state[0]
    r = c.relu(x, "r0")
    x_next = x * F(1, 2) - r * F(1, 4)
    return c.finish(name="tiny_gpu2_test", out=[x_next], p=[[1]], c=1, eps=0, rn=3, m=2)


class TestGpu2ControllerSweep(unittest.TestCase):
    def test_kernel_authority_is_zero(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)

    def test_system_and_certificate_serialization_roundtrip_is_exact(self) -> None:
        sys_obj = _tiny_loop()
        cert = find_certificate_fast(sys_obj, backend="stdlib")
        self.assertTrue(check(sys_obj, cert))

        sys_rt = deserialize_system(serialize_system(sys_obj))
        cert_rt = deserialize_certificate(serialize_certificate(cert))
        self.assertEqual(sys_rt, sys_obj)
        self.assertEqual(cert_rt, cert)
        self.assertTrue(check(sys_rt, cert_rt))

    def test_bundle_and_worker_sources_parse_cleanly(self) -> None:
        b64_a, sha_a = bundle_forge_modules(REPO_ROOT)
        b64_b, sha_b = bundle_forge_modules(REPO_ROOT)
        self.assertEqual(sha_a, sha_b)
        self.assertEqual(b64_a, b64_b)

        pilot_src, pilot_sha = build_pilot_worker_source(REPO_ROOT)
        ast.parse(pilot_src)
        self.assertEqual(len(pilot_sha), 64)
        self.assertIn("assert_fp64_gpu_allowed", pilot_src)
        self.assertIn("pilot_go_checks_passed", pilot_src)

        for phase in ("p2_p3", "p4"):
            src, sha = build_campaign_worker_source(REPO_ROOT, phase=phase)
            ast.parse(src)
            self.assertEqual(len(sha), 64)
            self.assertIn("assert_fp64_gpu_allowed", src)

        with self.assertRaises(ValueError):
            build_campaign_worker_source(REPO_ROOT, phase="invalid_phase")

    @unittest.skipUnless(shutil.which("node") and resolve_default_kernel_wasm(), "node / kernel.wasm required")
    def test_local_verification_accepts_tiny_certificate_in_nanoda(self) -> None:
        sys_obj = _tiny_loop()
        cert = find_certificate_fast(sys_obj, backend="stdlib")
        rec = verify_proposed_certificate_locally(
            sys_obj,
            cert,
            "tiny_gpu2_test",
            run_split=True,
            run_lean=False,
        )
        self.assertEqual(rec["kernel_authority"], 0)
        self.assertEqual(len(rec["claim_pin"]), 64)
        self.assertTrue(rec["monolithic_nanoda"]["accepted"])
        self.assertEqual(rec["monolithic_nanoda"]["axioms"], [])
        self.assertTrue(rec["split_nanoda"]["accepted"])
        self.assertTrue(rec["split_nanoda"]["all_zero_axiom"])

        # Tampered certificate must fail closed before kernel export.
        from dataclasses import replace

        bad_cert = replace(cert, main=replace(cert.main, k=cert.main.k + 1))
        with self.assertRaises(ValueError):
            verify_proposed_certificate_locally(sys_obj, bad_cert, "tiny_gpu2_bad", run_split=False, run_lean=False)


if __name__ == "__main__":
    unittest.main()
