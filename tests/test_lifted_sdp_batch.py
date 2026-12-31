"""Positive and negative tests for batched FP64 lifted SDP search and hardware precision locks."""
from __future__ import annotations

import unittest
from fractions import Fraction as F

from control.lifted_certificate import check, explain_check
from control.lifted_sdp import MatrixProgram, solve as solve_stdlib
from control.lifted_sdp_batch import (
    Fp64HardwareViolationError,
    _rank2_frobenius_norm,
    assert_fp64_dtype,
    assert_fp64_gpu_allowed,
    find_certificate_fast,
    solve_batch,
)
from control.lifted_search import SearchFailure
from tests.test_lifted_certificate import toy


def _sample_prog(scale: float = 1.0) -> MatrixProgram:
    prog = MatrixProgram(2)
    e, f = prog.vector([1.0, 0.0]), prog.vector([0.0, 1.0])
    prog.target = [(1.0 * scale, e, e), (3.0 * scale, f, f)]
    prog.add_fact([(-1.0, e, e), (1.0, f, f)], inequality=True)
    return prog


class TestFp64Guards(unittest.TestCase):
    def test_fp64_allowlisted_gpus_pass(self) -> None:
        for ok_gpu in (
            "NVIDIA H100 80GB HBM3",
            "NVIDIA A100-SXM4-40GB",
            "NVIDIA A100-SXM4-80GB",
            "Tesla A100-PCIE-40GB",
        ):
            assert_fp64_gpu_allowed(ok_gpu)

    def test_fp64_banned_gpus_rejected_fail_closed(self) -> None:
        for bad_gpu in (
            "",
            "Tesla T4",
            "NVIDIA L4",
            "NVIDIA RTX PRO 6000",
            "NVIDIA GeForce RTX 5090 Laptop GPU",
            "Colab G4",
            "Colab G4 (A100-emulated)",
            "TPU v6e-1",
            "Tesla V100-SXM2-16GB",
            "Unknown GPU Model",
        ):
            with self.assertRaises(Fp64HardwareViolationError, msg=bad_gpu):
                assert_fp64_gpu_allowed(bad_gpu)

    def test_fp64_dtype_allowlist_passes(self) -> None:
        for ok_dt in ("float64", "torch.float64", "fp64", "double"):
            assert_fp64_dtype(ok_dt)

    def test_fp64_dtype_banned_rejected(self) -> None:
        for bad_dt in ("float32", "torch.float32", "bfloat16", "float16", "tf32", ""):
            with self.assertRaises(Fp64HardwareViolationError, msg=bad_dt):
                assert_fp64_dtype(bad_dt)


class TestBatchedSolverStdlib(unittest.TestCase):
    def test_rank2_frobenius_norm_matches_dense_matrix(self) -> None:
        prog = MatrixProgram(4)
        v0 = prog.vector([1.2, -0.5, 0.3, 2.0])
        v1 = prog.vector([-0.7, 1.5, -1.1, 0.4])
        v2 = prog.vector([0.2, 0.9, 1.8, -0.6])
        for terms in (
            [(2.5, v0, v0)],
            [(-1.3, v0, v1)],
            [(1.0, v0, v1), (-0.75, v1, v2), (0.4, v2, v2)],
        ):
            dense = prog.matrix(terms)
            expected = sum(x * x for r in dense for x in r) ** 0.5
            got = _rank2_frobenius_norm(prog.vectors, terms)
            self.assertAlmostEqual(got, expected, places=12)

    def test_solve_batch_stdlib_matches_scalar_solve(self) -> None:
        progs = [_sample_prog(1.0), _sample_prog(2.5), _sample_prog(0.5)]
        batch = solve_batch(progs, backend="stdlib")
        for p, b_sol in zip(progs, batch):
            s_sol = solve_stdlib(p)
            self.assertAlmostEqual(b_sol.t, s_sol.t, places=10)
            self.assertEqual(b_sol.status, s_sol.status)

    def test_invalid_backend_rejected(self) -> None:
        with self.assertRaises(ValueError):
            solve_batch([_sample_prog()], backend="fp16-magic")

    def test_find_certificate_fast_produces_exact_checked_cert(self) -> None:
        sys_ok = toy(eps=64, error=F(1, 8), idle=True)
        cert = find_certificate_fast(sys_ok, backend="stdlib")
        self.assertEqual(explain_check(sys_ok, cert), [])
        self.assertTrue(check(sys_ok, cert))

    def test_find_certificate_fast_rejects_false_claim(self) -> None:
        with self.assertRaises(SearchFailure):
            find_certificate_fast(toy(growth=F(9)), backend="stdlib")
        with self.assertRaises(SearchFailure):
            find_certificate_fast(toy(error=F(1, 8), eps=0), backend="stdlib")

    def test_cert_serialization_roundtrip_exact(self) -> None:
        from campaigns.gpu2_controller_sweep import (
            deserialize_certificate,
            deserialize_system,
            serialize_certificate,
            serialize_system,
        )

        sys_ok = toy(eps=64, error=F(1, 8), idle=True)
        cert = find_certificate_fast(sys_ok, backend="stdlib")
        sys2 = deserialize_system(serialize_system(sys_ok))
        cert2 = deserialize_certificate(serialize_certificate(cert))
        self.assertEqual(sys2, sys_ok)
        self.assertEqual(cert2, cert)
        self.assertTrue(check(sys2, cert2))


if __name__ == "__main__":
    unittest.main()
