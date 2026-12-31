"""Unit tests for pure-stdlib CUDA PTX 8.0 strict-FP64 SDP engine and warm-start MLP training."""
from __future__ import annotations

import ast
import fcntl
import math
import os
import unittest
from fractions import Fraction as F
from pathlib import Path

from control.lifted_harder import (
    fit_best_linear_controller,
    load_plant_bundle,
    plant_step_float,
    train_warmstart_mlp_controller,
)
from control.lifted_sdp import MatrixProgram, solve as solve_stdlib
from control.lifted_sdp_cuda import (
    CudaFp64GuardError,
    KERNEL_AUTHORITY,
    LocalCudaPtxSdpEngine,
    PTX_LIFTED_SDP_F64_SOURCE,
    assert_cuda_parity_within_tol,
    assert_local_gpu_receipt_valid,
    assert_strict_fp64_ptx_source,
    is_local_cuda_available,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCudaFp64Guards(unittest.TestCase):
    def test_kernel_authority_is_zero_and_pure_stdlib_top_level(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        tree = ast.parse((REPO_ROOT / "control" / "lifted_sdp_cuda.py").read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for banned in ("torch", "numpy", "scipy", "jax", "cupy", "numba"):
            self.assertNotIn(banned, top_imports)

    def test_strict_fp64_ptx_passes(self) -> None:
        assert_strict_fp64_ptx_source(PTX_LIFTED_SDP_F64_SOURCE)
        assert_strict_fp64_ptx_source(".version 8.0\nfma.rn.f64 %fd0, %fd1, %fd2, %fd3;\n")

    def test_forbidden_lower_precision_ptx_rejected(self) -> None:
        for bad_op in ("fma.rn.f32", "add.f16", "mul.bf16", "cvt.rna.tf32", "mma.sync.aligned"):
            with self.assertRaises(CudaFp64GuardError):
                assert_strict_fp64_ptx_source(f".version 8.0\nfma.rn.f64 %fd0,%fd1,%fd2,%fd3;\n{bad_op} %r0;\n")
        with self.assertRaises(CudaFp64GuardError):
            assert_strict_fp64_ptx_source("   ")

    def test_ptx_without_fma_f64_rejected(self) -> None:
        with self.assertRaises(CudaFp64GuardError):
            assert_strict_fp64_ptx_source(".version 8.0\n.target sm_80\nadd.u32 %r0, %r1, %r2;\n")

    def test_parity_within_tol_passes(self) -> None:
        rel = assert_cuda_parity_within_tol(0.123456, 0.123450, max_rel_err=1e-4)
        self.assertLessEqual(rel, 1e-4)
        rel2 = assert_cuda_parity_within_tol(100.005, 100.0, max_rel_err=1e-4)
        self.assertLessEqual(rel2, 1e-4)

    def test_parity_out_of_tol_rejected(self) -> None:
        with self.assertRaises(CudaFp64GuardError):
            assert_cuda_parity_within_tol(0.125, 0.123, max_rel_err=1e-4)
        with self.assertRaises(CudaFp64GuardError):
            assert_cuda_parity_within_tol(float("nan"), 0.1, max_rel_err=1e-4)
        with self.assertRaises(CudaFp64GuardError):
            assert_cuda_parity_within_tol(0.1, float("inf"), max_rel_err=1e-4)

    def test_valid_local_receipt_passes(self) -> None:
        rec = {
            "schema": "physproof-gpu2-local-rtx5090-receipt/v1",
            "kernel_authority": 0,
            "compute_units": 0.0,
            "epistemic_label": "computed_not_proved",
            "verified_certificate_count": 12,
            "pairwise_comparison_count": 5,
            "notes": "Local RTX 5090 strict FP64 PTX run; zero cloud spend.",
        }
        assert_local_gpu_receipt_valid(rec)

    def test_nonzero_cu_or_missing_counts_receipt_rejected(self) -> None:
        base = {
            "kernel_authority": 0,
            "compute_units": 0.0,
            "epistemic_label": "computed_not_proved",
            "verified_certificate_count": 4,
            "pairwise_comparison_count": 2,
        }
        bad_cu = dict(base, compute_units=0.5)
        with self.assertRaises(CudaFp64GuardError):
            assert_local_gpu_receipt_valid(bad_cu)
        bad_auth = dict(base, kernel_authority=1)
        with self.assertRaises(CudaFp64GuardError):
            assert_local_gpu_receipt_valid(bad_auth)
        bad_ep = dict(base, epistemic_label="proved")
        with self.assertRaises(CudaFp64GuardError):
            assert_local_gpu_receipt_valid(bad_ep)
        bad_comp = dict(base)
        del bad_comp["pairwise_comparison_count"]
        with self.assertRaises(CudaFp64GuardError):
            assert_local_gpu_receipt_valid(bad_comp)
        bad_cert = dict(base, verified_certificate_count=-1)
        with self.assertRaises(CudaFp64GuardError):
            assert_local_gpu_receipt_valid(bad_cert)

    def test_committed_local_rtx5090_receipts_validate_zero_cu_and_zero_pii(self) -> None:
        import json

        for rel in (
            "docs/research/2026-12-31_gpu2_local_rtx5090_pilot_receipt.json",
            "docs/research/2026-12-31_gpu2_local_rtx5090_campaign_receipt.json",
            "docs/research/2026-12-31_gpu2_local_rtx5090_linear_control_receipt.json",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing committed receipt {rel}")
            rec = json.loads(p.read_text(encoding="utf-8"))
            assert_local_gpu_receipt_valid(rec)


class TestWarmStartMlp(unittest.TestCase):
    def test_warmstart_mlp_equilibrium_and_width(self) -> None:
        b = load_plant_bundle("cartpole4d")
        sf = plant_step_float("cartpole4d", b["params"])
        pf = [[float(v) for v in r] for r in b["p"]]
        u_cl = [float(u) for u in b["u_clamps"]]
        lin = fit_best_linear_controller(sf, b["n"], b["m"], pf, float(b["c"]), u_cl, quantize_q411=False)
        w1, b1, w2, b2 = train_warmstart_mlp_controller(
            [sf], pf, float(b["c"]), lin["k_float"], hidden=16, u_clamps=u_cl, seed=7, steps=20, batch=32
        )
        self.assertEqual(len(w1), 16)
        self.assertEqual(b1, [0] * 16)
        self.assertEqual(len(w2), 1)
        self.assertEqual(len(w2[0]), 16)
        self.assertEqual(b2, [0])


class TestLocalCudaPtxHardware(unittest.TestCase):
    @unittest.skipUnless(is_local_cuda_available(), "local NVIDIA CUDA driver required")
    def test_tiny_sdp_parity_against_stdlib(self) -> None:
        lock_env = os.environ.get("PHYSPROOF_LOCAL_GPU_LOCK", "").strip()
        lock_path = Path(lock_env) if lock_env else None
        lock_fd = None
        if lock_path is not None and lock_path.exists():
            lock_fd = lock_path.open("r+")
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_fd.close()
                self.skipTest("local GPU lock currently held by sibling job")
        try:
            prog = MatrixProgram(3)
            e0 = prog.vector([1.0, 0.0, 0.0])
            e1 = prog.vector([0.0, 1.0, 0.0])
            e2 = prog.vector([0.0, 0.0, 1.0])
            v1 = prog.vector([1.0, 0.5, -0.25])
            prog.target = [(2.0, e0, e0), (3.0, e1, e1), (1.5, e2, e2), (0.4, e0, e1)]
            prog.add_fact([(1.0, v1, v1)], inequality=True)
            prog.add_fact([(1.0, e0, e2)], inequality=False)
            s_ref = solve_stdlib(prog, iterations=60)
            with LocalCudaPtxSdpEngine() as eng:
                s_gpu = eng.solve(prog, iterations=60)
            rel = assert_cuda_parity_within_tol(s_gpu.t, s_ref.t, max_rel_err=1e-4)
            self.assertLess(rel, 1e-6)
            self.assertTrue(math.isfinite(s_gpu.t))
        finally:
            if lock_fd is not None:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                lock_fd.close()


if __name__ == "__main__":
    unittest.main()
