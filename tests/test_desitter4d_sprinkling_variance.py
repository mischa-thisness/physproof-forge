"""Unit & FakeColab tests for GPU-5 4D de Sitter single-set variance & smearing engine."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from campaigns import desitter4d_sprinkling_variance as gpu5
from campaigns.fleet_arbiter import SlotPoolState
from campaigns.r6_gpu_queue import R6JobSpec, R6PilotRequiredError
from tests.fake_colab import FakeColab
from tests.import_scan import third_party_imports

REPO_ROOT = Path(__file__).resolve().parent.parent


def _healthy_slots() -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=5500.0),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2500.0),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2500.0),
    )


def _valid_pilot_payload() -> dict:
    return {
        "schema": gpu5.SCHEMA_GPU5_RESULT,
        "mode": "pilot",
        "kernel_authority": 0,
        "epistemic_label": gpu5.GPU5_EPISTEMIC_BANNER,
        "machine_type": "h100",
        "pilot_checks_passed": 5,
        "pilot_checks_total": 5,
        "oracle_crosscheck": {
            "passed": True,
            "max_int_diff": 0,
            "max_rel_fp64_diff": 1e-15,
        },
        "filter_equivalence_check": {
            "passed": True,
            "unsmeared_int_diff": 0,
            "cut500_int_diff": 0,
            "rel_diff_eps_0p1": 0.0,
        },
        "chain6_calibration": {
            "max_abs_z_layers": 1.4,
            "max_abs_z_unsmeared": 1.8,
            "max_abs_z_smeared": 1.5,
            "rel_err_smeared_anchor": 0.04,
        },
        "throughput_benchmark": {
            "n1e6_realizations_completed": 6,
            "projected_production_cu": 28.5,
        },
        "nonfinite_count": 0,
        "estimated_pilot_cu": 1.8,
    }


class TestDeSitter4DGeometryAndCalibration(unittest.TestCase):
    """Verify exact 4D de Sitter geometry, CDF inversion, CHAIN-6 means, and f_4 identity."""

    def test_pure_stdlib_zero_third_party_imports(self) -> None:
        mod_path = REPO_ROOT / "campaigns" / "desitter4d_sprinkling_variance.py"
        third_party = third_party_imports(mod_path, own=("campaigns", "guards", "forge"))
        self.assertEqual(third_party, set(), f"Unexpected third-party imports: {third_party}")

    def test_diamond_volume_matches_antiderivative_cdf(self) -> None:
        v_exact = gpu5.desitter4_upright_volume(H=1.0, p0=-2.0, x0=-1.0)
        # sigma = 1/8 = 0.125 -> (4*pi/3) * (ln(9/8) - 1/9)
        expected = (4.0 * math.pi / 3.0) * (math.log(9.0 / 8.0) - 1.0 / 9.0)
        self.assertAlmostEqual(v_exact, expected, places=14)

        tm = -1.5
        v_lo = (4.0 * math.pi / 3.0) * (
            gpu5.desitter4_time_cdf_antideriv(tm, -2.0) - gpu5.desitter4_time_cdf_antideriv(-2.0, -2.0)
        )
        v_hi = (4.0 * math.pi / 3.0) * (
            gpu5.desitter4_time_cdf_antideriv(tm, -1.0) - gpu5.desitter4_time_cdf_antideriv(-1.0, -1.0)
        )
        self.assertLess(abs((v_lo + v_hi) - v_exact) / v_exact, 1e-12)

        # Invert CDF across quantiles and verify monotonicity and strict bounds (-2, -1)
        ts = [gpu5.invert_desitter4_time_cdf(u) for u in (0.01, 0.1, 0.3659, 0.5, 0.9, 0.99)]
        for a, b in zip(ts, ts[1:]):
            self.assertLess(a, b)
        self.assertTrue(all(-2.0 < t < -1.0 for t in ts))

    def test_interior_cylinder_strictly_contained_with_positive_volume(self) -> None:
        v_d = gpu5.desitter4_upright_volume()
        v_k = gpu5.desitter4_interior_cylinder_volume()
        self.assertGreater(v_k, 0.0)
        self.assertLess(v_k, v_d)
        with self.assertRaises(ValueError):
            gpu5.desitter4_interior_cylinder_volume(radius=0.30)  # violates boundary containment

    def test_exact_chain6_calibration_means_reproduced_to_3dp(self) -> None:
        for rho, target_3dp in gpu5.CHAIN6_CALIBRATION_TARGETS_3DP.items():
            val = gpu5.exact_expected_bd4_const_one(rho, order=48)
            self.assertAlmostEqual(round(val, 3), target_3dp, places=3)

    def test_f4_smear_weight_unsmeared_and_exact_poisson_expectation(self) -> None:
        # Unsmeared limit eps == 1.0 gives exact (1, -9, 16, -8, 0, ...)
        self.assertEqual([gpu5.f4_smear_weight(n, 1.0) for n in range(6)], [1.0, -9.0, 16.0, -8.0, 0.0, 0.0])

        # Exact identity: E_{n ~ Poisson(lam)}[f_4(n, eps)] == layerKernel(eps * lam)
        for eps, lam in ((1.0, 2.5), (0.3, 12.0), (0.02, 125.0), (1e-3, 1800.0)):
            xi = eps * lam
            exact = (1.0 - 9.0 * xi + 8.0 * xi * xi - (4.0 / 3.0) * xi ** 3) * math.exp(-xi)
            lo = max(0, int(lam - 12.0 * math.sqrt(lam) - 30))
            hi = int(lam + 12.0 * math.sqrt(lam) + 30)
            log_lam = math.log(lam)
            acc = 0.0
            for n in range(lo, hi + 1):
                p = math.exp(n * log_lam - lam - math.lgamma(n + 1))
                acc += p * gpu5.f4_smear_weight(n, eps)
            self.assertLess(abs(acc - exact), 1e-11, f"Mismatch at eps={eps}, lam={lam}")


class TestBitParallelCounterAndScalingAnalysis(unittest.TestCase):
    """Verify bit-parallel counter against O(N^3) brute force and OLS power-law fitting."""

    def test_bitparallel_stdlib_matches_naive_cubic_counter_bit_for_bit(self) -> None:
        rng = random.Random(12345)
        pts = gpu5.sample_desitter4_poisson_sprinkling(5e3, rng, fixed_n=90)
        # Ensure all sampled points lie strictly inside openInterval((-2, 0), (-1, 0))
        for t, x, y, z in pts:
            r = math.sqrt(x * x + y * y + z * z)
            self.assertLess(r, t - (-2.0))
            self.assertLess(r, (-1.0) - t)

        bp = gpu5.bitparallel_count_intervals_stdlib(pts)

        # Independent naive O(N^3) reference
        n = len(pts)
        def prec(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
            dt = b[0] - a[0]
            if dt <= 0.0:
                return False
            dx = b[1] - a[1]
            dy = b[2] - a[2]
            dz = b[3] - a[3]
            return dt * dt > dx * dx + dy * dy + dz * dz

        ref_out = [0] * n
        ref_all: dict[int, int] = {}
        ref_k: dict[int, int] = {}
        in_k = [gpu5.is_in_interior_cylinder(p) for p in pts]
        for i in range(n):
            for j in range(i + 1, n):
                if prec(pts[i], pts[j]):
                    ref_out[i] += 1
                    c = sum(1 for k in range(i + 1, j) if prec(pts[i], pts[k]) and prec(pts[k], pts[j]))
                    ref_all[c] = ref_all.get(c, 0) + 1
                    if in_k[j]:
                        ref_k[c] = ref_k.get(c, 0) + 1

        self.assertEqual(bp["out_degrees"], ref_out)
        self.assertEqual(bp["hist_all"], ref_all)
        self.assertEqual(bp["hist_interior"], ref_k)

    def test_summarize_samples_and_2d_power_law_fitter_exact_recovery(self) -> None:
        # Synthetic power law SD(rho, eps) = 2.5 * rho^(0.75) * eps^(1.25) -> alpha_c = 0.60
        pts = []
        for rho in (1e4, 1e5, 1e6, 1e7):
            for eps in (1.0, 0.1, 0.01, 0.001):
                sd = 2.5 * (rho ** 0.75) * (eps ** 1.25)
                pts.append((rho, eps, sd))
        fit = gpu5.fit_power_law_2d(pts)
        self.assertAlmostEqual(fit["prefactor_A"], 2.5, places=10)
        self.assertAlmostEqual(fit["gamma_rho"], 0.75, places=10)
        self.assertAlmostEqual(fit["beta_eps"], 1.25, places=10)
        self.assertAlmostEqual(fit["alpha_critical"], 0.60, places=10)
        self.assertAlmostEqual(fit["r2"], 1.0, places=10)
        self.assertEqual(fit["epistemic_label"], "computed, not proved")

        s = gpu5.summarize_samples([-5.0, -6.0, -7.0, -5.5, -6.5], exact_mean=-6.0, continuum_limit=-6.0)
        self.assertAlmostEqual(s["sample_mean"], -6.0, places=12)
        self.assertAlmostEqual(s["median"], -6.0, places=12)
        self.assertEqual(s["sign_accuracy"], 1.0)
        self.assertEqual(s["epistemic_label"], "computed, not proved")

    def test_emitted_remote_worker_script_parses_cleanly_and_is_zero_pii(self) -> None:
        src = gpu5.render_gpu5_remote_worker_script(
            mode="pilot",
            plan=gpu5.default_pilot_plan()[:2],
            seed=20261230,
        )
        ast.parse(src)
        self.assertIn("computed, not proved", src)
        self.assertIn("count_bitparallel_pairs_kernel", src)
        self.assertIn("__popcll", src)
        self.assertEqual(gpu5.find_pii_or_local_paths(src), [])


class TestGpu5FailClosedGuardsAndFakeColabQueue(unittest.TestCase):
    """Positive & negative guard tests (paired with guard_mutation.py mutants) + FakeColab E2E."""

    def test_positive_valid_gpu5_pilot_job_spec_and_go_verdict_accepted(self) -> None:
        job = gpu5.build_gpu5_job_spec(
            mode="pilot",
            script_path=Path("worker.py"),
            commit="9f29de5",
            seed=20261230,
            estimated_cu_per_session=5.0,
            ttl_minutes=30,
        )
        self.assertEqual(gpu5.validate_gpu5_job_spec(job), [])
        verdict, failures = gpu5.evaluate_pilot_go_stop(_valid_pilot_payload())
        self.assertEqual(verdict, "GO")
        self.assertEqual(failures, [])

    def test_negative_gpu5_job_spec_rejects_fp32_bad_sku_overcap_and_wrong_label(self) -> None:
        base = gpu5.build_gpu5_job_spec(
            mode="pilot",
            script_path=Path("worker.py"),
            commit="9f29de5",
            estimated_cu_per_session=5.0,
        )
        # 1. FP32 rejected (must be strict fp64)
        bad_prec = R6JobSpec(**{**base.__dict__, "precision": "fp32"})
        self.assertTrue(any("gpu5_requires_fp64" in e for e in gpu5.validate_gpu5_job_spec(bad_prec)))
        with self.assertRaises(gpu5.Gpu5ConfigError):
            gpu5.assert_valid_gpu5_job_spec(bad_prec)

        # 2. Non-H100/A100 SKU (G4 / L4 / T4) rejected
        bad_sku = R6JobSpec(**{**base.__dict__, "preferred_skus": ("g4",)})
        self.assertTrue(any("gpu5_forbidden_sku" in e for e in gpu5.validate_gpu5_job_spec(bad_sku)))

        # 3. Pilot over 10 CU rejected
        bad_cu = R6JobSpec(**{**base.__dict__, "estimated_cu_per_session": 12.0})
        self.assertTrue(any("gpu5_pilot_cu_cap_exceeded" in e for e in gpu5.validate_gpu5_job_spec(bad_cu)))

        # 4. Wrong epistemic label rejected
        bad_lbl = R6JobSpec(**{**base.__dict__, "epistemic_label": "proved"})
        self.assertTrue(
            any("gpu5_invalid_epistemic_label" in e for e in gpu5.validate_gpu5_job_spec(bad_lbl))
        )

    def test_negative_pilot_go_stop_rejects_oracle_mismatch_calibration_breach_and_bad_gpu(self) -> None:
        # 1. Non-zero oracle integer discrepancy -> STOP
        p1 = _valid_pilot_payload()
        p1["oracle_crosscheck"]["max_int_diff"] = 1
        v1, f1 = gpu5.evaluate_pilot_go_stop(p1)
        self.assertEqual(v1, "STOP")
        self.assertTrue(any("oracle_int_diff_nonzero" in e for e in f1))

        # 2. Calibration z-score > 3.5 -> STOP
        p2 = _valid_pilot_payload()
        p2["chain6_calibration"]["max_abs_z_layers"] = 4.2
        v2, f2 = gpu5.evaluate_pilot_go_stop(p2)
        self.assertEqual(v2, "STOP")
        self.assertTrue(any("layer_calibration_z_exceeded" in e for e in f2))

        # 3. Non-A100/H100 GPU -> STOP
        p3 = _valid_pilot_payload()
        p3["machine_type"] = "l4"
        v3, f3 = gpu5.evaluate_pilot_go_stop(p3)
        self.assertEqual(v3, "STOP")
        self.assertTrue(any("fp64_machine_lock_breach" in e for e in f3))

        # 4. Pilot CU > 10.0 -> STOP
        p4 = _valid_pilot_payload()
        p4["estimated_pilot_cu"] = 10.5
        v4, f4 = gpu5.evaluate_pilot_go_stop(p4)
        self.assertEqual(v4, "STOP")
        self.assertTrue(any("pilot_cu_exceeded" in e for e in f4))

        # 5. Missing "computed, not proved" epistemic label -> STOP
        p5 = _valid_pilot_payload()
        p5["epistemic_label"] = "proved"
        v5, f5 = gpu5.evaluate_pilot_go_stop(p5)
        self.assertEqual(v5, "STOP")
        self.assertTrue(any("missing_computed_not_proved_label" in e for e in f5))

    def test_fakecolab_e2e_pilot_blocks_production_until_go_then_succeeds(self) -> None:
        cloud = FakeColab()
        pilot_doc = {**_valid_pilot_payload(), "verdict": "GO", "pilot_go": True}
        prod_doc = {**_valid_pilot_payload(), "mode": "production", "verdict": "COMPLETED"}

        def on_exec(slot, args, stdin):
            if "pilot" in " ".join(args):
                return 0, f"__R6_RESULT_JSON__:{json.dumps(pilot_doc)}\n"
            return 0, f"__R6_RESULT_JSON__:{json.dumps(prod_doc)}\n"

        cloud.on_exec = on_exec
        cloud.on_transfer = lambda slot, args: (1, "none")

        with tempfile.TemporaryDirectory(prefix="gpu5-test-") as td:
            st_dir = Path(td) / "state"
            rc_dir = Path(td) / "receipts"

            # Production before pilot MUST fail closed via R6GpuQueue pilot gate!
            with self.assertRaises(R6PilotRequiredError):
                gpu5.run_gpu5_via_queue(
                    mode="production",
                    state_dir=st_dir,
                    receipts_out_dir=rc_dir,
                    runner=cloud.run,
                    slots=_healthy_slots(),
                    live_telemetry=False,
                    allow_test_ledger=True,
                    balance_reader=lambda s: 5500.0,
                )

            # Pilot runs on U1 H100, tears down cleanly, exports zero-PII V3 receipt!
            p_recs = gpu5.run_gpu5_via_queue(
                mode="pilot",
                state_dir=st_dir,
                receipts_out_dir=rc_dir,
                runner=cloud.run,
                slots=_healthy_slots(),
                live_telemetry=False,
                allow_test_ledger=True,
                balance_reader=lambda s: 5500.0,
            )
            self.assertEqual(len(p_recs), 1)
            self.assertEqual(p_recs[0].verdict, "GO")
            self.assertEqual(p_recs[0].compute_pool, "U1")
            self.assertEqual(p_recs[0].machine_type, "h100")
            self.assertEqual(p_recs[0].pilot_metric_name, "pilot_checks_passed")
            self.assertEqual(p_recs[0].pilot_prereg_commit, gpu5.GPU5_PREREG_COMMIT)
            self.assertTrue(p_recs[0].balance_checked)
            self.assertEqual(cloud.running(), [])
            self.assertTrue((rc_dir / "gpu-5-pilot-s000.json").is_file())

            # Production now unblocked and completes cleanly!
            prod_recs = gpu5.run_gpu5_via_queue(
                mode="production",
                state_dir=st_dir,
                receipts_out_dir=rc_dir,
                runner=cloud.run,
                slots=_healthy_slots(),
                live_telemetry=False,
                allow_test_ledger=True,
                balance_reader=lambda s: 5500.0,
            )
            self.assertEqual(len(prod_recs), 1)
            self.assertEqual(prod_recs[0].verdict, "COMPLETED")
            self.assertEqual(cloud.running(), [])


if __name__ == "__main__":
    unittest.main()
