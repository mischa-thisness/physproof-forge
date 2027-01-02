"""Unit tests for Round 9 RING (RING-BEFORE): pre-merger inspiral, remnant fits, Trap 6, checkpoints & benchmark.

Designed to pass under BOTH bare Python standard library (`python3 -m unittest`) and when NumPy
is installed, without touching any local GPU card or requiring optional third-party packages.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from campaigns.r9_ring.benchmark_gpu import (
    compute_stage_cu_projections,
    run_benchmark,
    run_short_checkpoint_resume_test,
)
from campaigns.r9_ring.inspiral import (
    A_before,
    A_pred,
    CalibrationPrior,
    InspiralParams,
    M_f_pred,
    PRECISION_MODE_FP64,
    PRECISION_MODE_HYBRID,
    PRECISION_MODE_PURE_FP32,
    PreMergerSamplerConfig,
    PreMergerWindowError,
    RingWatchEmitter,
    SKY_MODE_FIXED_CATALOG,
    SKY_MODE_FREE_PREMERGER,
    TRAP6_DELTA_LNL_THRESHOLD,
    WATCH_MAX_LINE,
    chi_f_pred,
    compute_growth_ratio_g,
    compute_premerger_residuals,
    compute_safe_premerger_window_bounds,
    detector_antenna_and_delay,
    evaluate_detector_premerger_waveform,
    format_watch_line,
    optional_dependencies_status,
    parse_watch_line,
    plant_premerger_signal,
    premerger_log_likelihood,
    remnant_predict,
    run_checkpointed_premerger_sampler,
    validate_and_slice_premerger_window,
    verify_fp32_vs_fp64_likelihood,
)
from guards.pple_receipt import assert_zero_pii


class TestLazyImportsAndZeroDepCore(unittest.TestCase):
    """Ensure third-party packages are strictly lazy/optional and never eagerly imported."""

    def test_top_level_import_does_not_load_third_party_packages(self) -> None:
        code = (
            "import sys; "
            "import campaigns.r9_ring.inspiral; "
            "import campaigns.r9_ring.benchmark_gpu; "
            "loaded = [m for m in ('numpy','scipy','jax','gwsurrogate','jaxNRSur','flowMC','numpyro','blackjax') if m in sys.modules]; "
            "print(loaded)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        self.assertEqual(proc.stdout.strip(), "[]")

    def test_optional_dependencies_status_returns_bool_map(self) -> None:
        status = optional_dependencies_status()
        self.assertIn("numpy", status)
        self.assertIn("jax", status)
        self.assertIn("gwsurrogate", status)
        self.assertIn("jaxNRSur", status)
        self.assertNotIn("surfinBH", status)
        self.assertNotIn("jimgw", status)
        self.assertTrue(all(isinstance(v, bool) for v in status.values()))

    def test_production_modules_exclude_transitive_copyleft_packages(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        excluded = ("surfinBH", "jimgw", "lalsuite", "pycbc", "ripplegw")
        for rel in ("campaigns/r9_ring/inspiral.py", "campaigns/r9_ring/benchmark_gpu.py"):
            src = (repo_root / rel).read_text(encoding="utf-8")
            for pkg in excluded:
                self.assertNotIn(pkg.lower(), src.lower(), f"{rel} must not reference excluded package {pkg}")


class TestStrictPreMergerWindowing(unittest.TestCase):
    """Enforce `t_start >= t_model_start`, zero fill-in, and zero post-cut sample leaks."""

    def test_valid_auto_start_clamps_to_model_start_and_cut(self) -> None:
        # Data runs from -1.0 s to +0.5 s; model starts at -0.20 s; cut at -0.02 s
        times = [-1.0 + i * 0.002 for i in range(751)]
        data = [math.sin(20.0 * t) * 1e-21 for t in times]
        win = validate_and_slice_premerger_window(
            times,
            data,
            t_model_start_s=-0.20,
            t_cut_s=-0.02,
            t_start_s=None,
            detector="H1",
        )
        self.assertGreaterEqual(win.t_start_s, -0.20 - 1e-12)
        self.assertLessEqual(win.times_s[-1], -0.02 + 1e-12)
        self.assertGreaterEqual(win.n_samples, 80)

    def test_rejects_requested_start_before_model_start_fill_in(self) -> None:
        times = [-0.5 + i * 0.002 for i in range(300)]
        data = [0.0] * len(times)
        with self.assertRaisesRegex(PreMergerWindowError, "premerger_window_before_model_start"):
            validate_and_slice_premerger_window(
                times,
                data,
                t_model_start_s=-0.20,
                t_cut_s=-0.01,
                t_start_s=-0.30,  # Forbidden fill-in / zero-padding region!
            )

    def test_rejects_presliced_post_cut_sample_leak(self) -> None:
        times = [-0.15 + i * 0.002 for i in range(80)]  # extends to +0.008 s > t_cut=-0.01
        data = [1e-21] * len(times)
        with self.assertRaisesRegex(PreMergerWindowError, "post_cut_sample_leak"):
            validate_and_slice_premerger_window(
                times,
                data,
                t_model_start_s=-0.20,
                t_cut_s=-0.01,
                reject_post_cut_in_presliced=True,
            )

    def test_waveform_evaluator_rejects_fill_in_and_post_cut_leak(self) -> None:
        p = InspiralParams(m1_det=35.0, m2_det=30.0, t_c_geo=1126259462.423)
        _fp, _fx, dt_h1 = detector_antenna_and_delay("H1", p.ra, p.dec, p.psi, p.t_c_geo)
        t_cut_h1 = p.t_c_geo + dt_h1 - 0.01
        t_model_start_h1 = p.t_model_start_geo() + dt_h1

        # Negative test 1: timestamp before t_model_start_h1
        bad_early = [t_model_start_h1 - 0.05 + i * 0.002 for i in range(32)]
        with self.assertRaisesRegex(PreMergerWindowError, "premerger_window_before_model_start"):
            evaluate_detector_premerger_waveform(bad_early, p, "H1", t_cut_det_s=t_cut_h1)

        # Negative test 2: timestamp after t_cut_h1
        bad_late = [t_cut_h1 - 0.05 + i * 0.002 for i in range(40)]  # last sample > t_cut_h1
        with self.assertRaisesRegex(PreMergerWindowError, "post_cut_sample_leak"):
            evaluate_detector_premerger_waveform(bad_late, p, "H1", t_cut_det_s=t_cut_h1)

        # Positive test: strictly inside [t_model_start_h1, t_cut_h1]
        good_times = [t_cut_h1 - 0.10 + i * 0.002 for i in range(51)]
        wf = evaluate_detector_premerger_waveform(good_times, p, "H1", t_cut_det_s=t_cut_h1)
        self.assertEqual(len(wf), len(good_times))
        self.assertTrue(all(math.isfinite(x) for x in wf))
        self.assertGreater(max(abs(x) for x in wf), 1e-23)

    def test_safe_premerger_window_bounds_nrsur_domain_and_gw231123(self) -> None:
        # Heavy GW231123-like system (M_tot_det ~ 333 M_sun): recommends clean 1024 Hz downsampling
        b_heavy = compute_safe_premerger_window_bounds(
            t_peak_s=1384782888.7,
            m_tot_min_prior_msun=180.0,
            m_tot_ref_msun=333.0,
            f_start_hz=15.0,
            max_duration_s=4.0,
        )
        self.assertEqual(b_heavy["recommended_premerger_sample_rate_hz"], 1024.0)
        self.assertGreaterEqual(b_heavy["t_start_s"], b_heavy["nrsur_min_prior_start_s"])
        self.assertLessEqual(b_heavy["duration_s"], 4.0)

        # Low-mass system: NRSur 4300 * M_min_prior floor prevents zero-padding!
        b_low = compute_safe_premerger_window_bounds(
            t_peak_s=1371866035.8,
            m_tot_min_prior_msun=12.0,
            m_tot_ref_msun=15.1,
            f_start_hz=20.0,
            max_duration_s=4.0,
        )
        self.assertEqual(b_low["recommended_premerger_sample_rate_hz"], 4096.0)
        self.assertGreaterEqual(b_low["t_start_s"], b_low["nrsur_min_prior_start_s"])
        self.assertLessEqual(b_low["duration_s"], 0.30)

        # Seismic floor < 15 Hz fails closed
        with self.assertRaises(PreMergerWindowError):
            compute_safe_premerger_window_bounds(
                t_peak_s=1384782888.7,
                m_tot_min_prior_msun=180.0,
                m_tot_ref_msun=333.0,
                f_start_hz=8.0,
            )

        # Pre-merger residual export feeds directly into Trap-1 Schur-complement conditioning
        p = InspiralParams(m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=-0.05)
        bundles, _ = plant_premerger_signal(
            p, detectors=("H1", "L1"), sample_rate_hz=512.0, window_duration_s=0.12,
            seed=404, inject_noise=False, prefer_numpy=False,
        )
        resids = compute_premerger_residuals(p, bundles)
        self.assertEqual(set(resids), {"H1", "L1"})
        for det_r in resids.values():
            self.assertLess(max(abs(v) for v in det_r), 1e-34)


class TestRemnantFitsAndAreaGrowth(unittest.TestCase):
    """Verify UIB2016 (`arXiv:1611.00332`) and HBR2016 (`arXiv:1605.01938`) NR fits and Kerr area law."""

    def test_equal_mass_spinless_nr_benchmark(self) -> None:
        pred = remnant_predict(30.0, 30.0, 0.0, 0.0, backend="uib2016")
        mf_ratio = pred.m_final / 60.0
        self.assertAlmostEqual(mf_ratio, 0.9516, delta=5e-4)
        self.assertAlmostEqual(pred.chi_final, 0.6864, delta=5e-4)
        self.assertIsNotNone(pred.cross_check_hbr2016_chi_f)
        self.assertAlmostEqual(pred.cross_check_hbr2016_chi_f, 0.68646, delta=2e-4)
        self.assertLess(pred.cross_check_delta_chi_f, 5e-4)
        self.assertAlmostEqual(M_f_pred(30.0, 30.0, 0.0, 0.0, backend="uib2016"), pred.m_final, places=10)
        self.assertAlmostEqual(chi_f_pred(30.0, 30.0, 0.0, 0.0, backend="uib2016"), pred.chi_final, places=10)

    def test_bam_nr_table_spot_checks_from_1611_00332(self) -> None:
        # Ground-truth NR rows directly from Table in arXiv:1611.00332 (`FinalStateUIB2016_NewBAMNRCases.tex`)
        nr_rows = [
            (1.00, 0.00, -0.85, 0.0392, 0.5514),
            (1.00, 0.85, -0.85, 0.0491, 0.6854),
            (1.75, 0.85, 0.00, 0.0682, 0.8724),
            (2.00, 0.85, -0.85, 0.0556, 0.8344),
            (3.00, -0.85, 0.00, 0.0201, 0.1562),
            (4.00, -0.85, 0.85, 0.0158, 0.0323),
        ]
        for q, c1, c2, erad_nr, chif_nr in nr_rows:
            pred = remnant_predict(q * 20.0, 20.0, c1, c2, backend="uib2016")
            self.assertAlmostEqual(pred.e_rad_frac, erad_nr, delta=3e-3)
            self.assertAlmostEqual(pred.chi_final, chif_nr, delta=4e-3)

    def test_exchange_symmetry_and_precessing_spin_bounds(self) -> None:
        r_ab = remnant_predict(42.0, 24.0, (0.2, -0.1, 0.5), (-0.1, 0.3, -0.4), backend="uib2016")
        r_ba = remnant_predict(24.0, 42.0, (-0.1, 0.3, -0.4), (0.2, -0.1, 0.5), backend="uib2016")
        self.assertAlmostEqual(r_ab.m_final, r_ba.m_final, places=12)
        self.assertAlmostEqual(r_ab.chi_final, r_ba.chi_final, places=12)
        self.assertLessEqual(r_ab.chi_final, 1.0)
        self.assertLess(r_ab.cross_check_delta_chi_f, 0.03)

        # Super-extremal progenitor spin must fail closed
        with self.assertRaises(ValueError):
            remnant_predict(30.0, 30.0, 1.05, 0.0)

    def test_area_increases_across_nontrivial_mergers_and_growth_ratio_g(self) -> None:
        cases = [
            (30.0, 30.0, 0.0, 0.0),
            (36.0, 29.0, 0.3, -0.2),
            (50.0, 15.0, 0.7, 0.4),
            (40.0, 35.0, -0.8, -0.7),
            (35.0, 25.0, (0.4, 0.2, 0.3), (-0.3, 0.1, -0.2)),
        ]
        for m1, m2, c1, c2 in cases:
            pred = remnant_predict(m1, m2, c1, c2, backend="uib2016")
            ab = A_before(m1, c1, m2, c2, unit="geom")
            ap = A_pred(pred.m_final, pred.chi_final, unit="geom")
            self.assertAlmostEqual(ab, pred.a_before_geom, places=10)
            self.assertAlmostEqual(ap, pred.a_pred_geom, places=10)
            self.assertGreater(ap, ab)
            self.assertAlmostEqual(compute_growth_ratio_g(ab, ap, ap), 1.0, places=12)
            self.assertAlmostEqual(compute_growth_ratio_g(ab, ab, ap), 0.0, places=12)
            self.assertLess(compute_growth_ratio_g(ab, 0.9 * ab, ap), 0.0)


class TestTrap2SkyAndTrap4Calibration(unittest.TestCase):
    """Verify Trap 2 sky-mode switching and Trap 4 time-domain calibration nuisance modeling."""

    def test_calibration_amplitude_and_phase_act_in_time_domain(self) -> None:
        base = InspiralParams(m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=-0.1)
        _fp, _fx, dt_h1 = detector_antenna_and_delay("H1", base.ra, base.dec, base.psi, base.t_c_geo)
        t_cut_h1 = base.t_c_geo + dt_h1 - 0.005
        times = [t_cut_h1 - 0.10 + i * 0.002 for i in range(51)]

        h0 = evaluate_detector_premerger_waveform(times, base, "H1", t_cut_det_s=t_cut_h1)
        amp_shifted = InspiralParams(
            m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=-0.1, cal_shifts={"H1": (0.10, 0.0)}
        )
        h_amp = evaluate_detector_premerger_waveform(times, amp_shifted, "H1", t_cut_det_s=t_cut_h1)
        for a, b in zip(h0, h_amp):
            self.assertAlmostEqual(b, 1.10 * a, places=28)

        # Phase shift of pi flips sign of analytic time-domain waveform cleanly without FFT wrap
        pi_shifted = InspiralParams(
            m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=-0.1, cal_shifts={"H1": (0.0, math.pi)}
        )
        h_pi = evaluate_detector_premerger_waveform(times, pi_shifted, "H1", t_cut_det_s=t_cut_h1)
        for a, b in zip(h0, h_pi):
            self.assertAlmostEqual(b, -a, places=28)

        # Calibration prior validation
        cp = CalibrationPrior(detector="H1", mean_a=0.0, sigma_a=0.06, mean_phi_rad=0.0, sigma_phi_rad=0.05)
        self.assertGreater(cp.log_prior(0.0, 0.0), cp.log_prior(0.12, 0.10))
        with self.assertRaises(ValueError):
            CalibrationPrior(detector="H1", sigma_a=0.0).validate()

    def test_sky_mode_fixed_vs_free_premerger_in_sampler(self) -> None:
        true_p = InspiralParams(m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=0.0)
        bundles, _ = plant_premerger_signal(
            true_p, sample_rate_hz=256.0, window_duration_s=0.15, seed=101, prefer_numpy=False
        )
        cfg_fixed = PreMergerSamplerConfig(
            sky_mode=SKY_MODE_FIXED_CATALOG, n_chains=1, n_steps=20, burn_in=5, seed=11
        )
        res_fixed = run_checkpointed_premerger_sampler(bundles, true_p, cfg_fixed)
        self.assertTrue(res_fixed.sky_shared_with_full_imr_disclosure)
        self.assertNotIn("ra", res_fixed.posterior_samples[0])

        cfg_free = PreMergerSamplerConfig(
            sky_mode=SKY_MODE_FREE_PREMERGER, n_chains=1, n_steps=20, burn_in=5, seed=11
        )
        res_free = run_checkpointed_premerger_sampler(bundles, true_p, cfg_free)
        self.assertFalse(res_free.sky_shared_with_full_imr_disclosure)
        self.assertIn("ra", res_free.posterior_samples[0])
        self.assertIn("dec", res_free.posterior_samples[0])

        with self.assertRaises(ValueError):
            PreMergerSamplerConfig(sky_mode="invalid_sky_mode").validate()


class TestTrap6PrecisionGate(unittest.TestCase):
    """Verify Trap 6 FP32-vs-FP64 check, automatic hybrid fallback, and precision mutant rejection."""

    def test_trap6_20_signals_selects_hybrid_and_passes_under_0_01_pure_stdlib(self) -> None:
        # Pure stdlib path (`prefer_numpy=False`) on LIGO-like colored noise (wf=3e-5)
        res = verify_fp32_vs_fp64_likelihood(
            n_signals=20,
            sample_rate_hz=512.0,
            window_duration_s=0.15,
            white_floor_frac=3.0e-5,
            prefer_numpy=False,
        )
        self.assertEqual(res.n_signals, 20)
        self.assertFalse(res.pure_fp32_ok)
        self.assertTrue(res.hybrid_ok)
        self.assertIsNotNone(res.max_abs_delta_hybrid)
        self.assertLess(res.max_abs_delta_hybrid, TRAP6_DELTA_LNL_THRESHOLD)
        self.assertEqual(res.selected_mode, PRECISION_MODE_HYBRID)
        self.assertTrue(res.gate_ok)

    def test_trap6_20_signals_default_with_numpy_if_installed(self) -> None:
        res = verify_fp32_vs_fp64_likelihood(n_signals=20, prefer_numpy=True)
        self.assertEqual(res.n_signals, 20)
        self.assertFalse(res.pure_fp32_ok)
        self.assertTrue(res.hybrid_ok)
        self.assertLess(res.max_abs_delta_hybrid, TRAP6_DELTA_LNL_THRESHOLD)
        self.assertEqual(res.selected_mode, PRECISION_MODE_HYBRID)
        self.assertTrue(res.gate_ok)

    def test_trap6_well_conditioned_allows_pure_fp32(self) -> None:
        res = verify_fp32_vs_fp64_likelihood(
            n_signals=20,
            sample_rate_hz=256.0,
            window_duration_s=0.15,
            white_floor_frac=1.0e-3,
            prefer_numpy=True,
        )
        self.assertTrue(res.pure_fp32_ok)
        self.assertEqual(res.selected_mode, PRECISION_MODE_PURE_FP32)
        self.assertTrue(res.gate_ok)

    def test_trap6_catches_degraded_precision_mutant_fail_closed(self) -> None:
        # Deliberately degraded 8-bit waveform quantization mutant must FAIL BOTH modes!
        res = verify_fp32_vs_fp64_likelihood(
            n_signals=20,
            sample_rate_hz=512.0,
            window_duration_s=0.15,
            white_floor_frac=3.0e-5,
            degraded_wave_quant_bits=8,
            prefer_numpy=True,
        )
        self.assertFalse(res.pure_fp32_ok)
        self.assertFalse(res.hybrid_ok)
        self.assertFalse(res.gate_ok)
        self.assertEqual(res.selected_mode, PRECISION_MODE_FP64)
        self.assertIsNotNone(res.max_abs_delta_hybrid)
        self.assertGreaterEqual(res.max_abs_delta_hybrid, TRAP6_DELTA_LNL_THRESHOLD)

    def test_trap6_rejects_fewer_than_20_signals_in_strict_mode(self) -> None:
        with self.assertRaises(ValueError):
            verify_fp32_vs_fp64_likelihood(n_signals=5, strict_min_signals=True)


class TestAtomicCheckpointAndResumeContinuity(unittest.TestCase):
    """Verify atomic checkpoint writes, exact `--resume` bit-continuity, and config-hash mismatch fail-closed."""

    def test_atomic_checkpoint_save_and_resume_bit_exact_stdlib(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_r9_ring_ckpt_") as tmp:
            tmp_path = Path(tmp)
            report = run_short_checkpoint_resume_test(
                work_dir=tmp_path,
                split_step=20,
                total_steps=40,
                burn_in=8,
                seed=777,
                prefer_numpy=False,
            )
            self.assertTrue(report["resume_bit_exact"])
            self.assertEqual(report["max_abs_sample_diff"], 0.0)
            self.assertEqual(report["part1_steps_completed"], 20)
            self.assertEqual(report["part2_resumed_from_step"], 20)
            self.assertEqual(report["part2_steps_completed"], 40)
            # Zero leftover atomic temp files
            leftovers = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])
            # Checkpoint JSON itself passes zero-PII scrub
            ckpt_text = (tmp_path / "short_resume_test_ckpt.json").read_text(encoding="utf-8")
            assert_zero_pii(ckpt_text, context="checkpoint_json")

    def test_resume_rejects_mismatched_config_hash(self) -> None:
        true_p = InspiralParams(m1_det=36.0, m2_det=29.0)
        bundles, _ = plant_premerger_signal(
            true_p, sample_rate_hz=256.0, window_duration_s=0.12, seed=202, prefer_numpy=False
        )
        cfg1 = PreMergerSamplerConfig(n_chains=1, n_steps=20, burn_in=5, seed=99)
        cfg2 = PreMergerSamplerConfig(n_chains=1, n_steps=24, burn_in=5, seed=99)  # different config_hash
        with tempfile.TemporaryDirectory(prefix="test_r9_ring_mismatch_") as tmp:
            ckpt = Path(tmp) / "ckpt.json"
            run_checkpointed_premerger_sampler(
                bundles, true_p, cfg1, checkpoint_path=ckpt, resume=False, stop_after_step=10
            )
            with self.assertRaisesRegex(ValueError, "config_hash mismatch"):
                run_checkpointed_premerger_sampler(
                    bundles, true_p, cfg2, checkpoint_path=ckpt, resume=True
                )


class TestWatchLinesAndBenchmarkCLI(unittest.TestCase):
    """Verify `[WATCH|ring|...]` wire compliance (`<= 3,500` chars) and end-to-end Day-1 benchmark."""

    def test_watch_line_valid_and_rejects_banned_text_and_oversized_lines(self) -> None:
        buf = io.StringIO()
        w = RingWatchEmitter(run="ring-plant-01", plan="ed9ef04", out=buf, tick_s=0.0, state_s=0.0)
        l_tick = w.tick("planted signals", 12, 300, num={"found": 11, "acc": 0.31})
        l_state = w.state(
            "planted signals",
            12,
            300,
            num={"found": 11},
            series={"planted": [[1.0, 0.72, 1.04, 1.31] for _ in range(40)]},
            now=True,
        )
        l_end = w.end("done", part="planted signals", done=300, of=300)
        for line in (l_tick, l_state, l_end):
            self.assertIsNotNone(line)
            self.assertLessEqual(len(line), WATCH_MAX_LINE)
            parsed = parse_watch_line(line)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed[0], "ring")
        self.assertEqual(w.left_out, 0)

        # Banned verdict word / path / oversized line must be rejected fail-closed
        for bad_note in ("trap6 passed", "result proved", "path /tmp/foo", "api key leaked"):
            with self.assertRaises(ValueError):
                format_watch_line(
                    "ring",
                    "state",
                    {
                        "v": 1,
                        "run": "ring-plant-01",
                        "n": 1,
                        "t": 1798900000,
                        "plan": "ed9ef04",
                        "part": "check",
                        "done": 1,
                        "of": 1,
                        "note": bad_note,
                    },
                )

        # Oversized > 3500 chars line must fail closed
        huge_series = {f"s{k}": [[1.123456789, 2.123456789, 3.123456789, 4.123456789]] * 64 for k in range(8)}
        with self.assertRaisesRegex(ValueError, "at most 3500"):
            format_watch_line(
                "ring",
                "state",
                {
                    "v": 1,
                    "run": "ring-plant-01",
                    "n": 1,
                    "t": 1798900000,
                    "plan": "ed9ef04",
                    "part": "check",
                    "done": 1,
                    "of": 1,
                    "series": huge_series,
                },
            )

    def test_benchmark_gpu_end_to_end_cpu_receipt_and_watch_lines(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="test_r9_ring_bench_") as tmp:
            out_dir = Path(tmp)
            receipt = run_benchmark(
                out_dir=out_dir,
                run_id="ring-bench-01",
                plan_commit="ed9ef04",
                backend="pn_inspiral",
                sampler="adaptive_mcmc",
                device="cpu",
                n_signals=1,
                n_trap6_signals=20,
                n_steps=40,
                burn_in=12,
                n_chains=2,
                sample_rate_hz=512.0,
                window_duration_s=0.15,
                white_floor_frac=3.0e-5,
                emit_watch=True,
                prefer_numpy=True,
                watch_out=buf,
            )
            self.assertTrue(receipt["benchmark_checks_ok"])
            self.assertTrue(receipt["trap6_precision_audit"]["gate_ok"])
            self.assertEqual(receipt["trap6_precision_audit"]["selected_mode"], PRECISION_MODE_HYBRID)
            self.assertTrue(receipt["checkpoint_resume_test"]["resume_bit_exact"])
            self.assertGreater(receipt["timed_inference"]["seconds_per_signal"], 0.0)
            self.assertGreater(receipt["cu_projections"]["projected_cu_at_l4_rate"]["total_660_runs"], 0.0)
            self.assertEqual(receipt["watch_lines_left_out"], 0)
            self.assertGreaterEqual(receipt["watch_lines_emitted"], 4)

            # Verify every emitted watch line parses cleanly and obeys <= 3500 chars
            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertEqual(len(watch_lines), receipt["watch_lines_emitted"])
            for ln in watch_lines:
                self.assertLessEqual(len(ln), WATCH_MAX_LINE)
                self.assertIsNotNone(parse_watch_line(ln))

            # Verify atomic receipt exists and passes zero-PII scrub
            receipt_path = out_dir / "ring_before_benchmark_receipt.json"
            self.assertTrue(receipt_path.is_file())
            raw_json = receipt_path.read_text(encoding="utf-8")
            assert_zero_pii(raw_json, context="ring_before_benchmark_receipt.json")
            parsed_receipt = json.loads(raw_json)
            self.assertEqual(parsed_receipt["kernel_authority"], 0)

    def test_cu_projection_math(self) -> None:
        proj = compute_stage_cu_projections(36.0, l4_cu_per_hr=2.33, a100_cu_per_hr=11.77)
        # 600 signals * 36 s = 21600 s = 6.0 hr -> 6 * 2.33 = 13.98 CU on L4
        self.assertAlmostEqual(proj["projected_hours"]["stage_2_planted_600"], 6.0, places=4)
        self.assertAlmostEqual(proj["projected_cu_at_l4_rate"]["stage_2_planted_600"], 13.98, places=2)


if __name__ == "__main__":
    unittest.main()
