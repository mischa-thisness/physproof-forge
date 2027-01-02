"""Unit and smoke integration tests for Round 9 RING runner (`campaigns/r9_ring/run_ring.py`).

Passes under bare Python >= 3.10 standard library (`python3 -m unittest tests/test_r9_ring_runner.py -v`)
AND under environments with optional permissive packages (`numpy`, `scipy`, `h5py`, `gwsurrogate`).
Zero hardcoded local paths, zero PII, zero closed merger strain windows touched.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
import unittest

from campaigns.r9_ring.catalog import (
    FROZEN_CATALOG_27,
    get_detector_frame_final_mass_msun,
    get_event_by_name,
)
from campaigns.r9_ring.echo import (
    EchoPrimarySpec,
    run_e1_detection_calibration,
    run_e2_upper_limit_coverage,
    run_e3_noise_stretch_calibration,
)
from campaigns.r9_ring.inspiral import (
    InspiralParams,
    prepare_detector_premerger_data,
    validate_and_slice_premerger_window,
)
from campaigns.r9_ring.noise import build_gwosc_dq_mask, psd_to_acf
from campaigns.r9_ring.qnm import kerr_qnm_physical
from campaigns.r9_ring.ringdown_grid import DetectorData, scale_ringdown_amplitudes_to_snr
from campaigns.r9_ring.run_ring import (
    CU_RATES_PER_HR,
    DEFAULT_OFFSOURCE_GUARD_S,
    ClosedBoxViolationError,
    RingRunnerWatch,
    _choose_echo_sample_rate,
    _estimate_local_4s_onsource_mean_psd_acf,
    _find_event_hdf5_files,
    _resolve_e3_event_list,
    _run_gpu_benchmark_probe,
    build_arg_parser,
    build_synthetic_noise_pool,
    compute_colab_cu_estimates,
    compute_split_rhat_and_ess,
    extract_common_offsource_slices,
    jitter_anchor_from_truth,
    load_gwosc_hdf5_offsource_pool,
    load_gwosc_hdf5_on_source_stretch,
    main as runner_main,
    psd_to_acf_fast,
    run_benchmark_cmd,
    run_fast_premerger_inference,
    run_rehearse_or_open_box,
    run_stage_calibration,
    sample_isotropic_3d_spin,
    spin_weighted_ylm_m2,
    synthesize_full_imr_detector_waveform,
)
from campaigns.r9_ring.watch_bridge import RING_SAFE_MAX_LINE, parse as watch_parse, problems as watch_problems
from guards.pple_receipt import assert_zero_pii


def _make_valid_frozen_config(plan_commit: str = "16eb52c") -> dict:
    marks = {
        "R1": "GW150914 [0.90, 0.995] / [0.85, 0.995]",
        "R2": "255..285 / 300",
        "R3": "<= 26 / 300",
        "R4": "4/4 planted mistakes caught",
        "R5": "|d_med| <= 0.25 * W_90 on 5 loudest",
        "E1": ">= 180 / 200",
        "E2": ">= 274 / 300",
        "E3": "30..70 / 1000",
    }
    return {
        "plan_commit": plan_commit,
        "plan_timestamp_utc": "2027-01-01T00:00:00Z",
        "frozen_marks": marks,
        "actual_marks": dict(marks),
        "cut_m": 10.0,
        "n_tones": 1,
        "h1_joint_cal_stage2_passed": False,
        "gw250207_policy": "option_b_default_l1_v1",
    }


class TestRingRunnerCoreHelpers(unittest.TestCase):
    """Pure-stdlib & optional-NumPy unit tests for helpers, math identities, and fail-closed guards."""

    def test_spin_weighted_ylm_m2_exact_values(self) -> None:
        # At theta = 0: _{-2}Y_{2,2}(0, 0) = sqrt(5 / (4 pi)), _{-2}Y_{2,-2}(0, 0) = 0
        y22_0 = spin_weighted_ylm_m2(2, 2, 0.0, 0.0)
        y2m2_0 = spin_weighted_ylm_m2(2, -2, 0.0, 0.0)
        expected_22 = math.sqrt(5.0 / (4.0 * math.pi))
        self.assertAlmostEqual(y22_0.real, expected_22, places=12)
        self.assertAlmostEqual(y22_0.imag, 0.0, places=12)
        self.assertAlmostEqual(abs(y2m2_0), 0.0, places=12)
        # At theta = pi/2: |_{-2}Y_{2,2}(pi/2, 0)| = sqrt(5 / (64 pi))
        y22_eq = spin_weighted_ylm_m2(2, 2, 0.5 * math.pi, 0.0)
        self.assertAlmostEqual(abs(y22_eq), math.sqrt(5.0 / (64.0 * math.pi)), places=12)

    def test_psd_to_acf_fast_matches_noise_reference(self) -> None:
        fs = 256.0
        n_bins = 65
        psd = [1e-42 * (1.0 + 0.5 * math.cos(k * 0.2)) for k in range(n_bins)]
        acf_ref = psd_to_acf(psd, sample_rate_hz=fs, max_lag=32)
        acf_fast = psd_to_acf_fast(psd, sample_rate_hz=fs, max_lag=32, ridge_rel=0.0)
        self.assertEqual(len(acf_fast), 32)
        for a, b in zip(acf_ref, acf_fast):
            self.assertLess(abs(a - b) / abs(acf_ref[0]), 1e-12)

    def test_closed_box_guards_fail_closed(self) -> None:
        ev_closed = get_event_by_name("GW200224")
        ev_excl = get_event_by_name("GW200129")
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_offsource_pool(
                Path("nonexistent.hdf5"),
                detector="H1",
                t_merger_s=ev_closed.gps_merger_s,
                guard_s=16.0,  # Below strict 64 s off-source guard
            )
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_on_source_stretch(
                Path("nonexistent.hdf5"),
                event=ev_closed,
                detector="H1",
                allow_on_source=False,
            )
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_on_source_stretch(
                Path("nonexistent.hdf5"),
                event=ev_excl,
                detector="H1",
                allow_on_source=True,  # Excluded pre-opening GW200129 must STILL fail closed!
            )

    def test_common_offsource_slices_align_detectors(self) -> None:
        pools = build_synthetic_noise_pool(("H1", "L1"), sample_rate_hz=256.0, block_duration_s=64.0, seed=123)
        slices = extract_common_offsource_slices(pools, ("H1", "L1"), slice_index=3, duration_s=1.0)
        self.assertEqual(set(slices.keys()), {"H1", "L1"})
        self.assertAlmostEqual(slices["H1"][0], slices["L1"][0], places=9)
        self.assertEqual(len(slices["H1"][1]), 256)
        self.assertEqual(len(slices["L1"][1]), 256)

    def test_build_gwosc_dq_mask_enforces_both_dq_and_inj_masks(self) -> None:
        # 4 samples at 2 Hz = 2 seconds; second 1 has CBC_HW_INJ active (NO_CBC_HW_INJ bit = 0)
        samples = [1e-21, -1e-21, 2e-21, -2e-21]
        dq_names = ["DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3"]
        inj_names = ["NO_CBC_HW_INJ", "NO_BURST_HW_INJ"]
        dq_mask = [0b1111, 0b1111]
        inj_mask = [0b11, 0b10]  # second 1 fails NO_CBC_HW_INJ
        mask = build_gwosc_dq_mask(
            samples, dq_mask, dq_names, sample_rate_hz=2.0, inj_mask_1hz=inj_mask, inj_shortnames=inj_names
        )
        self.assertEqual(mask, [True, True, False, False])

    def test_find_event_hdf5_files_reads_offsource_index_primary_and_adjacent(self) -> None:
        ev = get_event_by_name("GW231123")
        with tempfile.TemporaryDirectory(prefix="r9_ring_idx_") as tmpd:
            root = Path(tmpd)
            ev_dir = root / "gwosc" / ev.common_name
            ev_dir.mkdir(parents=True)
            f_prim = ev_dir / "H-H1_prim.hdf5"
            f_adj1 = ev_dir / "H-H1_adj1.hdf5"
            f_adj2 = ev_dir / "H-H1_adj2.hdf5"
            for f in (f_prim, f_adj1, f_adj2):
                f.write_bytes(b"stub")
            idx_doc = {
                "schema": "physproof-r9-ring-offsource-index/v1",
                "files": [
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "adjacent_noise_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_adj1.hdf5",
                        "gps_start": ev.gps_merger_s - 5000,
                        "gps_end": ev.gps_merger_s - 904,
                    },
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "strain_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_prim.hdf5",
                        "gps_start": ev.gps_merger_s - 2000,
                        "gps_end": ev.gps_merger_s + 2096,
                    },
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "adjacent_noise_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_adj2.hdf5",
                        "gps_start": ev.gps_merger_s + 2096,
                        "gps_end": ev.gps_merger_s + 6192,
                    },
                ],
            }
            (root / "offsource_index.json").write_text(json.dumps(idx_doc), encoding="utf-8")
            found = _find_event_hdf5_files(ev, data_dir=root, gwosc_dir=None)
            self.assertEqual(len(found["H1"]), 3)
            self.assertEqual(found["H1"][0].name, "H-H1_prim.hdf5")

    def test_cu_estimates_structure(self) -> None:
        cu = compute_colab_cu_estimates(5.0, n_vcpu_colab=8)
        self.assertEqual(cu["rates_cu_per_hr"], CU_RATES_PER_HR)
        self.assertGreater(cu["projected_cu_l4_1gpu"]["stage2_300_r2_300_r3"], 0.0)
        self.assertGreater(cu["projected_cu_a100_1gpu"]["stage2_300_r2_300_r3"], 0.0)
        self.assertGreater(cu["projected_cu_cpu_highram_8vcpu"]["stage2_300_r2_300_r3"], 0.0)

    def test_watch_emitter_matches_lab_ring_schema(self) -> None:
        buf = io.StringIO()
        w = RingRunnerWatch("ring-plant-01", "16eb52c", out=buf, clock=lambda: 1798900000.0)
        w.tick("planted signals", 10, 300, num={"accept_rate": 0.42, "rate_per_min": 12.5}, force=True)
        w.planted_state(
            done=10,
            of=300,
            held_truth=9,
            planted_rows=[[1.0, 0.5, 1.02, 1.5], [0.8, 0.3, 0.78, 1.2]],
            no_growth_done=5,
            no_growth_rows=[[1, -0.4, 0.02, 0.45]],
            false_grow_95=0,
            accept_rate=0.42,
            rate_per_min=12.5,
            now=True,
        )
        w.event_state(
            done=2,
            of=26,
            opened_events=[[15, 110.0, 175.0, 170.0, 0.4, 1.08, 1.8], [1, 130.0, 195.0, 190.0, 0.2, 1.05, 1.9]],
            combined_g=(0.55, 1.06, 1.55),
            combined_g_no_250114=(0.55, 1.06, 1.55),
            combined_g_no_250207=(0.55, 1.06, 1.55),
            echo_event_rows=[[15, 0.42, 0.31, 2.8], [1, 0.51, 0.62, 2.1]],
            now=True,
        )
        w.echo_state(
            done=2,
            of=26,
            echo_t_ms=91.5,
            waveform_points=[[2.0, 3.1], [10.0, -1.2], [50.0, 0.4]],
            noise_hist_points=[[-1.0, 12], [0.0, 45], [1.0, 8]],
            ev_echo_rows=[[15, 0.42, 0.31, 2.8]],
            echo_ev_stat=-0.45,
            echo_p=0.31,
            echo_r95=0.42,
            echo_g_min=2.8,
            echo_event="GW150914",
            noise_stretches=2000,
            noise_below_05=98,
            now=True,
        )
        w.end("done", part="planted signals", done=300, of=300)

        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)
        self.assertEqual(w.left_out, 0)
        for ln in lines:
            self.assertLessEqual(len(ln), RING_SAFE_MAX_LINE)
            parsed = watch_parse(ln)
            self.assertIsNotNone(parsed, f"Failed watch_parse: {ln}")
            job, kind, payload = parsed
            self.assertEqual(job, "ring")
            self.assertEqual(watch_problems(job, kind, payload), [])

        # Confirm BAD_TEXT ("proved") is refused gracefully without crashing
        res_bad = w.end("done", part="end", note="this proved the area law")
        self.assertIsNone(res_bad)
        self.assertEqual(w.left_out, 1)

    def test_7d_precessing_spins_non_oracle_jitter_and_split_rhat_ess(self) -> None:
        rng = random.Random(20270911)
        c1 = sample_isotropic_3d_spin(rng, max_mag=0.60)
        c2 = sample_isotropic_3d_spin(rng, max_mag=0.60)
        self.assertLessEqual(math.sqrt(sum(v * v for v in c1)), 0.60 + 1e-12)
        self.assertLessEqual(math.sqrt(sum(v * v for v in c2)), 0.60 + 1e-12)
        self.assertNotEqual(c1[0], 0.0)
        self.assertNotEqual(c1[1], 0.0)

        true_p = InspiralParams(
            m1_det=36.0, m2_det=29.0,
            chi1x=c1[0], chi1y=c1[1], chi1z=c1[2],
            chi2x=c2[0], chi2y=c2[1], chi2z=c2[2],
            d_l_mpc=380.0, iota=0.6, phi_ref=1.1, psi=0.7, t_c_geo=1126259462.4, ra=1.95, dec=-1.27,
        )
        anc = jitter_anchor_from_truth(true_p, random.Random(20270912), max_spin_mag=0.72)
        self.assertNotAlmostEqual(anc.total_mass_det(), true_p.total_mass_det(), places=4)
        self.assertNotAlmostEqual(anc.t_c_geo, true_p.t_c_geo, places=6)
        self.assertLessEqual(math.sqrt(anc.chi1x**2 + anc.chi1y**2 + anc.chi1z**2), 0.72 + 1e-9)
        self.assertLessEqual(math.sqrt(anc.chi2x**2 + anc.chi2y**2 + anc.chi2z**2), 0.72 + 1e-9)

        # Split-Rhat & ESS unit checks: converged chains vs diverged chains
        r_conv = random.Random(42)
        good_chains = [[r_conv.gauss(0.0, 1.0) for _ in range(80)] for _ in range(2)]
        d_good = compute_split_rhat_and_ess(good_chains)
        self.assertLess(d_good["split_rhat"], 1.15)
        self.assertGreater(d_good["ess"], 20.0)
        bad_chains = [[r_conv.gauss(-5.0, 0.2) for _ in range(40)], [r_conv.gauss(5.0, 0.2) for _ in range(40)]]
        d_bad = compute_split_rhat_and_ess(bad_chains)
        self.assertGreater(d_bad["split_rhat"], 2.0)

        # Verify 7D sampling, every-chain dispersion, and diagnostics in run_fast_premerger_inference
        pools = build_synthetic_noise_pool(("H1", "L1"), sample_rate_hz=512.0, block_duration_s=64.0, seed=77)
        sl = extract_common_offsource_slices(pools, ("H1", "L1"), slice_index=1, duration_s=0.6)
        t_c = sl["H1"][0] + 0.45
        p_sig = InspiralParams(
            m1_det=35.0, m2_det=28.0, chi1x=0.15, chi1y=-0.10, chi1z=0.12,
            chi2x=-0.12, chi2y=0.08, chi2z=-0.06, d_l_mpc=360.0,
            iota=0.5, phi_ref=0.8, psi=0.6, t_c_geo=t_c, ra=1.95, dec=-1.27,
        )
        p_anc = jitter_anchor_from_truth(p_sig, random.Random(78), max_spin_mag=0.72)
        bundles = {}
        for d in ("H1", "L1"):
            t0_d, n_arr = sl[d]
            t_d = [t0_d + i / 512.0 for i in range(len(n_arr))]
            h_d = synthesize_full_imr_detector_waveform(t_d, p_sig, d, backend="pn_inspiral")
            y_d = [n_arr[i] + h_d[i] for i in range(len(n_arr))]
            win = validate_and_slice_premerger_window(
                t_d, y_d, t_model_start_s=t_d[0], t_cut_s=t_c - 0.01, t_start_s=t_c - 0.20, detector=d
            )
            bundles[d] = prepare_detector_premerger_data(win, pools[d].acf, prefer_numpy=False)
        res = run_fast_premerger_inference(
            bundles, p_anc, backend="pn_inspiral", n_chains=2, n_outer_steps=16, burn_in=4,
            k_inner_steps=2, thin=1, seed=79,
        )
        self.assertGreater(len(res.posterior_samples), 4)
        s0 = res.posterior_samples[0]
        for k in ("chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z", "chi1_mag", "chi2_mag"):
            self.assertIn(k, s0)
        self.assertLess(s0["chi1_mag"], 0.95)
        self.assertLess(s0["chi2_mag"], 0.95)
        self.assertEqual(res.diagnostics["n_chains"], 2)
        self.assertTrue(math.isfinite(res.diagnostics["max_split_rhat"]))
        self.assertGreater(res.diagnostics["min_ess"], 0.0)

    def test_echo_remnant_marginalized_real_noise_and_nontautological_e3_null(self) -> None:
        fs = 1024.0
        n_samp = 260
        acf = [1e-42] + [0.0] * (n_samp - 1)
        det = DetectorData(
            name="L1", sample_rate_hz=fs, t_start_s=0.0, strain_post=[0.0] * n_samp,
            acf=acf, f_plus=0.7, f_cross=0.3, time_delay_s=0.0,
        )
        sig0 = 1e-21
        amps = scale_ringdown_amplitudes_to_snr(
            [det], 65.0, 0.68, ((2, 2, 0),), (sig0, 0.3 * sig0), 14.0,
            polarization_mode="circular", t_ref_geocenter_s=0.0, use_numpy=False,
        )
        p0 = EchoPrimarySpec(
            mass_msun=65.0, spin_chi=0.68, amplitudes=amps, modes=((2, 2, 0),), polarization_mode="circular",
        )
        rem_specs = [
            p0,
            EchoPrimarySpec(mass_msun=66.0, spin_chi=0.70, amplitudes=amps, modes=((2, 2, 0),), polarization_mode="circular"),
        ]
        rng = random.Random(20270922)
        clean_stretches = [[[rng.gauss(0.0, sig0) for _ in range(n_samp)]] for _ in range(20)]
        e3_clean = run_e3_noise_stretch_calibration(
            [det], p0, noise_stretches=clean_stretches, remnant_samples=rem_specs,
            n_r=20, n_phase_quad=12, n_null_draws=120, seed=11, use_numpy=False,
        )
        self.assertTrue(e3_clean["marginalized_over_remnant"])
        self.assertIn("threshold_p05", e3_clean)

        # Negative control: injecting strong 15-sigma non-Gaussian glitches MUST inflate E3 tail well above 70/1000!
        glitchy_stretches = []
        for s_i in range(20):
            seg = [rng.gauss(0.0, sig0) for _ in range(n_samp)]
            for k_g in range(80, 240, 20):
                seg[k_g] += 15.0 * sig0 * (1.0 if (k_g // 20) % 2 == 0 else -1.0)
            glitchy_stretches.append([seg])
        e3_glitch = run_e3_noise_stretch_calibration(
            [det], p0, noise_stretches=glitchy_stretches, remnant_samples=rem_specs,
            n_r=20, n_phase_quad=12, n_null_draws=120, seed=11, use_numpy=False,
        )
        self.assertGreater(e3_glitch["per_1000_below_p05"], 150.0)

        # E1 & E2 with explicit noise stretches + remnant marginalization
        e1_res = run_e1_detection_calibration(
            [det], p0, r_plant=0.6, n_trials=8, p_threshold=0.05, n_r=20, n_phase_quad=12, n_null_draws=120, seed=12,
            noise_stretches=clean_stretches[:8], remnant_samples=rem_specs,
            background_stats_sorted=e3_clean["background_stats_sorted"], use_numpy=False,
        )
        self.assertTrue(e1_res["real_noise_used"])
        self.assertTrue(e1_res["marginalized_over_remnant"])
        self.assertGreaterEqual(e1_res["n_detected"], 6)

        e1_null_res = run_e1_detection_calibration(
            [det], p0, r_plant=0.6, n_trials=8, p_threshold=0.01, n_r=20, n_phase_quad=12, n_null_draws=150, seed=12,
            noise_stretches=clean_stretches[:8], remnant_samples=rem_specs,
            background_stats_sorted=None, use_numpy=False,
        )
        self.assertGreaterEqual(e1_null_res["n_detected"], 6)

        e2_res = run_e2_upper_limit_coverage(
            [det], p0, n_trials=8, n_r=20, n_phase_quad=12, seed=13,
            noise_stretches=clean_stretches[8:16], remnant_samples=rem_specs, use_numpy=False,
        )
        self.assertTrue(e2_res["real_noise_used"])
        self.assertTrue(e2_res["marginalized_over_remnant"])
        self.assertGreaterEqual(e2_res["n_covered"], 5)

    def test_e3_event_selector_and_nyquist_sample_rates_all_26_active(self) -> None:
        all_active = _resolve_e3_event_list("all")
        self.assertEqual(len(all_active), 26)
        self.assertNotIn("GW200129_065458", {e.common_name for e in all_active})
        top4 = _resolve_e3_event_list("top4")
        self.assertEqual([e.short_name for e in top4], ["GW250114", "GW250207", "GW230814", "GW150914"])
        with self.assertRaises(ClosedBoxViolationError):
            _resolve_e3_event_list("GW200129")

        for ev in all_active:
            mf = get_detector_frame_final_mass_msun(ev)
            fs = _choose_echo_sample_rate(mf, ev.recommended_sample_rate_hz)
            f90 = kerr_qnm_physical(mf, 0.90, l=2, m=2, n=0).freq_hz
            self.assertLessEqual(f90, 0.75 * 0.5 * fs, f"Nyquist margin violated on {ev.common_name}")

    def test_r4_local_4s_onsource_mean_psd_inflates_acf_variance(self) -> None:
        rng = random.Random(20270933)
        fs = 256.0
        n4 = int(4.0 * fs)
        noise = [rng.gauss(0.0, 1e-21) for _ in range(n4)]
        sig_plus_noise = list(noise)
        for i in range(400, 480):
            sig_plus_noise[i] += 25e-21 * math.sin(2.0 * math.pi * 60.0 * (i / fs))
        acf_clean, _ = _estimate_local_4s_onsource_mean_psd_acf({"H1": noise}, fs, 64)
        acf_bad, _ = _estimate_local_4s_onsource_mean_psd_acf({"H1": sig_plus_noise}, fs, 64)
        self.assertGreater(acf_bad["H1"][0], 3.0 * acf_clean["H1"][0])

    def test_gpu_benchmark_probe_graceful_cpu_fallback(self) -> None:
        old_plat = os.environ.get("JAX_PLATFORMS")
        try:
            os.environ["JAX_PLATFORMS"] = "cpu"
            probe = _run_gpu_benchmark_probe(
                surrogate_h5=None, sample_rate_hz=1024.0, seed=42, cpu_sec_per_signal=5.0
            )
            self.assertFalse(probe["gpu_available"])
            self.assertEqual(probe["active_device"], "cpu")
        finally:
            if old_plat is None:
                os.environ.pop("JAX_PLATFORMS", None)
            else:
                os.environ["JAX_PLATFORMS"] = old_plat


class TestRingRunnerPipelines(unittest.TestCase):
    """End-to-end synthetic smoke tests for benchmark, stage1+resume, rehearse, and open-box."""

    def test_benchmark_synthetic_end_to_end_and_watch_lines(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_bench_") as tmpd:
            out_dir = Path(tmpd) / "bench"
            buf = io.StringIO()
            rec = run_benchmark_cmd(
                out_dir=out_dir,
                run_id="ring-bench-test",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_signals=1,
                n_trap6_signals=20,
                n_outer_steps=16,
                burn_in=6,
                n_chains=1,
                sample_rate_hz=1024.0,
                emit_watch=True,
                watch_out=buf,
            )
            self.assertTrue(rec["benchmark_ok"])
            self.assertTrue(rec["trap6_precision_audit"]["gate_ok"])
            self.assertTrue(rec["checkpoint_resume_test"]["resume_bit_exact"])
            self.assertEqual(rec["closed_merger_windows_opened"], 0)
            self.assertEqual(rec["epistemic_grade"], "E0")
            self.assertEqual(rec["kernel_authority"], 0)
            self.assertEqual(rec["offsource_guard_s"], DEFAULT_OFFSOURCE_GUARD_S)
            self.assertGreater(rec["timed_signals"]["seconds_per_signal"], 0.0)
            self.assertIn("gpu_benchmark_probe", rec)
            self.assertIn("diagnostics", rec["timed_signals"]["signals"][0]["premerger"])
            receipt_path = out_dir / "benchmark_receipt.json"
            self.assertTrue(receipt_path.is_file())
            assert_zero_pii(receipt_path.read_text(encoding="utf-8"), context="benchmark_receipt")

            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 4)
            for ln in watch_lines:
                self.assertIsNotNone(watch_parse(ln), f"Bad watch line: {ln}")

    def test_stage1_synthetic_and_resume_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_st1_") as tmpd:
            out_dir = Path(tmpd) / "stage1"
            buf = io.StringIO()
            rec = run_stage_calibration(
                stage="stage1",
                out_dir=out_dir,
                run_id="ring-plant-01",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_r2=2,
                n_r3=2,
                n_r4=2,
                n_e1=3,
                n_e2=3,
                n_e3=12,
                e3_events="GW150914",
                workers=1,
                sample_rate_hz=1024.0,
                n_outer_steps=12,
                burn_in=4,
                n_tones_override=1,
                emit_watch=True,
                watch_out=buf,
            )
            self.assertEqual(rec["closed_merger_windows_opened"], 0)
            self.assertEqual(rec["r2_summary"]["total"], 2)
            self.assertEqual(rec["r3_summary"]["total"], 2)
            self.assertIn("trap3_cut_tone_sweep", rec)
            self.assertIn("trap1_joint_vs_independent", rec)
            self.assertIn("trap4_gw250207_h1_fault", rec)
            self.assertEqual(len(rec["r4_controls"]["details"]), 4)
            for mk, mdet in rec["r4_controls"]["details"].items():
                self.assertEqual(mdet["n_trials"], 2, mk)
                self.assertIn("clean_held_90", mdet)
                self.assertIn("fault_held_90", mdet)
                self.assertIn("cov_lo_3sigma_threshold", mdet)
                self.assertIn("clean_mean_bias", mdet)
                self.assertIn("fault_mean_bias", mdet)
                self.assertIn("median_abs_delta_snr", mdet)
            self.assertIn("echo_calibration", rec)
            self.assertEqual(set(rec["echo_calibration"]["e1"]["per_event"].keys()), {"GW250114", "GW250207", "GW230814"})
            self.assertEqual(set(rec["echo_calibration"]["e2"]["per_event"].keys()), {"GW250114", "GW250207", "GW230814"})
            self.assertEqual(rec["echo_calibration"]["e3"]["n_events"], 1)
            self.assertTrue((out_dir / "stage1_checkpoint.json").is_file())
            self.assertTrue((out_dir / "stage1_receipt.json").is_file())
            assert_zero_pii((out_dir / "stage1_receipt.json").read_text(encoding="utf-8"), context="stage1_receipt")

            # Test seamless `--resume` reloads completed checkpoint without duplicating trials
            rec_resumed = run_stage_calibration(
                stage="stage1",
                out_dir=out_dir,
                run_id="ring-plant-01",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_r2=2,
                n_r3=2,
                n_r4=2,
                n_e1=3,
                n_e2=3,
                n_e3=12,
                e3_events="GW150914",
                workers=1,
                resume=True,
                sample_rate_hz=1024.0,
                n_outer_steps=12,
                burn_in=4,
                n_tones_override=1,
                emit_watch=False,
            )
            self.assertEqual(len(rec_resumed["r2_summary"]["trials"]), 2)
            self.assertEqual(len(rec_resumed["r3_summary"]["trials"]), 2)

            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 3)
            for ln in watch_lines:
                self.assertIsNotNone(watch_parse(ln))

    def test_open_box_fail_closed_gates_and_sequential_opening(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_ob_") as tmpd:
            out_dir = Path(tmpd) / "boxes"
            cfg_path = Path(tmpd) / "frozen_plan.json"
            cfg = _make_valid_frozen_config("16eb52c")
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            # 1) Fail closed if result_commit == plan_commit
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="rehearse",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="16eb52c",
                    run_id="ring-event-00",
                    backend="pn_inspiral",
                    synthetic=True,
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 2) Fail closed if pass marks mutated post-hoc
            bad_cfg_path = Path(tmpd) / "mutated_plan.json"
            bad_cfg = _make_valid_frozen_config("16eb52c")
            bad_cfg["actual_marks"] = {**bad_cfg["frozen_marks"], "R2": "200..300 / 300"}
            bad_cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="rehearse",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=bad_cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-00",
                    backend="pn_inspiral",
                    synthetic=True,
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 3) Fail closed if trying to open Box 1 or Box 27 BEFORE rehearsal GW150914
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="open-box",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-01",
                    backend="pn_inspiral",
                    synthetic=True,
                    target_box_indices=[1],
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 4) Open rehearsal (GW150914) FIRST -> succeeds!
            buf_reh = io.StringIO()
            rec_reh = run_rehearse_or_open_box(
                mode="rehearse",
                out_dir=out_dir,
                frozen_plan_commit="16eb52c",
                frozen_config_path=cfg_path,
                result_commit="abcdef1",
                run_id="ring-event-00",
                backend="pn_inspiral",
                synthetic=True,
                n_outer_steps=12,
                burn_in=4,
                n_e3=0,
                emit_watch=True,
                watch_out=buf_reh,
            )
            self.assertEqual(rec_reh["opened_count"], 1)
            self.assertEqual(rec_reh["opened_events"][0]["short_name"], "GW150914")
            self.assertIsNotNone(rec_reh["opened_events"][0]["rehearsal_r1"])

            # 5) Fail closed if trying to skip Box 1 and open Box 2 directly
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="open-box",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-01",
                    backend="pn_inspiral",
                    synthetic=True,
                    target_box_indices=[2],
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 6) Open Box 1 (GW200224) next -> succeeds and updates combined views + watch!
            buf_b1 = io.StringIO()
            rec_b1 = run_rehearse_or_open_box(
                mode="open-box",
                out_dir=out_dir,
                frozen_plan_commit="16eb52c",
                frozen_config_path=cfg_path,
                result_commit="abcdef1",
                run_id="ring-event-01",
                backend="pn_inspiral",
                synthetic=True,
                target_box_indices=[1],
                n_outer_steps=12,
                burn_in=4,
                n_e3=0,
                emit_watch=True,
                watch_out=buf_b1,
            )
            self.assertEqual(rec_b1["opened_count"], 2)
            self.assertEqual([e["short_name"] for e in rec_b1["opened_events"]], ["GW150914", "GW200224"])
            for view_key in ("g_all", "g_without_gw250114", "g_without_gw250207", "g_without_gw250114_and_gw250207", "without_GW240621"):
                self.assertIn(view_key, rec_b1["combined_g_views"])
            assert_zero_pii(
                (out_dir / "cumulative_open_box_receipt.json").read_text(encoding="utf-8"),
                context="cumulative_open_box_receipt",
            )
            lines_b1 = [ln for ln in buf_b1.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(lines_b1), 2)
            found_ev_area = False
            found_echo_wave = False
            for ln in lines_b1:
                parsed = watch_parse(ln)
                self.assertIsNotNone(parsed)
                ser = parsed[2].get("series", {})
                if "ev_area" in ser and "ev_g" in ser:
                    found_ev_area = True
                if "echo_wave" in ser:
                    found_echo_wave = True
            self.assertTrue(found_ev_area)
            self.assertTrue(found_echo_wave)

    def test_estimate_coherent_sky_direction_and_zero_postpeak_leakage(self) -> None:
        from campaigns.r9_ring.inspiral import InspiralParams, detector_antenna_and_delay
        from campaigns.r9_ring.run_ring import (
            _whiten_series_via_acf,
            estimate_coherent_sky_direction,
            synthesize_full_imr_detector_waveform,
        )

        # Single-detector zenith check (Trap 7)
        t_1d = [1126259461.8 + i / 512.0 for i in range(512)]
        z_1d = estimate_coherent_sky_direction(
            {"L1": [0.0] * len(t_1d)},
            {"L1": t_1d},
            ["L1"],
            t_catalog_s=1126259462.4,
        )
        self.assertEqual(z_1d["sky_source"], "single_detector_zenith")
        self.assertIn("L1", z_1d["dt_by_det_ms"])

        # Multi-detector non-GW150914 sky check + bit-exact zero post-peak leakage for Trap 2
        fs = 1024.0
        t0 = 1126259461.8
        t_c = 1126259462.45
        ra_true, dec_true, iota_true = 4.10, 0.65, 2.50
        p_sky = InspiralParams(
            m1_det=36.0, m2_det=29.0, chi1z=0.1, chi2z=-0.1, d_l_mpc=160.0,
            iota=iota_true, phi_ref=0.8, psi=0.9, t_c_geo=t_c, ra=ra_true, dec=dec_true,
        )
        pools = build_synthetic_noise_pool(["H1", "L1"], t_merger_s=t_c, sample_rate_hz=fs, block_duration_s=32.0, seed=4242)
        n_samp = int(round(1.2 * fs))
        td = [t0 + i / fs for i in range(n_samp)]
        w_map = {}
        t_map = {"H1": td, "L1": td}
        for d in ("H1", "L1"):
            hd = synthesize_full_imr_detector_waveform(td, p_sky, d, backend="pn_inspiral")
            w_map[d] = _whiten_series_via_acf(hd, pools[d].acf, fs, f_low_hz=20.0, f_high_hz=350.0)
        est = estimate_coherent_sky_direction(w_map, t_map, ["H1", "L1"], t_catalog_s=t_c)
        self.assertEqual(est["sky_source"], "coherent_whole_signal_sky")
        dt_true = (
            detector_antenna_and_delay("H1", ra_true, dec_true, 0.0, t_c)[2]
            - detector_antenna_and_delay("L1", ra_true, dec_true, 0.0, t_c)[2]
        ) * 1000.0
        dt_est = est["dt_by_det_ms"]["H1"] - est["dt_by_det_ms"]["L1"]
        self.assertLess(abs(dt_est - dt_true), 1.5)

        # Trap 2 pre_peak_only must be bit-exact invariant to arbitrary corruption after t_c - 0.020 s
        est_pre = estimate_coherent_sky_direction(w_map, t_map, ["H1", "L1"], t_catalog_s=t_c, pre_peak_only=True)
        w_corrupt = {d: [1e9 if t > t_c - 0.020 else v for t, v in zip(td, w_map[d])] for d in ("H1", "L1")}
        est_pre_corrupt = estimate_coherent_sky_direction(w_corrupt, t_map, ["H1", "L1"], t_catalog_s=t_c, pre_peak_only=True)
        self.assertEqual(est_pre["sky_source"], "pre_peak_only_sky")
        self.assertEqual(est_pre["ra_rad"], est_pre_corrupt["ra_rad"])
        self.assertEqual(est_pre["dec_rad"], est_pre_corrupt["dec_rad"])

    def test_cli_main_benchmark_synthetic(self) -> None:
        parser = build_arg_parser()
        parsed = parser.parse_args(["benchmark", "--synthetic", "--n-signals", "1"])
        self.assertEqual(parsed.command, "benchmark")
        with tempfile.TemporaryDirectory(prefix="r9_ring_cli_") as tmpd:
            rc = runner_main(
                [
                    "benchmark",
                    "--synthetic",
                    "--backend",
                    "pn_inspiral",
                    "--n-signals",
                    "1",
                    "--n-trap6-signals",
                    "20",
                    "--n-steps",
                    "12",
                    "--burn-in",
                    "4",
                    "--n-chains",
                    "1",
                    "--sample-rate-hz",
                    "1024",
                    "--out-dir",
                    tmpd,
                    "--no-watch",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmpd) / "benchmark_receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
