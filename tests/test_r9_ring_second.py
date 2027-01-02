"""Comprehensive clean-room unit tests for RING-SECOND (`campaigns/r9_ring_second`).

Must pass both under bare Python >= 3.10 standard library (without NumPy) AND with NumPy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from campaigns.r9_ring_second import independent_ring as ring
from campaigns.r9_ring_second import run_r5
from guards.pple_receipt import assert_zero_pii


class TestLeaverKerrQNM(unittest.TestCase):
    """Verify first-principles Leaver continued-fraction QNM solver and Pade cross-check."""

    def test_schwarzschild_220_and_221_benchmarks(self) -> None:
        om220 = ring.leaver_kerr_qnm(0.0, mode=(2, 2, 0), exact_refine=True)
        self.assertAlmostEqual(om220.real, 0.37367, places=5)
        self.assertAlmostEqual(-om220.imag, 0.08896, places=5)

        om221 = ring.leaver_kerr_qnm(0.0, mode=(2, 2, 1), exact_refine=True)
        self.assertAlmostEqual(om221.real, 0.34671, places=5)
        self.assertAlmostEqual(-om221.imag, 0.27391, places=5)

    def test_chi_068_and_bcw2006_table_benchmarks(self) -> None:
        # chi = 0.68 benchmark
        om220_68 = ring.leaver_kerr_qnm(0.68, mode=(2, 2, 0), exact_refine=True)
        self.assertAlmostEqual(om220_68.real, 0.523975, places=5)
        self.assertAlmostEqual(-om220_68.imag, 0.081513, places=5)

        om221_68 = ring.leaver_kerr_qnm(0.68, mode=(2, 2, 1), exact_refine=True)
        self.assertAlmostEqual(om221_68.real, 0.511941, places=5)
        self.assertAlmostEqual(-om221_68.imag, 0.246529, places=5)

        # Berti, Cardoso, Will (2006, arXiv:gr-qc/0512160) Table I (4-digit published entries)
        bcw_220 = [
            (0.20, 0.4021, 0.0883),
            (0.50, 0.4641, 0.0856),
            (0.70, 0.5326, 0.0808),
            (0.90, 0.6716, 0.0649),
            (0.98, 0.8254, 0.0386),
        ]
        for chi, exp_r, exp_i in bcw_220:
            om = ring.leaver_kerr_qnm(chi, mode=(2, 2, 0))
            self.assertAlmostEqual(om.real, exp_r, places=4)
            self.assertAlmostEqual(-om.imag, exp_i, places=4)

        bcw_221 = [
            (0.20, 0.3790, 0.2705),
            (0.50, 0.4474, 0.2602),
            (0.70, 0.5212, 0.2442),
            (0.90, 0.6677, 0.1953),
            (0.98, 0.8249, 0.1159),
        ]
        for chi, exp_r, exp_i in bcw_221:
            om = ring.leaver_kerr_qnm(chi, mode=(2, 2, 1))
            self.assertAlmostEqual(om.real, exp_r, places=4)
            self.assertAlmostEqual(-om.imag, exp_i, places=4)

        # Verify smooth reach up to chi = 0.99 with proper overtone damping ordering
        om0_99 = ring.leaver_kerr_qnm(0.99, mode=(2, 2, 0), exact_refine=True)
        om1_99 = ring.leaver_kerr_qnm(0.99, mode=(2, 2, 1), exact_refine=True)
        self.assertGreater(om0_99.real, 0.85)
        self.assertAlmostEqual((-om1_99.imag) / (-om0_99.imag), 3.0, delta=0.02)

    def test_interpolation_and_pade_cross_check(self) -> None:
        for mode in ((2, 2, 0), (2, 2, 1)):
            pade = ring.build_pade_qnm_approximant(mode)
            for chi in (0.0, 0.17, 0.43, 0.68, 0.84, 0.95, 0.99):
                om_interp = ring.leaver_kerr_qnm(chi, mode=mode, exact_refine=False)
                om_exact = ring.leaver_kerr_qnm(chi, mode=mode, exact_refine=True)
                self.assertLess(abs(om_interp - om_exact), 1e-6)
                om_pade = pade.eval_omega(chi)
                self.assertLess(abs(om_pade - om_exact), 5e-4)

        chk = ring.cross_check_qnm_with_optional_package(0.68, mode=(2, 2, 0))
        self.assertLess(chk["leaver_vs_pade_abs_diff"], 5e-4)
        if chk["optional_package"] is not None:
            self.assertLess(chk["leaver_vs_optional_abs_diff"], 1e-7)


class TestKerrAreaAndNRRemnant(unittest.TestCase):
    """Verify exact Kerr area formula, analytic inversion, and UIB2016 vs HLZ2014 NR remnant fits."""

    def test_exact_kerr_area_and_m30_m30_benchmark(self) -> None:
        a1 = ring.kerr_horizon_area(30.0, 0.0)
        a2 = ring.kerr_horizon_area(30.0, 0.0)
        a_before = a1 + a2
        # Schwarzschild: A(M, 0) = 16 pi M^2 => 2 * 16 pi * 900 = 28800 pi
        self.assertAlmostEqual(a_before, 28800.0 * math.pi, places=8)

        mf_uib, chif_uib, erad_uib = ring.predict_remnant_uib2016(30.0, 30.0, 0.0, 0.0)
        mf_hlz, chif_hlz = ring.predict_remnant_hlz2014(30.0, 30.0, 0.0, 0.0)

        self.assertAlmostEqual(mf_uib / 60.0, 0.95159, places=4)
        self.assertAlmostEqual(chif_uib, 0.68648, places=4)
        self.assertAlmostEqual(erad_uib, 1.0 - mf_uib / 60.0, places=10)
        # Cross-check independent published NR fits agree tightly
        self.assertLess(abs(mf_uib - mf_hlz) / mf_uib, 5e-4)
        self.assertLess(abs(chif_uib - chif_hlz), 5e-4)

        a_pred = ring.kerr_horizon_area(mf_uib, chif_uib)
        self.assertGreater(a_pred, 1.5 * a_before)
        self.assertAlmostEqual(ring.compute_growth_ratio(a_before, a_pred, a_pred), 1.0, places=12)
        self.assertAlmostEqual(ring.compute_growth_ratio(a_before, a_before, a_pred), 0.0, places=12)

        # Exact analytic area->mass inversion
        for m_val, chi_val in ((15.0, 0.0), (62.9, 0.68), (120.0, 0.95)):
            a_v = ring.kerr_horizon_area(m_val, chi_val)
            self.assertAlmostEqual(ring.kerr_mass_from_area(a_v, chi_val), m_val, places=11)

    def test_uib2016_vs_hlz2014_spinning_unequal_mass(self) -> None:
        for m1, m2, c1, c2 in (
            (35.0, 29.0, 0.1, -0.2),
            (40.0, 20.0, 0.5, 0.3),
            (52.8, 13.1, 0.4, 0.1),
        ):
            mf_u, cf_u, _ = ring.predict_remnant_uib2016(m1, m2, c1, c2)
            mf_h, cf_h = ring.predict_remnant_hlz2014(m1, m2, c1, c2)
            self.assertLess(abs(mf_u - mf_h) / mf_u, 5e-3)
            self.assertLess(abs(cf_u - cf_h), 5e-3)
            # Label exchange symmetry
            mf_sw, cf_sw, _ = ring.predict_remnant_uib2016(m2, m1, c2, c1)
            self.assertAlmostEqual(mf_u, mf_sw, places=12)
            self.assertAlmostEqual(cf_u, cf_sw, places=12)


class TestOffSourceNoiseAndWhitening(unittest.TestCase):
    """Verify Trap-5 exclusion, Welch PSD, Levinson-Durbin exactness, and excised-gap Schur whitening."""

    def test_trap5_off_source_guard_and_veto_exclusion(self) -> None:
        t0 = 1000.0
        t_merger = 1064.0
        fs = 64.0
        strain = ring.generate_ar2_colored_noise(int(128 * fs), seed=101)
        segs, wins = ring.extract_off_source_noise_segments(
            strain, fs, t0, t_merger, exclusion_half_width_s=16.0, veto_intervals_gps=((1010.0, 1015.0),)
        )
        self.assertGreaterEqual(len(segs), 2)
        for lo, hi in wins:
            self.assertTrue(hi <= t_merger - 16.0 + 1e-9 or lo >= t_merger + 16.0 - 1e-9)
            self.assertTrue(hi <= 1010.0 + 1e-9 or lo >= 1015.0 - 1e-9)

        with self.assertRaises(ValueError):
            ring.assert_noise_excludes_event([(1000.0, 1055.0)], t_merger, exclusion_half_width_s=16.0)
        with self.assertRaises(ValueError):
            ring.assert_noise_excludes_event([(1000.0, 1040.0)], t_merger, exclusion_half_width_s=1.0)

    def test_levinson_durbin_and_welch_stdlib_vs_numpy_parity(self) -> None:
        acf = ring.analytic_ar2_acf(24, phi1=1.15, phi2=-0.45, innovation_sigma=1.2)
        w_std = ring.LevinsonDurbinWhitener(acf, use_numpy=False)
        w_np = ring.LevinsonDurbinWhitener(acf, use_numpy=True)
        self.assertAlmostEqual(w_std.log_det, w_np.log_det, places=12)

        # Verify exact W T W^T == I in pure stdlib
        n = len(acf)
        # Reconstruct dense W from standard basis whitening
        w_cols = [w_std.whiten([1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
        # W[r, c] = w_cols[c][r]
        for i in range(n):
            for j in range(n):
                # (W T W^T)_{i,j} = sum_{a,b} W[i,a] * acf[|a-b|] * W[j,b]
                val = 0.0
                for a in range(i + 1):
                    wa = w_cols[a][i]
                    for b in range(j + 1):
                        val += wa * acf[abs(a - b)] * w_cols[b][j]
                self.assertAlmostEqual(val, 1.0 if i == j else 0.0, places=11)

        vec = [math.sin(0.37 * i) for i in range(n)]
        y_std = w_std.whiten(vec)
        y_np = list(w_np.whiten(vec))
        for a, b in zip(y_std, y_np):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(w_std.log_likelihood_residual(vec), w_np.log_likelihood_residual(vec), places=11)

        # Welch PSD + ACF parity and whitening performance on AR(2) colored noise
        fs = 256.0
        noise = ring.generate_ar2_colored_noise(16384, phi1=1.15, phi2=-0.45, innovation_sigma=1.0, seed=2027)
        f_std, p_std = ring.estimate_welch_psd_off_source([noise[:8192]], fs, nperseg=128, use_numpy=False)
        f_np, p_np = ring.estimate_welch_psd_off_source([noise[:8192]], fs, nperseg=128, use_numpy=True)
        self.assertEqual(len(f_std), len(f_np))
        for a, b in zip(p_std, p_np):
            self.assertAlmostEqual(a, b, delta=1e-12 * max(1.0, abs(a)))

        acf_est = ring.psd_to_autocovariance(p_std, fs, max_lag=64, use_numpy=False)
        acf_est_np = ring.psd_to_autocovariance(p_np, fs, max_lag=64, use_numpy=True)
        for a, b in zip(acf_est, acf_est_np):
            self.assertAlmostEqual(a, b, delta=1e-12 * max(1.0, abs(a)))

        # Verify estimated whitener removes lag-1 correlation on held-out colored chunks
        w_est = ring.LevinsonDurbinWhitener(acf_est, use_numpy=True)
        whitened_vals: list[float] = []
        for s in range(8192, 16384 - 64, 64):
            whitened_vals.extend(float(x) for x in w_est.whiten(noise[s : s + 64]))
        mean_w = sum(whitened_vals) / len(whitened_vals)
        var_w = sum((x - mean_w) ** 2 for x in whitened_vals) / len(whitened_vals)
        cov1_w = sum((whitened_vals[i] - mean_w) * (whitened_vals[i + 1] - mean_w) for i in range(len(whitened_vals) - 1)) / len(whitened_vals)
        self.assertGreater(var_w, 0.80)
        self.assertLess(var_w, 1.25)
        self.assertLess(abs(cov1_w / var_w), 0.10)

    def test_excised_merger_gap_schur_whitener(self) -> None:
        # Plan Critic #1: disjoint pre/post with excised merger gap
        gap = ring.assert_disjoint_pre_post_gap(100.0, 100.005, 100.0, min_delta_post_s=0.003)
        self.assertAlmostEqual(gap, 0.005, places=12)
        with self.assertRaises(ValueError):
            ring.assert_disjoint_pre_post_gap(100.001, 100.005, 100.0, min_delta_post_s=0.003)
        with self.assertRaises(ValueError):
            ring.assert_disjoint_pre_post_gap(100.0, 100.002, 100.0, min_delta_post_s=0.003)

        acf = ring.analytic_ar2_acf(40, phi1=1.15, phi2=-0.45, innovation_sigma=1.0)
        r_pre = [math.cos(0.4 * i) for i in range(12)]
        r_post = [math.sin(0.3 * i) for i in range(10)]
        col = [math.exp(-0.15 * i) for i in range(10)]

        # At n_gap = 0, JointGapConditionalWhitener MUST match LevinsonDurbinWhitener identically
        ld_full = ring.LevinsonDurbinWhitener(acf[:22], use_numpy=False)
        gap0_std = ring.JointGapConditionalWhitener(acf, 12, 10, n_gap=0, use_numpy=False)
        gap0_np = ring.JointGapConditionalWhitener(acf, 12, 10, n_gap=0, use_numpy=True)
        self.assertAlmostEqual(gap0_std.joint_log_det, ld_full.log_det, places=11)
        self.assertAlmostEqual(gap0_std.joint_log_likelihood(r_pre, r_post), ld_full.log_likelihood_residual(r_pre + r_post), places=11)
        self.assertAlmostEqual(gap0_std.joint_log_likelihood(r_pre, r_post), gap0_np.joint_log_likelihood(r_pre, r_post), places=11)

        # At n_gap = 8, verify exact match against direct Cholesky of the 22x22 excised submatrix
        n_gap = 8
        gap8_std = ring.JointGapConditionalWhitener(acf, 12, 10, n_gap=n_gap, use_numpy=False)
        gap8_np = ring.JointGapConditionalWhitener(acf, 12, 10, n_gap=n_gap, use_numpy=True)
        d_s, x_s = gap8_std.conditional_post_whiten(r_pre, r_post, [col])
        d_n, x_n = gap8_np.conditional_post_whiten(r_pre, r_post, [col])
        for a, b in zip(d_s, list(d_n)):
            self.assertAlmostEqual(a, b, places=11)
        for a, b in zip(x_s[0], list(x_n[:, 0]) if hasattr(x_n, "shape") else x_n[0]):
            self.assertAlmostEqual(a, b, places=11)

        indices = list(range(12)) + list(range(12 + n_gap, 12 + n_gap + 10))
        sub_cov = [[acf[abs(i - j)] for j in indices] for i in indices]
        r_joint = r_pre + r_post
        sol, logdet_exact = ring._chol_solve_and_logdet(sub_cov, r_joint)
        quad_exact = sum(a * b for a, b in zip(r_joint, sol))
        ll_exact = -0.5 * (quad_exact + logdet_exact + len(r_joint) * math.log(2.0 * math.pi))
        self.assertAlmostEqual(gap8_std.joint_log_likelihood(r_pre, r_post), ll_exact, places=11)


class TestRingdownAntiAliasingZellnerAndCalibration(unittest.TestCase):
    """Verify Plan Critic #2, #3, #4 (single-hyperprior combine, Zellner flatness, anti-aliasing) & calibration."""

    def test_anti_aliasing_16khz_list_and_grid_mask(self) -> None:
        low_mass = ring.low_mass_16khz_events()
        self.assertEqual(len(low_mass), 8)
        self.assertIn("GW230627_015337", low_mass)
        self.assertNotIn("GW250114_082203", low_mass)

        # On 1024 Hz data (0.85 * f_Nyq = 435.2 Hz), M=15..60 has aliased low-mass / high-spin cells
        fs = 1024.0
        acf = ring.analytic_ar2_acf(64, phi1=0.5, phi2=-0.2, innovation_sigma=1.0)
        w = ring.LevinsonDurbinWhitener(acf, use_numpy=True)
        det = ring.DetectorRingdownData("H1", [0.0] * 64, fs, w)
        masses = [20.0, 40.0, 60.0, 80.0]
        chis = [0.0, 0.5, 0.95]

        post = ring.infer_ringdown_grid([det], masses, chis, aliasing_policy="mask", nyquist_fraction=0.85)
        self.assertGreater(post.n_aliased_masked, 0)
        self.assertLessEqual(post.max_unmasked_freq_hz, 0.85 * 0.5 * fs + 1e-9)

        with self.assertRaises(ValueError):
            ring.infer_ringdown_grid([det], masses, chis, aliasing_policy="raise", nyquist_fraction=0.85)

    def test_zellner_zero_snr_flatness_and_single_hyperprior_combination(self) -> None:
        # On identically zero data (exact zero-SNR limit), Zellner log-likelihood MUST be constant
        # across all (M_f, chi_f), producing an EXACTLY flat L_i(g) even when combined across 15 events!
        fs = 2048.0
        acf = ring.analytic_ar2_acf(64, phi1=0.9, phi2=-0.3, innovation_sigma=1.0)
        w = ring.LevinsonDurbinWhitener(acf, use_numpy=True)
        det_zero = ring.DetectorRingdownData("H1", [0.0] * 64, fs, w)
        masses = [35.0 + 5.0 * i for i in range(14)]
        chis = [0.0, 0.3, 0.6, 0.9]
        post_zero = ring.infer_ringdown_grid(
            [det_zero], masses, chis, likelihood_mode="zellner", zellner_g=100.0
        )
        valid_lls = [
            post_zero.log_likelihood_grid[im][ic]
            for im in range(len(masses))
            for ic in range(len(chis))
            if post_zero.valid_mask[im][ic]
        ]
        # Exact constant -0.5 * P * ln(1 + g_Z) across the entire (M_f, chi_f) grid!
        self.assertLess(max(valid_lls) - min(valid_lls), 1e-12)

        # Build a pre-merger sample and confirm L_i(g) is flat and 15-event combination stays unbiased
        mf, cf, _ = ring.predict_remnant_uib2016(32.0, 30.0, 0.0, 0.0)
        pre_s = [
            ring.PreMergerPosteriorSample(
                32.0, 30.0, 0.0, 0.0,
                ring.kerr_horizon_area(32.0, 0.0) + ring.kerr_horizon_area(30.0, 0.0),
                mf, cf, ring.kerr_horizon_area(mf, cf), 1.0, 0.0,
            )
        ]
        g_null = ring.estimate_g_posterior(pre_s, post_zero, g_min=-1.0, g_max=2.5, n_g=71)
        self.assertLess(max(g_null.log_likelihood_primary) - min(g_null.log_likelihood_primary), 1e-10)

        many_null = {f"EV_{k:02d}": g_null for k in range(15)}
        comb_null = ring.combine_event_g_posteriors(many_null)
        # Midpoint of [-1.0, 2.5] is 0.75; with ZERO prior pile-up, combined median stays at 0.75!
        self.assertAlmostEqual(comb_null["all_included"]["median"], 0.75, delta=0.05)

    def test_calibration_nuisance_marginalization_and_two_tone_recovery(self) -> None:
        fs = 2048.0
        n_post = 96
        acf = ring.analytic_ar2_acf(n_post, phi1=0.7, phi2=-0.25, innovation_sigma=0.25)
        w = ring.LevinsonDurbinWhitener(acf, use_numpy=True)
        m_true, chi_true = 65.0, 0.68

        # Plant 2-tone ringdown (2,2,0) + (2,2,1) in H1 & L1 with a 20% amp / 20 deg phase calibration error on H1
        cols_h = ring.build_ringdown_basis_columns(
            n_post, fs, m_true, chi_true, modes=((2, 2, 0), (2, 2, 1)), f_plus=0.7, f_cross=0.3
        )
        cols_l = ring.build_ringdown_basis_columns(
            n_post, fs, m_true, chi_true, modes=((2, 2, 0), (2, 2, 1)), f_plus=-0.6, f_cross=0.4, start_shift_s=0.002
        )
        theta_true = [6.0, -3.0, 4.0, 2.5]
        # True H1 signal suffers 1.22x amplitude & +22 deg phase miscalibration
        amp_err, phi_err = 1.22, math.radians(22.0)
        c_e, s_e = amp_err * math.cos(phi_err), amp_err * math.sin(phi_err)
        theta_h_miscal = [
            c_e * theta_true[0] + s_e * theta_true[1],
            -s_e * theta_true[0] + c_e * theta_true[1],
            c_e * theta_true[2] + s_e * theta_true[3],
            -s_e * theta_true[2] + c_e * theta_true[3],
        ]
        sig_h = [sum(theta_h_miscal[k] * float(cols_h[k][i]) for k in range(4)) for i in range(n_post)]
        sig_l = [sum(theta_true[k] * float(cols_l[k][i]) for k in range(4)) for i in range(n_post)]
        n_h = ring.generate_ar2_colored_noise(n_post, phi1=0.7, phi2=-0.25, innovation_sigma=0.25, seed=3101)
        n_l = ring.generate_ar2_colored_noise(n_post, phi1=0.7, phi2=-0.25, innovation_sigma=0.25, seed=3102)
        d_h = [a + b for a, b in zip(sig_h, n_h)]
        d_l = [a + b for a, b in zip(sig_l, n_l)]

        det_h_fixed = ring.DetectorRingdownData("H1", d_h, fs, w, f_plus=0.7, f_cross=0.3)
        det_h_cal = ring.DetectorRingdownData(
            "H1", d_h, fs, w, f_plus=0.7, f_cross=0.3, cal_amp_sigma=0.20, cal_phase_sigma_rad=math.radians(20.0)
        )
        det_l = ring.DetectorRingdownData("L1", d_l, fs, w, f_plus=-0.6, f_cross=0.4, dt_offset_s=0.002)

        ll_fixed, _ = ring.ringdown_log_likelihood_ratio([det_h_fixed, det_l], m_true, chi_true, modes=((2, 2, 0), (2, 2, 1)))
        ll_cal, _ = ring.ringdown_log_likelihood_ratio([det_h_cal, det_l], m_true, chi_true, modes=((2, 2, 0), (2, 2, 1)))
        # Calibration marginalization absorbs the H1 miscalibration and boosts evidence at the true remnant!
        self.assertGreater(ll_cal, ll_fixed)

        # Two-tone likelihood beats both an iso-frequency degeneracy point and an off-frequency point
        ll_degen, _ = ring.ringdown_log_likelihood_ratio([det_h_cal, det_l], 48.0, 0.30, modes=((2, 2, 0), (2, 2, 1)))
        ll_off_freq, _ = ring.ringdown_log_likelihood_ratio([det_h_cal, det_l], 95.0, 0.30, modes=((2, 2, 0), (2, 2, 1)))
        self.assertGreater(ll_cal, ll_degen + 2.0)
        self.assertGreater(ll_cal, ll_off_freq + 100.0)


class TestPlantedAreaRecoveryG1AndG0(unittest.TestCase):
    """End-to-end planted pre-cut inspiral + excised-gap post-cut ringdown recovery for g = 1.0 and g = 0.0."""

    def _run_planted_case(self, target_g: float, seed: int) -> ring.GrowthPosteriorResult:
        fs = 2048.0
        t_peak = 0.0
        t_pre_end = -0.003
        t_post_start = 0.003
        ring.assert_disjoint_pre_post_gap(t_pre_end, t_post_start, t_peak, min_delta_post_s=0.002)

        n_pre = 160
        n_post = 96
        n_gap = int(round((t_post_start - t_pre_end) * fs))
        m1_true, m2_true = 35.0, 30.0
        chi1_true, chi2_true = 0.0, 0.0
        a_before_true = ring.kerr_horizon_area(m1_true, chi1_true) + ring.kerr_horizon_area(m2_true, chi2_true)
        mf_gr, chif_gr, _ = ring.predict_remnant_uib2016(m1_true, m2_true, chi1_true, chi2_true)
        a_pred_true = ring.kerr_horizon_area(mf_gr, chif_gr)

        a_after_true = a_before_true + target_g * (a_pred_true - a_before_true)
        chi_after_true = chif_gr
        mf_after_true = ring.kerr_mass_from_area(a_after_true, chi_after_true)

        # Real ECEF detector responses & time delay at GW150914 GPS time
        gps = ring.lookup_frozen_event("GW150914").gps_merger_s
        fp_h, fc_h, dt_h = ring.antenna_response_and_delay("H1", ra_rad=1.95, dec_rad=-1.27, psi_rad=0.4, gps_s=gps, ref_detector="H1")
        fp_l, fc_l, dt_l = ring.antenna_response_and_delay("L1", ra_rad=1.95, dec_rad=-1.27, psi_rad=0.4, gps_s=gps, ref_detector="H1")

        # Estimate PSD & ACF from strictly off-source colored AR(2) noise
        phi1, phi2, noise_sig = 0.85, -0.30, 0.35
        off_noise_h = ring.generate_ar2_colored_noise(8192, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed)
        off_noise_l = ring.generate_ar2_colored_noise(8192, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 1)
        _, psd_h = ring.estimate_welch_psd_off_source([off_noise_h], fs, nperseg=1024)
        _, psd_l = ring.estimate_welch_psd_off_source([off_noise_l], fs, nperseg=1024)
        acf_h = ring.psd_to_autocovariance(psd_h, fs, max_lag=n_pre + n_gap + n_post)
        acf_l = ring.psd_to_autocovariance(psd_l, fs, max_lag=n_pre + n_gap + n_post)
        w_pre_h = ring.LevinsonDurbinWhitener(acf_h[:n_pre])
        w_pre_l = ring.LevinsonDurbinWhitener(acf_l[:n_pre])
        w_post_h = ring.LevinsonDurbinWhitener(acf_h[:n_post])
        w_post_l = ring.LevinsonDurbinWhitener(acf_l[:n_post])

        # Plant pre-cut inspiral signals strictly for t <= t_pre_end
        t_pre_h = [t_pre_end - (n_pre - 1 - i) / fs for i in range(n_pre)]
        t_pre_l = [t_pre_end + dt_l - (n_pre - 1 - i) / fs for i in range(n_pre)]
        t_coal = 0.002
        hp_h, hc_h = ring.analytical_inspiral_hp_hc(
            t_pre_h, t_coalescence_s=t_coal, t_cut_s=t_pre_end, m1_msun=m1_true, m2_msun=m2_true, amp_scale=5.0, phi_c=0.4
        )
        hp_l, hc_l = ring.analytical_inspiral_hp_hc(
            [t - dt_l for t in t_pre_l], t_coalescence_s=t_coal, t_cut_s=t_pre_end, m1_msun=m1_true, m2_msun=m2_true, amp_scale=5.0, phi_c=0.4
        )
        full_noise_h = ring.generate_ar2_colored_noise(n_pre + n_gap + n_post, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 10)
        full_noise_l = ring.generate_ar2_colored_noise(n_pre + n_gap + n_post, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=seed + 11)

        d_pre_h = [fp_h * float(hp_h[i]) + fc_h * float(hc_h[i]) + full_noise_h[i] for i in range(n_pre)]
        d_pre_l = [fp_l * float(hp_l[i]) + fc_l * float(hc_l[i]) + full_noise_l[i] for i in range(n_pre)]

        # Plant post-cut Kerr ringdown signals strictly for t >= t_post_start
        cols_h = ring.build_ringdown_basis_columns(n_post, fs, mf_after_true, chi_after_true, f_plus=fp_h, f_cross=fc_h)
        cols_l = ring.build_ringdown_basis_columns(n_post, fs, mf_after_true, chi_after_true, f_plus=fp_l, f_cross=fc_l)
        amp_x, amp_y = 7.5, -4.5
        offset_post = n_pre + n_gap
        d_post_h = [amp_x * float(cols_h[0][i]) + amp_y * float(cols_h[1][i]) + full_noise_h[offset_post + i] for i in range(n_post)]
        d_post_l = [amp_x * float(cols_l[0][i]) + amp_y * float(cols_l[1][i]) + full_noise_l[offset_post + i] for i in range(n_post)]

        # Strictly pre-cut inspiral inference
        pre_dets = [
            ring.DetectorInspiralData("H1", t_pre_h, d_pre_h, w_pre_h, f_plus=fp_h, f_cross=fc_h, dt_offset_s=dt_h),
            ring.DetectorInspiralData("L1", t_pre_l, d_pre_l, w_pre_l, f_plus=fp_l, f_cross=fc_l, dt_offset_s=dt_l),
        ]
        m1_grid = [31.0, 33.0, 35.0, 37.0, 39.0]
        m2_grid = [26.0, 28.0, 30.0, 32.0, 34.0]
        pre_samples = ring.infer_pre_merger_grid(
            pre_dets, t_coalescence_s=t_coal, t_cut_s=t_pre_end, m1_grid_msun=m1_grid, m2_grid_msun=m2_grid
        )

        # Post-cut ringdown inference over (M_f, chi_f) with excised-merger-gap Schur whitener
        best_pre = max(pre_samples, key=lambda s: s.weight)
        hp_hat_h, hc_hat_h = ring.analytical_inspiral_hp_hc(
            t_pre_h, t_coalescence_s=t_coal, t_cut_s=t_pre_end, m1_msun=best_pre.m1_msun, m2_msun=best_pre.m2_msun, amp_scale=5.0, phi_c=0.4
        )
        hp_hat_l, hc_hat_l = ring.analytical_inspiral_hp_hc(
            [t - dt_l for t in t_pre_l], t_coalescence_s=t_coal, t_cut_s=t_pre_end, m1_msun=best_pre.m1_msun, m2_msun=best_pre.m2_msun, amp_scale=5.0, phi_c=0.4
        )
        res_pre_h = [d_pre_h[i] - (fp_h * float(hp_hat_h[i]) + fc_h * float(hc_hat_h[i])) for i in range(n_pre)]
        res_pre_l = [d_pre_l[i] - (fp_l * float(hp_hat_l[i]) + fc_l * float(hc_hat_l[i])) for i in range(n_pre)]
        gap_w_h = ring.JointGapConditionalWhitener(acf_h, n_pre, n_post, n_gap=n_gap)
        gap_w_l = ring.JointGapConditionalWhitener(acf_l, n_pre, n_post, n_gap=n_gap)
        post_dets = [
            ring.DetectorRingdownData("H1", d_post_h, fs, w_post_h, f_plus=fp_h, f_cross=fc_h, pre_residual=res_pre_h, gap_whitener=gap_w_h),
            ring.DetectorRingdownData("L1", d_post_l, fs, w_post_l, f_plus=fp_l, f_cross=fc_l, pre_residual=res_pre_l, gap_whitener=gap_w_l),
        ]
        m_grid = [34.0 + 2.0 * i for i in range(25)]  # 34 .. 82 M_sun
        chi_grid = [0.10 + 0.08 * i for i in range(11)]  # 0.10 .. 0.90
        rd_post = ring.infer_ringdown_grid(post_dets, m_grid, chi_grid, likelihood_mode="zellner")
        return ring.estimate_g_posterior(pre_samples, rd_post, g_min=-1.0, g_max=2.5, n_g=141)

    def test_planted_g_1_and_g_0_unbiased_recovery_and_combination(self) -> None:
        res_g1 = self._run_planted_case(1.0, seed=4100)
        s1_prim = res_g1.primary_summary
        s1_sec = res_g1.secondary_summary
        self.assertLessEqual(s1_prim["q05"], 1.0)
        self.assertGreaterEqual(s1_prim["q95"], 1.0)
        self.assertAlmostEqual(s1_sec["median"], 1.0, delta=0.25)
        self.assertGreater(s1_prim["prob_area_grew"], 0.95)

        res_g0 = self._run_planted_case(0.0, seed=4200)
        s0_prim = res_g0.primary_summary
        s0_sec = res_g0.secondary_summary
        self.assertLessEqual(s0_prim["q05"], 0.0)
        self.assertGreaterEqual(s0_prim["q95"], 0.0)
        self.assertAlmostEqual(s0_sec["median"], 0.0, delta=0.25)
        self.assertLess(s0_prim["prob_exceeds_gr"], 0.05)

        # Verify multi-event combination with mandatory 3-way exclusions
        comb = ring.combine_event_g_posteriors(
            {"GW250114_082203": res_g1, "GW250207_115645": res_g1, "GW240920_124024": res_g1}
        )
        self.assertEqual(comb["all_included"]["n_events"], 3)
        self.assertEqual(comb["without_gw250114"]["n_events"], 2)
        self.assertEqual(comb["without_gw250207"]["n_events"], 2)
        self.assertEqual(comb["without_both_gw250114_and_gw250207"]["n_events"], 1)
        self.assertLess(comb["all_included"]["ci90_width"], s1_prim["ci90_width"])

    def test_strict_pre_cut_truncation_guard(self) -> None:
        with self.assertRaises(ValueError):
            ring.analytical_inspiral_hp_hc(
                [-0.02, -0.01, 0.001], t_coalescence_s=0.005, t_cut_s=0.0, m1_msun=35.0, m2_msun=30.0
            )


class TestIndependentEchoPipeline(unittest.TestCase):
    """Verify 1-bit echo delay, planted r=0.6 detection, E3 N=2000 null calibration, and Gamma_min."""

    def test_1bit_delay_and_line_width_formula(self) -> None:
        t_echo, delta_hz, kappa_hz = ring.echo_delay_and_spacing(68.0, 0.68, alpha=ring.ALPHA_1BIT)
        # GW150914-like detector-frame remnant: t_echo ~ 0.090 s (~1/10 s)
        self.assertGreater(t_echo, 0.08)
        self.assertLess(t_echo, 0.11)
        self.assertAlmostEqual(delta_hz, 1.0 / t_echo, places=10)
        self.assertGreater(kappa_hz, 0.0)

        # Exact line-width lower bound Gamma_min = (Delta / pi) ln(1 / r_95)
        r95 = 0.25
        gamma_min = ring.line_width_lower_bound_hz(delta_hz, r95)
        self.assertAlmostEqual(gamma_min, (delta_hz / math.pi) * math.log(4.0), places=12)
        self.assertEqual(ring.line_width_lower_bound_hz(delta_hz, 1.0), 0.0)

    def test_stretch_gap_guard_fail_closed(self) -> None:
        # Overlapping or < 0.25 s gap MUST fail closed
        with self.assertRaises(ValueError):
            ring.assert_non_overlapping_stretches([(0.0, 0.3), (0.25, 0.55)], min_gap_s=0.25)
        with self.assertRaises(ValueError):
            ring.assert_non_overlapping_stretches([(0.0, 0.3), (0.45, 0.75)], min_gap_s=0.25)
        # Exact >= 0.25 s gap passes
        ring.assert_non_overlapping_stretches([(0.0, 0.3), (0.55, 0.85)], min_gap_s=0.25)

    def test_planted_r06_echo_detection_and_e3_2000_null_calibration(self) -> None:
        fs = 512.0
        n_win = 160  # 0.3125 s covers 3 echoes of ~0.09 s delay
        m_true, chi_true = 68.0, 0.68
        phi1, phi2, noise_sig = 0.65, -0.20, 0.30
        acf = ring.analytic_ar2_acf(n_win, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig)
        whitener = ring.LevinsonDurbinWhitener(acf, use_numpy=True)

        # Pre-peak GR remnant posterior samples (Plan Critic #6: marginalized t_echo)
        remnant_post = [
            (66.5, 0.66, 0.15),
            (67.5, 0.67, 0.25),
            (68.0, 0.68, 0.30),
            (68.8, 0.69, 0.20),
            (69.5, 0.70, 0.10),
        ]
        f_qnm, tau_qnm, _, _ = ring.kerr_qnm_frequency_damping(m_true, chi_true, mode=(2, 2, 0))
        t_echo_true, _, _ = ring.echo_delay_and_spacing(m_true, chi_true, alpha=ring.ALPHA_1BIT)
        primary_amp = 4.0

        # Build 2,000 strictly non-overlapping colored noise stretches with >= 0.25 s gap
        n_bg = 2000
        win_dur_s = n_win / fs
        gap_s = 0.25
        stride_samples = n_win + int(math.ceil(gap_s * fs))
        total_bg_samples = n_bg * stride_samples
        bg_stream = ring.generate_ar2_colored_noise(total_bg_samples, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=5100)
        bg_stretches = [bg_stream[k * stride_samples : k * stride_samples + n_win] for k in range(n_bg)]
        t_base = 2000.0
        bg_intervals = [
            (t_base + k * stride_samples / fs, t_base + k * stride_samples / fs + win_dur_s)
            for k in range(n_bg)
        ]

        # Planted echo with r = 0.6 and arbitrary phase phi = 1.9 rad
        uc, us = ring.build_echo_comb_basis(
            n_win, fs, f_qnm_hz=f_qnm, tau_qnm_s=tau_qnm, t_echo_s=t_echo_true,
            primary_amplitude=primary_amp, r_amp=0.6, n_echoes=3,
        )
        phi_planted = 1.9
        on_noise = ring.generate_ar2_colored_noise(n_win, phi1=phi1, phi2=phi2, innovation_sigma=noise_sig, seed=5200)
        on_planted = [
            math.cos(phi_planted) * float(uc[i]) + math.sin(phi_planted) * float(us[i]) + on_noise[i]
            for i in range(n_win)
        ]

        res = ring.run_independent_echo_search(
            on_planted,
            bg_stretches,
            bg_intervals,
            whitener,
            fs,
            remnant_samples=remnant_post,
            primary_amplitude=primary_amp,
            t_merger_gps=1000.0,
            min_background_stretches=2000,
            min_gap_s=0.25,
            include_appendix_alphas=True,
        )
        p1 = res["primary_1bit"]
        self.assertEqual(p1["n_remnant_posterior_samples"], 5)
        self.assertEqual(p1["n_background_stretches"], 2000)
        # Planted r = 0.6 is strongly detected
        self.assertLess(p1["empirical_p_value"], 0.005)
        self.assertGreater(p1["log_bayes_factor"], 5.0)
        self.assertGreaterEqual(p1["r_95"], 0.55)
        self.assertGreater(p1["gamma_min_hz"], 0.0)
        # E3 calibration: 30..70 per 1,000 => [60, 140] out of 2,000!
        self.assertGreaterEqual(p1["background_n_p_lt_005"], 60)
        self.assertLessEqual(p1["background_n_p_lt_005"], 140)
        # Appendix diagnostics strictly flagged appendix_only=True
        self.assertEqual(len(res["appendix_diagnostics"]), 2)
        for diag in res["appendix_diagnostics"]:
            self.assertTrue(diag["appendix_only"])

        # Pure-stdlib vs NumPy parity check on MarginalizedEchoCombBank
        w_std = ring.LevinsonDurbinWhitener(acf, use_numpy=False)
        bank_std = ring.MarginalizedEchoCombBank(w_std, fs, remnant_post[:2], primary_amplitude=primary_amp, use_numpy=False)
        bank_np = ring.MarginalizedEchoCombBank(whitener, fs, remnant_post[:2], primary_amplitude=primary_amp, use_numpy=True)
        e_std = bank_std.evaluate_window(on_planted)
        e_np = bank_np.evaluate_window(on_planted)
        self.assertAlmostEqual(e_std["log_bayes_factor"], e_np["log_bayes_factor"], places=10)
        self.assertAlmostEqual(e_std["r_95"], e_np["r_95"], places=10)


class TestR5ComparatorCatalogAndCleanRoom(unittest.TestCase):
    """Verify R5 comparator boundary checks, updated catalog metadata, and clean-room firewall."""

    def test_r5_comparator_single_and_batch(self) -> None:
        p1 = {"lo": 0.60, "mid": 1.00, "hi": 1.40}  # width = 0.80, quarter-width = 0.20
        s_ok = {"lo": 0.55, "mid": 1.20, "hi": 1.45}  # |delta| = 0.20 == 0.25 * 0.80 -> PASS
        s_bad = {"lo": 0.65, "mid": 1.201, "hi": 1.55}  # |delta| = 0.201 > 0.20 -> FAIL

        r_ok = ring.compare_r5_agreement(p1, s_ok)
        self.assertTrue(r_ok["passes_r5"])
        self.assertAlmostEqual(r_ok["tolerance"], 0.20, places=12)

        r_bad = ring.compare_r5_agreement(p1, s_bad)
        self.assertFalse(r_bad["passes_r5"])
        self.assertGreater(r_bad["ratio_to_primary_width"], 0.25)

        # 5-loudest batch pass & fail
        prim_5 = {name: (0.6, 1.0, 1.4) for name in ring.LOUDEST_5_EVENT_NAMES}
        sec_5_pass = {name: (0.58, 1.12, 1.42) for name in ring.LOUDEST_5_EVENT_NAMES}
        sec_5_fail = dict(sec_5_pass)
        sec_5_fail[ring.LOUDEST_5_EVENT_NAMES[2]] = (0.8, 1.35, 1.7)

        b_pass = ring.compare_r5_agreement(prim_5, sec_5_pass)
        self.assertTrue(b_pass["all_pass_r5"])
        self.assertEqual(b_pass["n_events"], 5)

        b_fail = ring.compare_r5_agreement(prim_5, sec_5_fail)
        self.assertFalse(b_fail["all_pass_r5"])
        self.assertFalse(b_fail["per_event"][ring.LOUDEST_5_EVENT_NAMES[2]]["passes_r5"])

        # Fail-closed on NaN / inverted interval / missing event
        with self.assertRaises(ValueError):
            ring.compare_r5_agreement((1.4, 1.0, 0.6), (0.6, 1.0, 1.4))
        with self.assertRaises(ValueError):
            ring.compare_r5_agreement((0.6, float("nan"), 1.4), (0.6, 1.0, 1.4))
        with self.assertRaises(KeyError):
            ring.compare_r5_agreement({"A": (0.6, 1.0, 1.4)}, {})

    def test_catalog_plan_critic_updates_and_cleanroom_firewall(self) -> None:
        self.assertEqual(len(ring.FROZEN_EVENTS_27), 27)
        ev190521 = ring.lookup_frozen_event("GW190521_074359")
        self.assertEqual(ev190521.catalog, "GWTC-2.1-confident")
        self.assertEqual(ev190521.gwosc_version_key, "GW190521_074359-v2")
        self.assertAlmostEqual(ev190521.final_mass_source_msun, 72.6, places=2)

        ev250701 = ring.lookup_frozen_event("GW250701_231746")
        self.assertEqual(ev250701.detectors, ("L1",))
        self.assertIn("TRAP7_SINGLE_DETECTOR", ev250701.trap_flags)

        ev200129 = ring.lookup_frozen_event("GW200129_065458")
        self.assertTrue(ev200129.catalog_glitch_in_window)
        self.assertFalse(ev200129.include_in_primary_sum_by_default)
        self.assertEqual(ev200129.exclusion_reason, "CATALOG_GLITCH_IN_ANALYSIS_WINDOW")

        ev250207 = ring.lookup_frozen_event("GW250207_115645")
        self.assertEqual(ev250207.detectors, ("L1", "V1"))
        self.assertFalse(ev250207.include_in_primary_sum_by_default)

        self.assertEqual(ring.second_program_seed(27), 20282600)
        self.assertEqual(ring.EPISTEMIC_METADATA["epistemic_grade_max"], "E3.5")
        self.assertEqual(ring.EPISTEMIC_METADATA["kernel_authority"], 0)

        for blocked in ("ringdown", "surfinBH", "jimgw", "lalsuite", "pycbc", "gwpy", "ripplegw"):
            with self.assertRaises(RuntimeError):
                ring._lazy_import(blocked)


class TestRunR5Stage3Runner(unittest.TestCase):
    """Positive & negative tests for standalone clean-room Stage-3 CLI runner `run_r5.py`."""

    def test_blindness_and_freeze_guards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg = td / "frozen_config.json"
            cfg.write_text(json.dumps({"cut_m": 10.0, "n_tones": 1}), encoding="utf-8")
            bad_cfg = td / "bad_config.json"
            bad_cfg.write_text("{not-valid-json", encoding="utf-8")
            out_p = td / "out.json"
            sha = "0022d8d625eb255ad5300e15642351feebe44d05"

            # 1. Missing --allow-on-source MUST fail closed
            with self.assertRaisesRegex(ValueError, "blindness_guard"):
                run_r5.validate_run_guards(
                    synthetic=False, allow_on_source=False, data_dir=td,
                    frozen_plan_commit=sha, frozen_config=cfg, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=2000,
                )
            rc = run_r5.main(["--data-dir", str(td), "--frozen-plan-commit", sha, "--frozen-config", str(cfg), "--out", str(out_p)])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out_p.exists())

            # 2. --allow-on-source without --frozen-plan-commit or invalid SHA MUST fail closed
            for bad_sha in (None, "", "short", "zzzzzzzz"):
                with self.assertRaisesRegex(ValueError, "frozen_plan_commit"):
                    run_r5.validate_run_guards(
                        synthetic=False, allow_on_source=True, data_dir=td,
                        frozen_plan_commit=bad_sha, frozen_config=cfg, cut_m=10.0, pre_cut_m=0.0,
                        n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=2000,
                    )

            # 3. --allow-on-source without valid --frozen-config MUST fail closed
            with self.assertRaisesRegex(ValueError, "frozen_config"):
                run_r5.validate_run_guards(
                    synthetic=False, allow_on_source=True, data_dir=td,
                    frozen_plan_commit=sha, frozen_config=None, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=2000,
                )
            with self.assertRaisesRegex(ValueError, "invalid_frozen_config_json"):
                run_r5.validate_run_guards(
                    synthetic=False, allow_on_source=True, data_dir=td,
                    frozen_plan_commit=sha, frozen_config=bad_cfg, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=2000,
                )

            # 4. Conflicting --synthetic and --allow-on-source MUST fail closed
            with self.assertRaisesRegex(ValueError, "conflicting_flags"):
                run_r5.validate_run_guards(
                    synthetic=True, allow_on_source=True, data_dir=None,
                    frozen_plan_commit=None, frozen_config=None, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=0,
                )

            # 5. Real-data off-source margin < 64 s and 0 < n_e3 < 2000 MUST fail closed
            with self.assertRaisesRegex(ValueError, "off_source_margin_too_small"):
                run_r5.validate_run_guards(
                    synthetic=False, allow_on_source=True, data_dir=td,
                    frozen_plan_commit=sha, frozen_config=cfg, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=32.0, n_e3=2000,
                )
            with self.assertRaisesRegex(ValueError, "e3_too_few_real_stretches"):
                run_r5.validate_run_guards(
                    synthetic=False, allow_on_source=True, data_dir=td,
                    frozen_plan_commit=sha, frozen_config=cfg, cut_m=10.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=500,
                )

            # 6. Negative cut_m or invalid n_tones MUST fail closed
            with self.assertRaisesRegex(ValueError, "invalid_cut_m"):
                run_r5.validate_run_guards(
                    synthetic=True, allow_on_source=False, data_dir=None,
                    frozen_plan_commit=None, frozen_config=None, cut_m=-1.0, pre_cut_m=0.0,
                    n_tones=1, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=0,
                )

            # 7. Valid real-data guard configuration passes validation
            info = run_r5.validate_run_guards(
                synthetic=False, allow_on_source=True, data_dir=td,
                frozen_plan_commit=sha, frozen_config=cfg, cut_m=10.0, pre_cut_m=0.0,
                n_tones=2, gw250207_option="option_b", off_source_margin_s=64.0, n_e3=2000,
            )
            self.assertEqual(info["mode"], "real_gwosc")
            self.assertTrue(info["on_source_unlocked"])
            self.assertEqual(info["frozen_config_basename"], "frozen_config.json")
            self.assertEqual(len(info["frozen_config_sha256"]), 64)

    def test_dqmask_injmask_vetoes_and_optional_synthetic_hdf5(self) -> None:
        dq_names = ["DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3"]
        inj_names = ["NO_CBC_HW_INJ", "NO_BURST_HW_INJ", "NO_DETCHAR_HW_INJ"]
        # Bit 3 (CBC_CAT3) unpopulated (0 everywhere) to emulate O4 files; sec 2 fails CBC_CAT2, sec 5 has CBC HW inj
        dq_mask = [0b0111, 0b0111, 0b0011, 0b0111, 0b0111, 0b0111, 0b0111, 0b0111]
        inj_mask = [0b0111, 0b0111, 0b0111, 0b0111, 0b0111, 0b0110, 0b0111, 0b0111]

        vetoes, summary = run_r5.compute_mask_veto_intervals(
            1000.0, 8 * 64, 64.0,
            dq_mask=dq_mask, dq_shortnames=dq_names,
            inj_mask=inj_mask, inj_shortnames=inj_names,
            nonfinite_seconds=[7],
        )
        self.assertTrue(summary["dq_present"])
        self.assertTrue(summary["inj_present"])
        self.assertEqual(summary["dq_checked_bits"], ["DATA", "CBC_CAT1", "CBC_CAT2"])
        self.assertEqual(summary["dq_vetoed_seconds"], 1)
        self.assertEqual(summary["inj_vetoed_seconds"], 1)
        self.assertEqual(vetoes, [(1002.0, 1003.0), (1005.0, 1006.0), (1007.0, 1008.0)])

        # Optional synthetic HDF5 test (NEVER touches any real GWOSC file)
        h5py = ring._lazy_import("h5py")
        np = ring._get_numpy(True)
        if h5py is not None and np is not None:
            with tempfile.TemporaryDirectory() as tmp:
                h5_path = Path(tmp) / "H-H1_SYNTH_4_V1-1000-8.hdf5"
                arr = np.zeros(8 * 64, dtype=np.float64)
                arr[7 * 64 + 3] = float("nan")
                with h5py.File(h5_path, "w") as f:
                    ds = f.create_dataset("strain/Strain", data=arr)
                    ds.attrs["Xstart"] = 1000.0
                    ds.attrs["Xspacing"] = 1.0 / 64.0
                    ds_dq = f.create_dataset("quality/simple/DQmask", data=np.array(dq_mask, dtype=np.int32))
                    ds_dq.attrs["Xstart"] = 1000.0
                    ds_dq.attrs["Xspacing"] = 1.0
                    f.create_dataset("quality/simple/DQShortnames", data=np.array([s.encode() for s in dq_names]))
                    ds_inj = f.create_dataset("quality/injections/Injmask", data=np.array(inj_mask, dtype=np.int32))
                    ds_inj.attrs["Xstart"] = 1000.0
                    ds_inj.attrs["Xspacing"] = 1.0
                    f.create_dataset("quality/injections/InjShortnames", data=np.array([s.encode() for s in inj_names]))
                good_sha = run_r5._sha256_file(h5_path)
                st_clean, fs_out, t0_out, vet_out, msum = run_r5.load_gwosc_hdf5_with_masks(
                    h5_path, expected_sha256=good_sha
                )
                self.assertEqual(fs_out, 64.0)
                self.assertEqual(t0_out, 1000.0)
                self.assertEqual(vet_out, [(1002.0, 1003.0), (1005.0, 1006.0), (1007.0, 1008.0)])
                self.assertTrue(bool(np.all(np.isfinite(st_clean))))
                self.assertEqual(msum["nonfinite_vetoed_seconds"], 1)

                with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
                    run_r5.load_gwosc_hdf5_with_masks(h5_path, expected_sha256="0" * 64)

    def test_single_detector_zenith_and_detector_options(self) -> None:
        ev_230814 = ring.lookup_frozen_event("GW230814")
        ra, dec, psi = run_r5.detector_zenith_sky("L1", ev_230814.gps_merger_s)
        fp, fx, dt = ring.antenna_response_and_delay(
            "L1", ra_rad=ra, dec_rad=dec, psi_rad=psi, gps_s=ev_230814.gps_merger_s, ref_detector="L1"
        )
        self.assertAlmostEqual(dt, 0.0, places=12)
        self.assertGreater(fp * fp + fx * fx, 0.99)

        # Verify GW250207 option_b vs option_a detector & calibration policy
        ev_250207 = ring.lookup_frozen_event("GW250207")
        dets_b, _, _, inc_b, flags_b = run_r5._resolve_event_detectors_and_cal(ev_250207, "option_b")
        self.assertEqual(dets_b, ("L1", "V1"))
        self.assertFalse(inc_b)
        self.assertIn("TRAP4_H1_CALIBRATION_UNCERTAIN", flags_b)

        dets_a, raw_a, _, inc_a, _ = run_r5._resolve_event_detectors_and_cal(ev_250207, "option_a")
        self.assertEqual(set(dets_a), {"H1", "L1", "V1"})
        self.assertTrue(inc_a)
        self.assertAlmostEqual(raw_a["H1"][0], 0.20, places=6)
        self.assertAlmostEqual(raw_a["H1"][1], math.radians(20.0), places=6)

    def test_cli_synthetic_end_to_end_and_decoupled_r5_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            out_blind = td / "r5_blind.json"
            out_agree = td / "r5_agree.json"
            out_opt_a = td / "r5_opt_a_2tone.json"
            out_g0 = td / "r5_g0.json"

            # 1. Run full 6-event synthetic suite (GW150914 rehearsal + 5 loudest) WITHOUT primary receipt
            rc = run_r5.main([
                "--synthetic",
                "--synthetic-target-g", "1.0",
                "--cut-m", "10.0",
                "--n-tones", "1",
                "--gw250207-option", "option_b",
                "--n-e3", "20",
                "--out", str(out_blind),
            ])
            self.assertEqual(rc, 0)
            raw_blind = out_blind.read_text(encoding="utf-8")
            assert_zero_pii(raw_blind, context="test_r5_blind")
            blind = json.loads(raw_blind)

            self.assertEqual(blind["epistemic_grade"], "E0")
            self.assertEqual(blind["kernel_authority"], 0)
            self.assertTrue(blind["computed_not_proved"])
            self.assertFalse(blind["on_source_data_opened"])
            self.assertIn("Gravitational Wave Open Science Center (gwosc.org)", blind["gwosc_credit_line"])
            self.assertIsNone(blind["r5_comparison"])
            self.assertEqual(set(blind["events"].keys()), set(run_r5.DEFAULT_R5_EVENT_ORDER))

            # Verify GW230814 used single-detector zenith and GW250207 used L1+V1 excluded from primary sum
            self.assertEqual(blind["events"]["GW230814_230901"]["sky_and_timing"]["method"], "single_detector_zenith")
            self.assertEqual(blind["events"]["GW230814_230901"]["active_detectors"], ["L1"])
            self.assertEqual(blind["events"]["GW250207_115645"]["active_detectors"], ["L1", "V1"])
            self.assertFalse(blind["events"]["GW250207_115645"]["include_in_primary_sum"])
            self.assertEqual(blind["combined_g_primary_prior"]["all_included"]["n_events"], 5)

            # Combined 90% CI recovers planted g = 1.0 cleanly under both spin priors
            c_prim = blind["combined_g_primary_prior"]["all_included"]
            c_sec = blind["combined_g_secondary_prior"]["all_included"]
            self.assertLessEqual(c_prim["q05"], 1.0)
            self.assertGreaterEqual(c_prim["q95"], 1.0)
            self.assertLessEqual(c_sec["q05"], 1.0)
            self.assertGreaterEqual(c_sec["q95"], 1.0)

            # Independent multi-detector arrival delays match planted truth (not hardcoded!)
            for cname in ("GW150914", "GW240920_124024", "GW250207_115645", "GW250114_082203"):
                rec = blind["events"][cname]
                st = rec["sky_and_timing"]
                tr = rec["data_provenance"]["planted_truth"]
                self.assertEqual(st["method"], "whitened_analytic_xcorr_triangulation")
                for det in rec["active_detectors"]:
                    self.assertLess(abs(st["dt_model_s"][det] - tr["dt_true_s"][det]), 0.001)

            # 2. Post-hoc decoupled --primary-receipt comparison (positive + negative + exact invariance)
            prim_agree = {
                "events": {
                    cname: {
                        "lo": rec["g_primary"]["q05"],
                        "mid": rec["g_primary"]["median"] + 0.05 * rec["g_primary"]["ci90_width"],
                        "hi": rec["g_primary"]["q95"],
                    }
                    for cname, rec in blind["events"].items()
                }
            }
            prim_agree_p = td / "primary_agree.json"
            prim_agree_p.write_text(json.dumps(prim_agree), encoding="utf-8")

            rc_a = run_r5.main([
                "--synthetic", "--synthetic-target-g", "1.0", "--cut-m", "10.0", "--n-tones", "1",
                "--gw250207-option", "option_b", "--n-e3", "20",
                "--primary-receipt", str(prim_agree_p), "--out", str(out_agree),
            ])
            self.assertEqual(rc_a, 0)
            raw_agree = out_agree.read_text(encoding="utf-8")
            assert_zero_pii(raw_agree, context="test_r5_agree")
            agree = json.loads(raw_agree)
            # Independent posteriors MUST be bit-for-bit identical regardless of --primary-receipt
            self.assertEqual(agree["events"], blind["events"])
            self.assertTrue(agree["r5_comparison"]["decoupled_post_hoc_read"])
            self.assertTrue(agree["r5_comparison"]["loudest_5_complete"])
            self.assertTrue(agree["r5_comparison"]["loudest_5"]["all_pass_r5"])

            prim_disagree = json.loads(json.dumps(prim_agree))
            prim_disagree["events"]["GW250114_082203"]["mid"] += 0.60 * (
                prim_disagree["events"]["GW250114_082203"]["hi"] - prim_disagree["events"]["GW250114_082203"]["lo"]
            )
            prim_disagree_p = td / "primary_disagree.json"
            prim_disagree_p.write_text(json.dumps(prim_disagree), encoding="utf-8")

            disagree = run_r5.attach_r5_primary_comparison(json.loads(raw_blind), prim_disagree_p)
            self.assertEqual(disagree["events"], blind["events"])
            self.assertFalse(disagree["r5_comparison"]["loudest_5"]["all_pass_r5"])
            self.assertFalse(disagree["r5_comparison"]["loudest_5"]["per_event"]["GW250114_082203"]["passes_r5"])

            # 3. Verify GW250207 option_a + 2-tone mode works cleanly
            rc_oa = run_r5.main([
                "--synthetic", "--events", "GW250207", "--cut-m", "5.0", "--n-tones", "2",
                "--gw250207-option", "option_a", "--n-e3", "0", "--out", str(out_opt_a),
            ])
            self.assertEqual(rc_oa, 0)
            opt_a = json.loads(out_opt_a.read_text(encoding="utf-8"))
            ev_oa = opt_a["events"]["GW250207_115645"]
            self.assertEqual(set(ev_oa["active_detectors"]), {"H1", "L1", "V1"})
            self.assertTrue(ev_oa["include_in_primary_sum"])
            self.assertEqual(ev_oa["ringdown"]["modes"], [[2, 2, 0], [2, 2, 1]])
            self.assertTrue(ev_oa["echo"]["e3_skipped"])

            # 4. Verify planted g = 0.0 null-growth synthetic recovery via CLI
            rc_g0 = run_r5.main([
                "--synthetic", "--synthetic-target-g", "0.0",
                "--events", "GW150914,GW230814,GW250114", "--cut-m", "10.0", "--n-tones", "1",
                "--n-e3", "0", "--out", str(out_g0),
            ])
            self.assertEqual(rc_g0, 0)
            g0 = json.loads(out_g0.read_text(encoding="utf-8"))
            c_g0 = g0["combined_g_primary_prior"]["all_included"]
            self.assertLessEqual(c_g0["q05"], 0.0)
            self.assertGreaterEqual(c_g0["q95"], 0.0)


if __name__ == "__main__":
    unittest.main()
