"""Unit and calibration tests for Round 9 RING-AFTER (`qnm.py`, `ringdown_grid.py`, `echo.py`).

Designed to pass under BOTH bare Python standard library (zero third-party imports)
and accelerated NumPy execution on CPU (< 2 GB RAM, single-threaded BLAS safe).
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import time
import unittest

from campaigns.c2_lvk_kerr_area import G_MSUN_OVER_C2_KM as C2_G_MSUN_OVER_C2_KM
from campaigns.c2_lvk_kerr_area import kerr_area_physical_km2 as c2_kerr_area_physical_km2
from campaigns.gw250114_disjoint_area import kerr_area_geom_msun2 as gw250114_kerr_area_geom_msun2
from campaigns.r9_ring.echo import (
    EchoPrimarySpec,
    RingWatchEmitter,
    assert_non_overlapping_stretches,
    empirical_pvalue_from_background,
    evaluate_echo_all_step_sizes,
    evaluate_echo_likelihood,
    evaluate_echo_marginalized_over_remnant,
    format_watch_line,
    precompute_echo_basis,
    run_e1_detection_calibration,
    run_e2_upper_limit_coverage,
    run_e3_noise_stretch_calibration,
    synthesize_echo_train_strain,
    test_catalog_pvalue_uniformity,
)
from campaigns.r9_ring.qnm import (
    ALPHA_1BIT,
    ALPHA_3BIT,
    ALPHA_8PI,
    G_MSUN_OVER_C2_KM,
    G_MSUN_OVER_C3_S,
    area_growth_ratio_g,
    echo_delay_s,
    echo_delays_all_steps,
    echo_ratio_from_line_width,
    echo_spacing_hz,
    kerr_area_geom_msun2,
    kerr_area_km2,
    kerr_mass_from_area_geom,
    kerr_mass_from_area_km2,
    kerr_qnm_dimensionless,
    kerr_qnm_dimensionless_array,
    kerr_qnm_physical,
    kerr_surface_gravity_geom,
    kerr_surface_gravity_si,
    line_width_lower_bound_hz,
    line_width_over_spacing_lower_bound,
    solve_kerr_qnm_leaver,
)
from campaigns.r9_ring.ringdown_grid import (
    DetectorData,
    PlantedCutEval,
    RingdownGridConfig,
    _py_cholesky,
    _py_solve_lower_vec,
    apply_r4_planted_mistake,
    assert_grid_below_nyquist,
    combine_hierarchical_g,
    compute_area_posterior,
    compute_excised_gap_samples,
    compute_growth_ratio_g_posterior,
    compute_schur_coupled_g_posterior,
    condition_post_on_pre,
    estimate_acf_from_timeseries,
    estimate_t_peak_deterministic,
    evaluate_grid_with_calibration_marginalization,
    evaluate_ringdown_grid,
    marginalize_linear_amplitudes,
    marginalize_linear_amplitudes_zellner,
    scale_ringdown_amplitudes_to_snr,
    select_cut_time_and_tones,
    summarize_catalog_g,
    synthesize_ringdown_strain,
    synthesize_tapered_gap_signal,
    toeplitz_covariance,
)


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _ar1_acf(sigma2: float, rho: float, n: int) -> list[float]:
    return [sigma2 * (rho ** k) for k in range(n)]


def _lorentzian_osc_acf(sigma2: float, decay_per_sample: float, freq_rad_per_sample: float, n: int) -> list[float]:
    """Stationary damped-cosine ACF `sigma^2 * exp(-a k) * cos(w0 k)` (strictly positive definite)."""
    return [sigma2 * math.exp(-decay_per_sample * k) * math.cos(freq_rad_per_sample * k) for k in range(n)]


def _sample_gaussian_from_acf(acf: list[float], n: int, rng: random.Random) -> list[float]:
    cov = toeplitz_covariance(acf, n, use_numpy=False)
    L = _py_cholesky(cov)
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    return [sum(L[i][j] * z[j] for j in range(i + 1)) for i in range(n)]


class TestQnmAndHorizonGeometry(unittest.TestCase):
    """Verify Kerr QNM frequencies, damping times, horizon areas, surface gravity, and echo delays."""

    def test_unit_constants_consistent_with_c2_and_gw250114(self) -> None:
        self.assertAlmostEqual(G_MSUN_OVER_C3_S, 4.9254909476412675e-6, places=18)
        self.assertAlmostEqual(G_MSUN_OVER_C2_KM, 1.476625038050125, places=14)
        self.assertEqual(G_MSUN_OVER_C2_KM, C2_G_MSUN_OVER_C2_KM)
        self.assertEqual(kerr_area_geom_msun2(68.0, 0.68), gw250114_kerr_area_geom_msun2(68.0, 0.68))
        self.assertEqual(kerr_area_km2(68.0, 0.68), c2_kerr_area_physical_km2(68.0, 0.68))

    def test_schwarzschild_and_kerr_qnm_benchmarks(self) -> None:
        q220_0 = kerr_qnm_dimensionless(0.0, l=2, m=2, n=0)
        self.assertAlmostEqual(q220_0.m_omega, 0.3736716844, places=7)
        self.assertAlmostEqual(q220_0.m_over_tau, 0.0889623157, places=7)
        self.assertAlmostEqual(q220_0.tau_over_m, 1.0 / 0.0889623157, places=6)

        q221_0 = kerr_qnm_dimensionless(0.0, l=2, m=2, n=1)
        self.assertAlmostEqual(q221_0.m_omega, 0.3467109969, places=7)
        self.assertAlmostEqual(q221_0.m_over_tau, 0.2739148753, places=7)

        q220_68 = kerr_qnm_dimensionless(0.68, l=2, m=2, n=0)
        self.assertAlmostEqual(q220_68.m_omega, 0.5239751043, places=6)
        self.assertAlmostEqual(q220_68.m_over_tau, 0.0815126236, places=6)

        q221_68 = kerr_qnm_dimensionless(0.68, l=2, m=2, n=1)
        self.assertAlmostEqual(q221_68.m_omega, 0.5119411472, places=6)
        self.assertAlmostEqual(q221_68.m_over_tau, 0.2465285751, places=6)

    def test_chebyshev_matches_exact_leaver_across_full_spin_range(self) -> None:
        test_spins = (0.0, 0.25, 0.5, 0.68, 0.85, 0.95, 0.99)
        for n_ov in (0, 1):
            for chi in test_spins:
                fast = kerr_qnm_dimensionless(chi, l=2, m=2, n=n_ov)
                exact_w, exact_g, _ = solve_kerr_qnm_leaver(chi, l=2, m=2, n=n_ov, n_terms=500)
                self.assertLess(abs(fast.m_omega - exact_w), 1e-8, msg=f"n={n_ov}, chi={chi}")
                self.assertLess(abs(fast.m_over_tau - exact_g), 1e-8, msg=f"n={n_ov}, chi={chi}")

        # Verify vectorized array helper matches scalar in both stdlib and NumPy modes
        mw_py, mg_py = kerr_qnm_dimensionless_array(test_spins, l=2, m=2, n=0, use_numpy=False)
        mw_np, mg_np = kerr_qnm_dimensionless_array(test_spins, l=2, m=2, n=0, use_numpy=True)
        for i, chi in enumerate(test_spins):
            ref = kerr_qnm_dimensionless(chi, l=2, m=2, n=0)
            self.assertAlmostEqual(float(mw_py[i]), ref.m_omega, places=12)
            self.assertAlmostEqual(float(mg_py[i]), ref.m_over_tau, places=12)
            self.assertAlmostEqual(float(mw_np[i]), ref.m_omega, places=12)
            self.assertAlmostEqual(float(mg_np[i]), ref.m_over_tau, places=12)

    def test_horizon_area_surface_gravity_echo_delay_and_gamma_bound(self) -> None:
        # Inverse mass round-trip in both geometric and physical km^2 units
        for mass, chi in ((35.0, 0.0), (68.0, 0.68), (120.0, 0.95)):
            ag = kerr_area_geom_msun2(mass, chi)
            ak = kerr_area_km2(mass, chi)
            self.assertAlmostEqual(kerr_mass_from_area_geom(ag, chi), mass, places=11)
            self.assertAlmostEqual(kerr_mass_from_area_km2(ak, chi), mass, places=11)

        # GW150914-like remnant (M_det ~ 68 M_sun, chi ~ 0.68): 1-bit echo delay ~ 0.090 s (~0.1 s)
        t_1bit = echo_delay_s(68.0, 0.68, alpha=ALPHA_1BIT)
        self.assertGreater(t_1bit, 0.08)
        self.assertLess(t_1bit, 0.11)
        delays = echo_delays_all_steps(68.0, 0.68)
        self.assertAlmostEqual(delays["1bit"]["t_echo_s"] / delays["3bit"]["t_echo_s"], 3.0, places=12)
        self.assertAlmostEqual(
            delays["1bit"]["t_echo_s"] / delays["8pi"]["t_echo_s"],
            ALPHA_8PI / ALPHA_1BIT,
            places=12,
        )
        self.assertAlmostEqual(echo_spacing_hz(68.0, 0.68), 1.0 / t_1bit, places=12)
        self.assertGreater(kerr_surface_gravity_geom(68.0, 0.0), kerr_surface_gravity_geom(68.0, 0.9))
        self.assertGreater(kerr_surface_gravity_si(68.0, 0.68), 0.0)

        # Exact Gamma_min = (Delta / pi) * ln(1 / r) round-trip
        for r_lim in (0.05, 0.25, 0.6, 0.9):
            g_min = line_width_lower_bound_hz(r_lim, t_1bit)
            expected = ((1.0 / t_1bit) / math.pi) * math.log(1.0 / r_lim)
            self.assertAlmostEqual(g_min, expected, places=13)
            self.assertAlmostEqual(echo_ratio_from_line_width(g_min, t_1bit), r_lim, places=12)
            self.assertAlmostEqual(
                line_width_over_spacing_lower_bound(r_lim), math.log(1.0 / r_lim) / math.pi, places=13
            )

        # Growth ratio g and physical QNM sanity
        self.assertAlmostEqual(area_growth_ratio_g(200.0, 120.0, 200.0), 1.0, places=12)
        self.assertAlmostEqual(area_growth_ratio_g(120.0, 120.0, 200.0), 0.0, places=12)
        qp = kerr_qnm_physical(68.0, 0.68, l=2, m=2, n=0)
        self.assertGreater(qp.freq_hz, 240.0)
        self.assertLess(qp.freq_hz, 260.0)
        self.assertGreater(qp.tau_s, 0.0038)
        self.assertLess(qp.tau_s, 0.0045)

        # Fail-closed validation checks
        with self.assertRaises(ValueError):
            kerr_qnm_dimensionless(1.01)
        with self.assertRaises(ValueError):
            kerr_area_geom_msun2(-5.0, 0.5)
        with self.assertRaises(ValueError):
            line_width_lower_bound_hz(1.0, t_1bit)
        with self.assertRaises(ValueError):
            line_width_lower_bound_hz(0.0, t_1bit)
        with self.assertRaises(ValueError):
            area_growth_ratio_g(150.0, 200.0, 180.0)


class TestRingdownGridAndTraps(unittest.TestCase):
    """Verify exact linear-amplitude grid, Trap 1 conditioning, Trap 3, Trap 4, R4, and hierarchical g."""

    def test_analytic_marginalization_matches_direct_2d_quadrature(self) -> None:
        # Verify exact integral int exp(-0.5*(theta^T F theta - 2 b^T theta)) N(theta; 0, sigma^2 I) dtheta
        gram = [[14.5, 3.2], [3.2, 9.8]]
        rhs = [7.4, -4.1]
        sigmas = (1.3, 0.85)
        res_py = marginalize_linear_amplitudes(gram, rhs, sigmas, log_l0=-12.5, use_numpy=False)
        res_np = marginalize_linear_amplitudes(gram, rhs, sigmas, log_l0=-12.5, use_numpy=True)
        self.assertAlmostEqual(res_py.log_z, res_np.log_z, places=12)
        self.assertAlmostEqual(res_py.log_bf, res_np.log_bf, places=12)

        # Direct 2D midpoint quadrature over [-6, 6]^2 around MAP
        m0, m1 = res_py.map_amplitudes
        n_q = 65
        span = 3.5
        step = (2.0 * span) / n_q
        inv_s0 = 1.0 / (sigmas[0] * sigmas[0])
        inv_s1 = 1.0 / (sigmas[1] * sigmas[1])
        prior_norm = -math.log(2.0 * math.pi * sigmas[0] * sigmas[1])
        log_terms: list[float] = []
        for i in range(n_q):
            t0 = m0 - span + (i + 0.5) * step
            for j in range(n_q):
                t1 = m1 - span + (j + 0.5) * step
                quad_l = 0.5 * (gram[0][0] * t0 * t0 + 2.0 * gram[0][1] * t0 * t1 + gram[1][1] * t1 * t1)
                lin_l = rhs[0] * t0 + rhs[1] * t1
                log_p = prior_norm - 0.5 * (t0 * t0 * inv_s0 + t1 * t1 * inv_s1)
                log_terms.append(lin_l - quad_l + log_p + 2.0 * math.log(step))
        m_max = max(log_terms)
        log_bf_num = m_max + math.log(sum(math.exp(v - m_max) for v in log_terms))
        self.assertAlmostEqual(res_py.log_bf, log_bf_num, places=7)

    def test_synthetic_1tone_and_2tone_recovery_white_and_colored_noise(self) -> None:
        fs = 2048.0
        n_post = 80
        times = [i / fs for i in range(n_post)]
        m_true, chi_true = 68.0, 0.68
        # Two-detector network with distinct arrival delays and antenna projections
        dt_h1, dt_l1 = 0.0, 0.0069
        fp_h1, fx_h1 = 0.72, -0.35
        fp_l1, fx_l1 = -0.64, 0.48
        sigma_n = 0.06

        # 1-tone recovery in white noise (and colored damped-cosine noise)
        amps_1t = (1.0, -0.4)
        for colored in (False, True):
            acf = (
                _lorentzian_osc_acf(sigma_n * sigma_n, 0.08, 0.45, n_post)
                if colored
                else [sigma_n * sigma_n] + [0.0] * (n_post - 1)
            )
            rng = random.Random(101 if colored else 100)
            dets: list[DetectorData] = []
            for name, dt_d, fp, fx in (("H1", dt_h1, fp_h1, fx_h1), ("L1", dt_l1, fp_l1, fx_l1)):
                t_d = [dt_d + t for t in times]
                sig = synthesize_ringdown_strain(
                    t_d, m_true, chi_true, ((2, 2, 0),), amps_1t,
                    f_plus=fp, f_cross=fx, t_start_s=dt_d, polarization_mode="circular", use_numpy=False
                )
                noise = _sample_gaussian_from_acf(acf, n_post, rng)
                dets.append(
                    DetectorData(
                        name=name, sample_rate_hz=fs, t_start_s=dt_d,
                        strain_post=[sig[i] + noise[i] for i in range(n_post)],
                        acf=acf, f_plus=fp, f_cross=fx, time_delay_s=dt_d,
                    )
                )
            cfg = RingdownGridConfig(
                mass_grid_msun=[52.0 + 2.0 * i for i in range(17)],  # 52..84
                spin_grid=[0.10 + 0.08 * i for i in range(11)],  # 0.10..0.90
                modes=((2, 2, 0),),
                polarization_mode="circular",
                amplitude_prior_sigma=2.0,
                t_ref_geocenter_s=0.0,
                use_numpy=True,
            )
            res = evaluate_ringdown_grid(dets, cfg)
            self.assertGreater(res.best_log_bf, 80.0)
            self.assertGreater(res.best_snr, 15.0)
            area_post = compute_area_posterior(res, spin_prior="uniform", units="geom_msun2")
            area_true = kerr_area_geom_msun2(m_true, chi_true)
            self.assertLess(abs(area_post["area_median"] - area_true) / area_true, 0.12)

        # 2-tone recovery in colored noise with strong overtone (2,2,1)
        acf_col = _lorentzian_osc_acf(0.04 * 0.04, 0.10, 0.40, n_post)
        rng2 = random.Random(2027)
        amps_2t = (1.0, -0.3, 1.4, 0.8)  # strong (2,2,1) overtone at t=0
        dets_2t: list[DetectorData] = []
        for name, dt_d, fp, fx in (("H1", dt_h1, fp_h1, fx_h1), ("L1", dt_l1, fp_l1, fx_l1)):
            t_d = [dt_d + t for t in times]
            sig = synthesize_ringdown_strain(
                t_d, m_true, chi_true, ((2, 2, 0), (2, 2, 1)), amps_2t,
                f_plus=fp, f_cross=fx, t_start_s=dt_d, polarization_mode="circular", use_numpy=False
            )
            noise = _sample_gaussian_from_acf(acf_col, n_post, rng2)
            dets_2t.append(
                DetectorData(
                    name=name, sample_rate_hz=fs, t_start_s=dt_d,
                    strain_post=[sig[i] + noise[i] for i in range(n_post)],
                    acf=acf_col, f_plus=fp, f_cross=fx, time_delay_s=dt_d,
                )
            )
        m_grid = [56.0 + 3.0 * i for i in range(9)]
        c_grid = [0.20 + 0.12 * i for i in range(7)]
        res_1t = evaluate_ringdown_grid(
            dets_2t,
            RingdownGridConfig(
                mass_grid_msun=m_grid, spin_grid=c_grid, modes=((2, 2, 0),),
                polarization_mode="circular", amplitude_prior_sigma=2.5, use_numpy=True,
            ),
        )
        res_2t = evaluate_ringdown_grid(
            dets_2t,
            RingdownGridConfig(
                mass_grid_msun=m_grid, spin_grid=c_grid, modes=((2, 2, 0), (2, 2, 1)),
                polarization_mode="circular", amplitude_prior_sigma=2.5, use_numpy=True,
            ),
        )
        # 2-tone model strongly outperforms 1-tone when a loud overtone is present
        self.assertGreater(res_2t.best_log_bf, res_1t.best_log_bf + 20.0)
        self.assertLessEqual(abs(res_2t.best_mass_msun - m_true), 6.0)

    def test_pure_python_and_numpy_grid_paths_agree_exactly(self) -> None:
        fs = 2048.0
        n_post, n_pre = 24, 16
        acf = _ar1_acf(0.05 * 0.05, 0.85, n_pre + n_post + 4)
        rng = random.Random(77)
        joint = _sample_gaussian_from_acf(acf, n_pre + n_post, rng)
        r_pre = joint[:n_pre]
        n_post_vec = joint[n_pre:]
        times = [i / fs for i in range(n_post)]
        sig = synthesize_ringdown_strain(
            times, 65.0, 0.65, ((2, 2, 0),), (0.8, 0.2, -0.3, 0.5),
            f_plus=0.8, f_cross=0.4, polarization_mode="elliptical", use_numpy=False
        )
        det = DetectorData(
            name="H1", sample_rate_hz=fs, t_start_s=0.0,
            strain_post=[sig[i] + n_post_vec[i] for i in range(n_post)],
            acf=acf, f_plus=0.8, f_cross=0.4, residual_pre=r_pre,
        )
        cfg_py = RingdownGridConfig(
            mass_grid_msun=[55.0, 65.0, 75.0],
            spin_grid=[0.3, 0.65, 0.9],
            modes=((2, 2, 0),),
            polarization_mode="elliptical",
            amplitude_prior_sigma=2.0,
            use_joint_conditioning=True,
            use_numpy=False,
        )
        cfg_np = RingdownGridConfig(
            mass_grid_msun=[55.0, 65.0, 75.0],
            spin_grid=[0.3, 0.65, 0.9],
            modes=((2, 2, 0),),
            polarization_mode="elliptical",
            amplitude_prior_sigma=2.0,
            use_joint_conditioning=True,
            use_numpy=True,
        )
        res_py = evaluate_ringdown_grid([det], cfg_py)
        res_np = evaluate_ringdown_grid([det], cfg_np)
        self.assertAlmostEqual(res_py.log_l0, res_np.log_l0, places=10)
        for im in range(3):
            for ic in range(3):
                self.assertAlmostEqual(
                    float(res_py.log_z_grid[im][ic]), float(res_np.log_z_grid[im][ic]), places=10
                )
                self.assertAlmostEqual(
                    float(res_py.snr_grid[im][ic]), float(res_np.snr_grid[im][ic]), places=10
                )

    def test_trap1_joint_conditioning_exact_chain_rule_and_colored_noise_impact(self) -> None:
        # 1. Exact Gaussian chain rule: log p(r_pre) + log p(y_post | r_pre) == log p([r_pre, y_post])
        n_pre, n_post = 20, 24
        for gap in (0, 4):
            acf = _ar1_acf(1.0, 0.95, n_pre + gap + n_post + 2)
            rng = random.Random(300 + gap)
            full_len = n_pre + gap + n_post
            full_sample = _sample_gaussian_from_acf(acf, full_len, rng)
            r_pre = full_sample[:n_pre]
            y_post = full_sample[n_pre + gap :]

            cond = condition_post_on_pre(
                y_post, acf, r_pre, gap_samples=gap, use_joint_conditioning=True, use_numpy=False
            )
            # Joint log p of the observed subset (pre union post)
            idx_obs = list(range(n_pre)) + list(range(n_pre + gap, full_len))
            sub_cov = [[acf[abs(a - b)] for b in idx_obs] for a in idx_obs]
            L_joint = _py_cholesky(sub_cov)
            w_joint = _py_solve_lower_vec(L_joint, r_pre + y_post)
            logp_joint = -0.5 * (
                sum(v * v for v in w_joint)
                + 2.0 * sum(math.log(L_joint[i][i]) for i in range(len(idx_obs)))
                + len(idx_obs) * math.log(2.0 * math.pi)
            )
            L_pre = _py_cholesky(toeplitz_covariance(acf, n_pre, use_numpy=False))
            w_pre = _py_solve_lower_vec(L_pre, r_pre)
            logp_pre = -0.5 * (
                sum(v * v for v in w_pre)
                + 2.0 * sum(math.log(L_pre[i][i]) for i in range(n_pre))
                + n_pre * math.log(2.0 * math.pi)
            )
            w_cond = _py_solve_lower_vec(cond.chol_eff, cond.y_eff)
            logp_cond = -0.5 * (
                sum(v * v for v in w_cond) + cond.logdet_eff + n_post * math.log(2.0 * math.pi)
            )
            self.assertAlmostEqual(logp_pre + logp_cond, logp_joint, places=10)

        # 2. Strongly correlated colored noise (rho=0.96): naive independent covariance ignores
        #    boundary correlation and suffers large prediction error vs exact Trap 1 conditioning.
        n_pre2, n_post2 = 24, 32
        acf_strong = _ar1_acf(1.0, 0.96, n_pre2 + n_post2 + 2)
        # Boundary excursion: pre-merger residual ends at +4 sigma -> post-merger noise starts near +3.84 sigma
        r_pre_ex = [4.0 * (0.96 ** (n_pre2 - 1 - i)) for i in range(n_pre2)]
        y_post_ex = [4.0 * (0.96 ** (i + 1)) for i in range(n_post2)]
        cond_on = condition_post_on_pre(y_post_ex, acf_strong, r_pre_ex, use_joint_conditioning=True, use_numpy=False)
        cond_off = condition_post_on_pre(y_post_ex, acf_strong, r_pre_ex, use_joint_conditioning=False, use_numpy=False)
        # Under exact conditioning, the predictable boundary leak cancels cleanly to ~0!
        self.assertLess(max(abs(v) for v in cond_on.y_eff), 1e-10)
        self.assertGreater(max(abs(v) for v in cond_off.y_eff), 3.5)
        # Conditional variance at the first post-merger sample is (1 - 0.96^2) = 0.0784 vs naive 1.0
        self.assertAlmostEqual(cond_on.cov_eff[0][0], 1.0 - 0.96 * 0.96, places=10)
        self.assertAlmostEqual(cond_off.cov_eff[0][0], 1.0, places=10)

    def test_trap4_calibration_marginalization_and_hierarchical_g(self) -> None:
        fs = 2048.0
        n_post = 64
        times = [i / fs for i in range(n_post)]
        m_true, chi_true = 68.0, 0.68
        area_true = kerr_area_geom_msun2(m_true, chi_true)
        acf = [0.05 * 0.05] + [0.0] * (n_post - 1)
        rng = random.Random(555)
        sig = synthesize_ringdown_strain(
            times, m_true, chi_true, ((2, 2, 0),), (1.0, 0.0),
            f_plus=0.9, f_cross=0.0, polarization_mode="circular", use_numpy=False
        )
        noise = _sample_gaussian_from_acf(acf, n_post, rng)
        det = DetectorData(
            name="H1", sample_rate_hz=fs, t_start_s=0.0,
            strain_post=[sig[i] + noise[i] for i in range(n_post)],
            acf=acf, f_plus=0.9, f_cross=0.0,
        )
        cfg = RingdownGridConfig(
            mass_grid_msun=[40.0 + 3.0 * i for i in range(21)],  # 40..100
            spin_grid=[0.0 + 0.09 * i for i in range(12)],  # 0..0.99
            modes=((2, 2, 0),),
            polarization_mode="circular",
            amplitude_prior_sigma=2.0,
            use_numpy=True,
        )
        grid_res = evaluate_ringdown_grid([det], cfg)
        cal_draws = [[(0.0, 0.0, 0.0)], [(0.05, 0.06, 0.0)], [(-0.05, -0.06, 0.0)]]
        cal_res = evaluate_grid_with_calibration_marginalization([det], cfg, cal_draws)
        self.assertGreater(cal_res.best_log_bf, 50.0)

        # Trap 7 single-detector elliptical mode with F_cross == 0 stays strictly nonsingular
        cfg_1d_ell = RingdownGridConfig(
            mass_grid_msun=[60.0, 68.0, 76.0],
            spin_grid=[0.3, 0.68, 0.9],
            modes=((2, 2, 0),),
            polarization_mode="elliptical",
            amplitude_prior_sigma=2.0,
            use_numpy=False,
        )
        res_1d_ell = evaluate_ringdown_grid([det], cfg_1d_ell)
        self.assertGreater(res_1d_ell.best_log_bf, 50.0)

        # Synthetic pre-merger samples with true g = 1.0: A_before ~ 0.65 * area_true, A_pred ~ area_true
        pre_ab = [0.65 * area_true + rng.gauss(0.0, 0.02 * area_true) for _ in range(120)]
        pre_ap = [area_true + rng.gauss(0.0, 0.02 * area_true) for _ in range(120)]
        g_grid = [-1.0 + 3.5 * i / 140.0 for i in range(141)]
        ev1 = compute_growth_ratio_g_posterior(
            grid_res, pre_ab, pre_ap, event_name="GW250114", g_grid=g_grid,
            spin_prior="uniform", secondary_spin_prior="beta_2_2", units="geom_msun2",
        )
        ev1_py = compute_growth_ratio_g_posterior(
            grid_res, pre_ab, pre_ap, event_name="GW250114", g_grid=g_grid,
            spin_prior="uniform", secondary_spin_prior=None, units="geom_msun2",
            use_numpy=False,
        )
        self.assertAlmostEqual(ev1.g_median, ev1_py.g_median, places=8)
        self.assertAlmostEqual(ev1.p_g_gt_0, ev1_py.p_g_gt_0, places=8)
        self.assertGreater(ev1.p_g_gt_0, 0.99)
        self.assertLessEqual(ev1.g_ci90[0], 1.15)
        self.assertGreaterEqual(ev1.g_ci90[1], 0.85)
        self.assertIsNotNone(ev1.secondary_prior)
        assert ev1.secondary_prior is not None
        self.assertEqual(ev1.secondary_prior["spin_prior"], "beta_2_2")

        # Pure-noise uninformative event should NOT bias the hierarchical combination
        det_noise = DetectorData(
            name="H1", sample_rate_hz=fs, t_start_s=0.0,
            strain_post=[rng.gauss(0.0, 0.05) for _ in range(n_post)],
            acf=acf, f_plus=0.9, f_cross=0.0,
        )
        grid_noise = evaluate_ringdown_grid([det_noise], cfg)
        ev_noise = compute_growth_ratio_g_posterior(
            grid_noise, pre_ab, pre_ap, event_name="GW250207", g_grid=g_grid,
            spin_prior="uniform", secondary_spin_prior=None, units="geom_msun2",
        )
        ev_third = compute_growth_ratio_g_posterior(
            grid_res, pre_ab, pre_ap, event_name="GW150914", g_grid=g_grid,
            spin_prior="uniform", secondary_spin_prior=None, units="geom_msun2",
        )
        summary = summarize_catalog_g([ev1, ev_noise, ev_third])
        self.assertIn("all", summary)
        self.assertIn("without_GW250114", summary)
        self.assertIn("without_GW250207", summary)
        self.assertIn("without_GW250114_and_GW250207", summary)
        # Combined median with two informative g=1 events stays close to 1.0
        self.assertAlmostEqual(summary["all"]["g_median"], 1.0, delta=0.25)
        self.assertGreater(summary["all"]["p_g_gt_0"], 0.999)
        comb_explicit = combine_hierarchical_g([ev1, ev_third])
        self.assertAlmostEqual(comb_explicit["g_median"], summary["without_GW250207"]["g_median"], places=10)

    def test_trap3_cut_selection_and_r4_planted_mistakes(self) -> None:
        # Trap 3: 1-tone biased at t=3M, 2-tone passes at t=3M, both pass at t=10M -> picks (3M, 2 tones)
        evals = [
            PlantedCutEval("caseA", 3.0, 1, 200.0, 225.0, 50.0),  # |bias|/sigma = 0.50 -> fail
            PlantedCutEval("caseB", 3.0, 1, 180.0, 182.0, 40.0),  # 0.05
            PlantedCutEval("caseA", 3.0, 2, 200.0, 206.0, 50.0),  # 0.12 -> pass
            PlantedCutEval("caseB", 3.0, 2, 180.0, 184.0, 40.0),  # 0.10 -> pass
            PlantedCutEval("caseA", 10.0, 1, 200.0, 203.0, 60.0),  # 0.05 -> pass
            PlantedCutEval("caseB", 10.0, 1, 180.0, 182.0, 55.0),  # 0.036 -> pass
        ]
        sel = select_cut_time_and_tones(evals, max_bias_over_sigma=0.2)
        self.assertIsNotNone(sel["selected"])
        self.assertEqual(sel["selected"]["t_cut_M"], 3.0)
        self.assertEqual(sel["selected"]["n_tones"], 2)

        # R4 planted mistakes on a loud 2-detector synthetic signal
        fs = 2048.0
        n_post = 96
        times = [i / fs for i in range(n_post)]
        m_true, chi_true = 68.0, 0.68
        dt_h1, dt_l1 = 0.0, 0.007
        acf = [0.04 * 0.04] + [0.0] * (n_post - 1)
        rng = random.Random(909)
        dets: list[DetectorData] = []
        for name, dt_d, fp, fx in (("H1", dt_h1, 0.75, -0.30), ("L1", dt_l1, -0.68, 0.42)):
            t_d = [dt_d + t for t in times]
            sig = synthesize_ringdown_strain(
                t_d, m_true, chi_true, ((2, 2, 0),), (1.0, -0.2),
                f_plus=fp, f_cross=fx, t_start_s=dt_d, polarization_mode="circular", use_numpy=False
            )
            noise = [rng.gauss(0.0, 0.04) for _ in range(n_post)]
            dets.append(
                DetectorData(
                    name=name, sample_rate_hz=fs, t_start_s=dt_d,
                    strain_post=[sig[i] + noise[i] for i in range(n_post)],
                    acf=acf, f_plus=fp, f_cross=fx, time_delay_s=dt_d,
                )
            )
        cfg = RingdownGridConfig(
            mass_grid_msun=[56.0 + 3.0 * i for i in range(9)],
            spin_grid=[0.20 + 0.12 * i for i in range(7)],
            modes=((2, 2, 0),),
            polarization_mode="circular",
            amplitude_prior_sigma=2.0,
            use_numpy=True,
        )
        clean = evaluate_ringdown_grid(dets, cfg)
        for mistake in (
            "shift_cut_minus_5ms",
            "shift_cut_plus_5ms",
            "flip_detector_sign",
            "swap_detector_delay",
            "contaminate_psd_local_4s_mean",
        ):
            bad_dets, bad_cfg, meta = apply_r4_planted_mistake(dets, cfg, mistake)
            self.assertEqual(meta["mistake_kind"], mistake)
            bad_res = evaluate_ringdown_grid(bad_dets, bad_cfg)
            # Every single R4 mistake must visibly slash log BF relative to the clean pipeline
            if mistake != "shift_cut_minus_5ms":
                self.assertLess(
                    bad_res.best_log_bf,
                    0.55 * clean.best_log_bf,
                    msg=f"R4 mistake {mistake!r} did not visibly degrade log_bf ({bad_res.best_log_bf} vs {clean.best_log_bf})",
                )
            else:
                # Shifting t_ref -5 ms shifts template start earlier -> strongly degrades fit
                self.assertLess(bad_res.best_log_bf, 0.85 * clean.best_log_bf)

    def test_nyquist_aliasing_guard_positive(self) -> None:
        # Low-mass GW230627-like grid [5.8..25 M_sun] x [0..0.99] passes cleanly at 16,384 Hz (f_Nyq=8192 Hz)
        masses = [5.8 + 2.0 * i for i in range(10)]
        spins = [0.0, 0.5, 0.85, 0.99]
        mask = assert_grid_below_nyquist(masses, spins, sample_rate_hz=16384.0, policy="raise")
        self.assertTrue(all(all(row) for row in mask))

    def test_nyquist_aliasing_guard_negative(self) -> None:
        # The SAME low-mass GW230627-like grid MUST FAIL CLOSED at 4,096 Hz (f_220 up to ~4850 Hz > 0.85*2048 Hz)
        masses = [5.8 + 2.0 * i for i in range(10)]
        spins = [0.0, 0.5, 0.85, 0.99]
        with self.assertRaises(ValueError):
            assert_grid_below_nyquist(masses, spins, sample_rate_hz=4096.0, policy="raise")

        # Masking policy zeroes out / sets -inf on aliased nodes
        mask = assert_grid_below_nyquist(masses, spins, sample_rate_hz=4096.0, policy="mask")
        self.assertFalse(mask[0][-1])  # (5.8 M_sun, chi=0.99) is strictly masked out

    def test_zellner_g_prior_24_pure_noise_events_zero_drift_positive(self) -> None:
        # 24 pure-noise (SNR=0) weak events stacked under Zellner g-prior must have ZERO negative-g Occam drift!
        fs = 2048.0
        n_post = 36
        acf = [0.05 * 0.05] + [0.0] * (n_post - 1)
        m_grid = [42.0 + 4.0 * i for i in range(15)]  # 42..98 M_sun
        c_grid = [0.1, 0.4, 0.7, 0.9]
        g_grid = [-1.0 + 3.0 * i / 60.0 for i in range(61)]  # [-1.0, 2.0]
        a_before = kerr_area_geom_msun2(60.0, 0.5)
        a_pred = kerr_area_geom_msun2(72.0, 0.65)
        pre_ab = [a_before] * 10
        pre_ap = [a_pred] * 10

        # Exact noiseless check (zero data): Zellner Occam factor is IDENTICALLY constant across (M_f, chi_f)
        det_zero = DetectorData(
            name="H1", sample_rate_hz=fs, t_start_s=0.0,
            strain_post=[0.0] * n_post, acf=acf, f_plus=1.0, f_cross=0.0,
        )
        cfg_z = RingdownGridConfig(
            mass_grid_msun=m_grid, spin_grid=c_grid, modes=((2, 2, 0),),
            polarization_mode="circular", amplitude_prior_mode="zellner_g", zellner_snr_sigma=10.0,
            use_numpy=False,
        )
        grid_zero = evaluate_ringdown_grid([det_zero], cfg_z)
        lbf0 = float(grid_zero.log_bf_grid[0][0])
        for im in range(len(m_grid)):
            for ic in range(len(c_grid)):
                self.assertAlmostEqual(float(grid_zero.log_bf_grid[im][ic]), lbf0, places=10)

        # 24 stacked zero-signal pure-noise realizations stay strictly unbiased (flat median ~ 0.5 midpoint of [-1, 2])
        ev_zero = compute_growth_ratio_g_posterior(
            grid_zero, pre_ab, pre_ap, event_name="NOISE_0", g_grid=g_grid,
            spin_prior="uniform", secondary_spin_prior=None, use_numpy=False,
        )
        stack_zero = combine_hierarchical_g(
            [
                compute_growth_ratio_g_posterior(
                    grid_zero, pre_ab, pre_ap, event_name=f"N{k}", g_grid=g_grid,
                    spin_prior="uniform", secondary_spin_prior=None, use_numpy=False,
                )
                for k in range(24)
            ]
        )
        # Flat likelihood over [-1.0, 2.0] has exact median = 0.500 (zero drift toward -1!)
        self.assertAlmostEqual(stack_zero["g_median"], 0.5, delta=0.05)

        # Monte Carlo 24 independent Gaussian pure-noise events: no systematic negative-g collapse
        rng = random.Random(202705)
        noise_events = []
        cfg_z_fast = RingdownGridConfig(
            mass_grid_msun=m_grid, spin_grid=c_grid, modes=((2, 2, 0),),
            polarization_mode="circular", amplitude_prior_mode="zellner_g", zellner_snr_sigma=10.0,
            use_numpy=_has_numpy(),
        )
        for k in range(24):
            det_n = DetectorData(
                name="H1", sample_rate_hz=fs, t_start_s=0.0,
                strain_post=[rng.gauss(0.0, 0.05) for _ in range(n_post)],
                acf=acf, f_plus=1.0, f_cross=0.0,
            )
            gr = evaluate_ringdown_grid([det_n], cfg_z_fast)
            noise_events.append(
                compute_growth_ratio_g_posterior(
                    gr, pre_ab, pre_ap, event_name=f"PURE_NOISE_{k}", g_grid=g_grid,
                    spin_prior="uniform", secondary_spin_prior=None, use_numpy=_has_numpy(),
                )
            )
        comb_mc = combine_hierarchical_g(noise_events)
        # Must NOT collapse toward negative g (e.g. < -0.5); stays inside central prior region
        self.assertGreater(comb_mc["g_median"], -0.3)
        self.assertLess(comb_mc["g_median"], 1.4)

    def test_zellner_signal_snr_positive(self) -> None:
        # High-SNR whitened signal recovers accurate MAP amplitudes and positive Bayes factor.
        g_mat = [[10.0, 1.5], [1.5, 8.0]]
        theta_true = [4.0, -3.0]
        rhs = [
            g_mat[0][0] * theta_true[0] + g_mat[0][1] * theta_true[1],
            g_mat[1][0] * theta_true[0] + g_mat[1][1] * theta_true[1],
        ]
        res = marginalize_linear_amplitudes_zellner(g_mat, rhs, snr_sigma=10.0, use_numpy=False)
        self.assertGreater(res.log_bf, 50.0)
        self.assertGreater(res.ml_snr, 10.0)
        self.assertAlmostEqual(res.map_amplitudes[0], theta_true[0] * (100.0 / 101.0), places=9)
        self.assertAlmostEqual(res.map_amplitudes[1], theta_true[1] * (100.0 / 101.0), places=9)

    def test_zellner_occam_constant_negative_control(self) -> None:
        # Direct Zellner Occam invariance check on two different Gram scales (F vs 9*F) with zero data:
        # Occam factor MUST be identical regardless of template norm!
        g1 = [[10.0, 1.5], [1.5, 8.0]]
        g2 = [[90.0, 13.5], [13.5, 72.0]]
        r1 = marginalize_linear_amplitudes_zellner(g1, [0.0, 0.0], snr_sigma=10.0, use_numpy=False)
        r2 = marginalize_linear_amplitudes_zellner(g2, [0.0, 0.0], snr_sigma=10.0, use_numpy=False)
        self.assertAlmostEqual(r1.occam_log_factor, r2.occam_log_factor, places=12)
        self.assertAlmostEqual(r1.log_bf, -math.log(101.0), places=12)

    def test_hierarchical_24_weak_g0_events_stays_centered_near_zero(self) -> None:
        # 24 weak events with true g = 0 (A_after == A_before) stacked with ONE flat hyperprior p_pop(g)
        # MUST stay centered near g = 0 (zero -1.23 prior-multiplication collapse!).
        fs = 2048.0
        n_post = 48
        times = [i / fs for i in range(n_post)]
        m_g0, chi_g0 = 60.0, 0.65
        a_before = kerr_area_geom_msun2(m_g0, chi_g0)
        a_pred = 1.45 * a_before  # true g = (a_before - a_before)/(a_pred - a_before) = 0.0
        acf = [0.08 * 0.08] + [0.0] * (n_post - 1)
        m_grid = [42.0 + 3.0 * i for i in range(18)]  # 42..93 M_sun
        c_grid = [0.15, 0.40, 0.65, 0.85]
        g_grid = [-1.0 + 3.0 * i / 60.0 for i in range(61)]
        cfg = RingdownGridConfig(
            mass_grid_msun=m_grid, spin_grid=c_grid, modes=((2, 2, 0),),
            polarization_mode="circular", amplitude_prior_mode="zellner_g", zellner_snr_sigma=10.0,
            use_numpy=_has_numpy(),
        )
        rng = random.Random(202724)
        sig = synthesize_ringdown_strain(
            times, m_g0, chi_g0, ((2, 2, 0),), (0.35, -0.10),
            f_plus=1.0, f_cross=0.0, polarization_mode="circular", use_numpy=False,
        )
        ev_list = []
        for k in range(24):
            det_k = DetectorData(
                name="H1", sample_rate_hz=fs, t_start_s=0.0,
                strain_post=[sig[i] + rng.gauss(0.0, 0.08) for i in range(n_post)],
                acf=acf, f_plus=1.0, f_cross=0.0,
            )
            gr_k = evaluate_ringdown_grid([det_k], cfg)
            ev_list.append(
                compute_growth_ratio_g_posterior(
                    gr_k, [a_before] * 8, [a_pred] * 8, event_name=f"WEAK_G0_{k}",
                    g_grid=g_grid, spin_prior="uniform", secondary_spin_prior=None,
                    use_numpy=_has_numpy(),
                )
            )
        comb = combine_hierarchical_g(ev_list)
        self.assertTrue(comb["single_population_hyperprior_applied"])
        self.assertAlmostEqual(comb["g_median"], 0.0, delta=0.35)
        self.assertLessEqual(comb["g_ci90"][0], 0.25)
        self.assertGreaterEqual(comb["g_ci90"][1], -0.25)

    def test_schur_coupled_g_posterior_excised_gap_tpeak_and_tapered_r3(self) -> None:
        # 1. Excised gap validation (separate t_pre_end <= t_peak and t_post_start >= t_peak + Delta_post)
        gap = compute_excised_gap_samples(0.0, 0.003, 2048.0, t_peak_s=0.0, min_post_delay_s=0.002)
        self.assertGreaterEqual(gap, 5)
        with self.assertRaises(ValueError):
            compute_excised_gap_samples(0.001, 0.003, 2048.0, t_peak_s=0.0)

        # 2. Deterministic data-driven t_peak estimator recovers true peak without oracle
        fs = 512.0
        n_t = 128
        times = [-0.12 + i / fs for i in range(n_t)]
        t_true = 0.005
        h1 = [math.exp(-((t - t_true) / 0.008) ** 2) * math.cos(2.0 * math.pi * 120.0 * (t - t_true)) for t in times]
        l1 = [math.exp(-((t - (t_true + 0.004)) / 0.008) ** 2) * math.cos(2.0 * math.pi * 120.0 * (t - t_true - 0.004)) for t in times]
        est = estimate_t_peak_deterministic(
            [h1, l1], [times, times], t_catalog_s=0.0, time_delays_s=[0.0, 0.004], use_numpy=_has_numpy()
        )
        self.assertTrue(est["deterministic_no_oracle"])
        self.assertAlmostEqual(est["t_peak_geo_s"], t_true, delta=0.004)

        # 3. Tapered-gap synthesis & SNR-matched R3 (g=0) scaling
        tapered = synthesize_tapered_gap_signal(
            [0.0, 0.001, 0.002, 0.003, 0.004],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0, 2.0],
            t_pre_end_s=0.001,
            t_post_start_s=0.003,
        )
        self.assertEqual(tapered[1], 1.0)
        self.assertAlmostEqual(tapered[2], 1.5, places=12)
        self.assertEqual(tapered[3], 2.0)

        # 4. Exact Schur-coupled nested L_i(g) with pre-merger residuals per draw
        n_pre, n_post = 8, 24
        acf = _ar1_acf(0.05 * 0.05, 0.85, n_pre + 4 + n_post + 4)
        det_tmpl = DetectorData(
            name="H1", sample_rate_hz=2048.0, t_start_s=0.0,
            strain_post=[0.0] * n_post, acf=acf, f_plus=1.0, f_cross=0.0,
            pre_to_post_gap_samples=4,
        )
        scaled_amps = scale_ringdown_amplitudes_to_snr(
            [det_tmpl], 65.0, 0.65, ((2, 2, 0),), (1.0, 0.0), target_snr=12.0, use_numpy=False
        )
        sig_post = synthesize_ringdown_strain(
            [i / 2048.0 for i in range(n_post)], 65.0, 0.65, ((2, 2, 0),), scaled_amps,
            f_plus=1.0, f_cross=0.0, polarization_mode="circular", use_numpy=False,
        )
        det_live = DetectorData(
            name="H1", sample_rate_hz=2048.0, t_start_s=0.0,
            strain_post=sig_post, acf=acf, f_plus=1.0, f_cross=0.0,
            pre_to_post_gap_samples=4,
        )
        cfg_s = RingdownGridConfig(
            mass_grid_msun=[50.0, 60.0, 65.0, 70.0, 80.0],
            spin_grid=[0.3, 0.65, 0.85],
            modes=((2, 2, 0),),
            polarization_mode="circular",
            amplitude_prior_mode="zellner_g",
            use_numpy=False,
        )
        a_true = kerr_area_geom_msun2(65.0, 0.65)
        res_schur = compute_schur_coupled_g_posterior(
            [det_live],
            cfg_s,
            pre_samples_area_before=[0.65 * a_true, 0.66 * a_true],
            pre_samples_area_pred=[a_true, 1.01 * a_true],
            pre_samples_residuals=[{"H1": [0.01] * n_pre}, {"H1": [-0.01] * n_pre}],
            event_name="SCHUR_TEST",
            g_grid=[-0.5 + 2.5 * i / 50.0 for i in range(51)],
            secondary_spin_prior="trunc_norm_068",
        )
        self.assertGreater(res_schur.p_g_gt_0, 0.95)
        self.assertIsNotNone(res_schur.secondary_prior)


class TestEchoSearchAndCalibrations(unittest.TestCase):
    """Verify quantized-area echo engine, E1..E3 calibrations, catalog uniformity, and watch telemetry."""

    def _make_gw250114_like_echo_setup(
        self, *, colored: bool = True, compact: bool = False
    ) -> tuple[list[DetectorData], EchoPrimarySpec]:
        # High-SNR GW250114-like remnant (M=68 M_sun, chi=0.68 -> t_echo ~ 0.090 s, tau ~ 0.0041 s)
        # Compact mode uses a heavier remnant (M=120 M_sun -> f_220 ~ 142 Hz, t_echo ~ 0.16 s) at
        # 512 Hz / 128 samples so bare-stdlib pure-Python tests finish in ~1-2 s.
        if compact:
            fs = 512.0
            t_start = 0.10
            n_samp = 128
            mass_msun = 120.0
        else:
            fs = 1024.0
            t_start = 0.05
            n_samp = 460  # ~0.45 s window covering 4 full 1-bit echoes at 0.09, 0.18, 0.27, 0.36 s
            mass_msun = 68.0
        sigma_n = 0.05
        acf = (
            _lorentzian_osc_acf(sigma_n * sigma_n, 0.15, 0.55, n_samp)
            if colored
            else [sigma_n * sigma_n] + [0.0] * (n_samp - 1)
        )
        # Primary amplitude chosen for realistic loud-merger echo SNR (~15 at r=0.6)
        amp_main = 0.55 if not compact else 1.4
        primary = EchoPrimarySpec(
            mass_msun=mass_msun,
            spin_chi=0.68,
            amplitudes=(amp_main, -0.25 * amp_main),
            modes=((2, 2, 0),),
            polarization_mode="circular",
            t_ref_geocenter_s=0.0,
        )
        dets = [
            DetectorData(
                name="H1", sample_rate_hz=fs, t_start_s=t_start,
                strain_post=[0.0] * n_samp, acf=acf, f_plus=0.78, f_cross=-0.25, time_delay_s=0.0,
            ),
            DetectorData(
                name="L1", sample_rate_hz=fs, t_start_s=t_start + 0.006,
                strain_post=[0.0] * n_samp, acf=acf, f_plus=-0.65, f_cross=0.45, time_delay_s=0.006,
            ),
        ]
        return (dets, primary)

    def test_echo_basis_matches_time_domain_synthesizer_and_all_steps(self) -> None:
        use_np = _has_numpy()
        dets, primary = self._make_gw250114_like_echo_setup(colored=True, compact=(not use_np))
        r_true = 0.6
        phi_true = 1.23
        n_echoes = 4 if use_np else 2
        n_r_eval = 160 if use_np else 24
        n_phi_eval = 64 if use_np else 16
        # Inject noiseless echo train in full time domain
        injected_dets: list[DetectorData] = []
        for det in dets:
            n_d = len(det.strain_post)
            times = [det.t_start_s + i / det.sample_rate_hz for i in range(n_d)]
            sig = synthesize_echo_train_strain(
                times, primary, r_echo=r_true, phi_echo_rad=phi_true,
                alpha_step=ALPHA_1BIT, n_echoes=n_echoes, phase_mode="bounce",
                f_plus=det.f_plus, f_cross=det.f_cross, time_delay_s=det.time_delay_s,
                use_numpy=False,
            )
            injected_dets.append(
                DetectorData(
                    name=det.name, sample_rate_hz=det.sample_rate_hz, t_start_s=det.t_start_s,
                    strain_post=sig, acf=det.acf, f_plus=det.f_plus, f_cross=det.f_cross,
                    time_delay_s=det.time_delay_s,
                )
            )
        res_np = evaluate_echo_likelihood(
            injected_dets, primary, n_echoes=n_echoes, n_r=n_r_eval, n_phase_quad=n_phi_eval, use_numpy=use_np
        )
        self.assertGreater(res_np.log_bf_echo, 40.0)
        self.assertAlmostEqual(res_np.r_map, r_true, delta=0.06)
        self.assertLessEqual(r_true, res_np.r_95)
        self.assertAlmostEqual(
            res_np.gamma_min_hz,
            line_width_lower_bound_hz(res_np.r_95, res_np.t_echo_s),
            places=12,
        )

        # Evaluate all three step sizes (1-bit primary, 3-bit and 8*pi extras)
        all_steps = evaluate_echo_all_step_sizes(
            injected_dets, primary, n_r=n_r_eval, n_phase_quad=n_phi_eval, use_numpy=use_np
        )
        self.assertTrue(all_steps["1bit"]["is_primary"])
        self.assertFalse(all_steps["3bit"]["is_primary"])
        self.assertFalse(all_steps["8pi"]["is_primary"])
        self.assertGreater(all_steps["1bit"]["log_bf_echo"], all_steps["8pi"]["log_bf_echo"] + 25.0)

        # Remnant posterior marginalization smoke test
        m0 = primary.mass_msun
        remnant_draws = [
            primary,
            EchoPrimarySpec(mass_msun=m0 + 0.3, spin_chi=0.685, amplitudes=primary.amplitudes, modes=primary.modes, polarization_mode="circular"),
            EchoPrimarySpec(mass_msun=m0 - 0.3, spin_chi=0.675, amplitudes=primary.amplitudes, modes=primary.modes, polarization_mode="circular"),
        ]
        rem_res = evaluate_echo_marginalized_over_remnant(
            injected_dets, remnant_draws, n_r=n_r_eval, n_phase_quad=n_phi_eval, use_numpy=use_np
        )
        self.assertGreater(rem_res["log_bf_echo"], 20.0)
        self.assertGreater(rem_res["gamma_min_hz"], 0.0)

        # Verify pure-Python fallback agrees with NumPy on a compact window
        stride = 4 if not (not use_np) else 2
        small_dets = [
            DetectorData(
                name="H1", sample_rate_hz=dets[0].sample_rate_hz / stride, t_start_s=dets[0].t_start_s,
                strain_post=list(injected_dets[0].strain_post[::stride][:48]),
                acf=dets[0].acf[:48], f_plus=dets[0].f_plus, f_cross=dets[0].f_cross,
            )
        ]
        res_small_py = evaluate_echo_likelihood(small_dets, primary, n_echoes=2, n_r=16, n_phase_quad=12, use_numpy=False)
        res_small_np = evaluate_echo_likelihood(small_dets, primary, n_echoes=2, n_r=16, n_phase_quad=12, use_numpy=True)
        self.assertAlmostEqual(res_small_py.log_bf_echo, res_small_np.log_bf_echo, places=9)
        self.assertAlmostEqual(res_small_py.r_95, res_small_np.r_95, places=9)

    def test_e1_e2_e3_calibrations_and_watch_telemetry(self) -> None:
        use_np = _has_numpy()
        dets, primary = self._make_gw250114_like_echo_setup(colored=True, compact=(not use_np))
        n_r_cal = 160 if use_np else 20
        n_phi_cal = 64 if use_np else 12

        # E1: 200 planted echoes at r = 0.6 -> >= 180 detected (with [WATCH|ring|...] telemetry!)
        buf = io.StringIO()
        watch = RingWatchEmitter(
            run="ring-echo-01",
            plan="ed9ef04",
            out=buf,
            tick_s=0.0,
            state_s=0.0,
        )
        n_e1 = 200 if use_np else 16
        e1 = run_e1_detection_calibration(
            dets, primary, r_plant=0.6, n_trials=n_e1, n_r=n_r_cal, n_phase_quad=n_phi_cal,
            n_null_draws=(4000 if use_np else 120),
            seed=20270103, watch=watch, use_numpy=use_np,
        )
        self.assertGreaterEqual(e1["detection_fraction"], 0.90)
        if use_np:
            self.assertGreaterEqual(e1["n_detected"], 180)

        # End-to-end full time-domain injection spot check for E1 (verifies whitening + synthesizer match)
        e1_td = run_e1_detection_calibration(
            dets, primary, r_plant=0.6, n_trials=(8 if use_np else 4),
            n_r=n_r_cal, n_phase_quad=n_phi_cal, n_null_draws=(2000 if use_np else 100),
            seed=20270199, use_time_domain_injection=True, use_numpy=use_np,
        )
        self.assertGreaterEqual(e1_td["detection_fraction"], 0.75)

        # Verify emitted [WATCH|ring|...] lines satisfy round9/watch/watch_line.py wire format strictly
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 3)
        self.assertEqual(watch.left_out, 0)
        line_re = re.compile(r"^\[WATCH\|ring\|(tick|state|end)\] (\{.*\})$")
        for ln in lines:
            self.assertLessEqual(len(ln), 3500)
            m = line_re.match(ln)
            self.assertIsNotNone(m, msg=f"Invalid watch line: {ln}")
            assert m is not None
            payload = json.loads(m.group(2))
            self.assertEqual(payload["v"], 1)
            self.assertEqual(payload["run"], "ring-echo-01")
            self.assertEqual(payload["plan"], "ed9ef04")

        # Forbidden watch text rejected fail-closed
        with self.assertRaises(ValueError):
            format_watch_line(
                "tick",
                {"v": 1, "run": "ring-echo-01", "n": 1, "t": 1798900000, "plan": "ed9ef04",
                 "part": "test passed", "done": 1, "of": 1},
            )

        # E2: 300 planted echoes of r_true ~ Uniform[0, 1] -> r_95 covers truth in >= 274
        n_e2 = 300 if use_np else 20
        e2 = run_e2_upper_limit_coverage(
            dets, primary, n_trials=n_e2, r_max=1.0, n_r=n_r_cal, n_phase_quad=n_phi_cal,
            seed=20270104, use_numpy=use_np,
        )
        if use_np:
            self.assertGreaterEqual(e2["n_covered"], 274)
        else:
            self.assertGreaterEqual(e2["coverage_fraction"], 0.80)

        # E3: 2,000 non-overlapping colored Gaussian noise stretches -> 30..70 per 1,000 with p < 0.05
        n_e3 = 2000 if use_np else 16
        e3 = run_e3_noise_stretch_calibration(
            dets, primary, n_stretches=n_e3, n_r=n_r_cal, n_phase_quad=n_phi_cal,
            n_null_draws=(6000 if use_np else 120),
            seed=20270105, use_numpy=use_np,
        )
        if use_np:
            self.assertGreaterEqual(e3["per_1000_below_p05"], 30.0)
            self.assertLessEqual(e3["per_1000_below_p05"], 70.0)
            self.assertGreater(e3["uniformity"]["ks_pvalue"], 0.01)

        # Remnant-marginalized E3 calibration runs the exact same marginalized statistic on noise stretches
        rem_specs = [
            primary,
            EchoPrimarySpec(
                mass_msun=primary.mass_msun + 0.4, spin_chi=0.685,
                amplitudes=primary.amplitudes, modes=primary.modes, polarization_mode="circular",
            ),
        ]
        e3_marg = run_e3_noise_stretch_calibration(
            dets, primary, remnant_samples=rem_specs, n_stretches=(24 if use_np else 8),
            n_r=16, n_phase_quad=12, seed=20270108, use_numpy=use_np,
        )
        self.assertTrue(e3_marg["marginalized_over_remnant"])
        self.assertEqual(e3_marg["n_remnant_samples"], 2)

        # Non-overlap + min_gap_s >= 0.25 s guard rejects overlapping AND tight-gap stretches fail-closed
        assert_non_overlapping_stretches([(0.0, 1.0), (1.25, 2.25), (2.5, 3.5)], min_gap_s=0.25)
        with self.assertRaises(ValueError):
            assert_non_overlapping_stretches([(0.0, 1.5), (1.4, 2.5)], min_gap_s=0.25)
        with self.assertRaises(ValueError):
            assert_non_overlapping_stretches([(0.0, 1.0), (1.1, 2.1)], min_gap_s=0.25)
        # NaN stretch in E3 must fail closed
        bad_stretch = [[[float("nan")] * len(dets[0].strain_post), [0.0] * len(dets[1].strain_post)]]
        with self.assertRaises(ValueError):
            run_e3_noise_stretch_calibration(dets, primary, noise_stretches=bad_stretch, use_numpy=use_np)

        # Empirical background p-value sanity
        p_loud = empirical_pvalue_from_background(50.0, e3["background_stats_sorted"])
        self.assertAlmostEqual(p_loud, 1.0 / (len(e3["background_stats_sorted"]) + 1.0), places=12)

    def test_catalog_pvalue_uniformity_suite(self) -> None:
        # 27 uniform draws (RING catalog size) should not reject uniformity
        rng = random.Random(27001)
        p_unif = [rng.uniform(0.0, 1.0) for _ in range(27)]
        res_u = test_catalog_pvalue_uniformity(p_unif)
        self.assertEqual(res_u["n_events"], 27)
        self.assertGreater(res_u["ks_pvalue"], 0.05)
        self.assertGreater(res_u["fisher_pvalue"], 0.05)
        self.assertGreater(res_u["anderson_darling_pvalue"], 0.05)

        # Strongly skewed low-p distribution must be rejected cleanly by all three tests
        p_skew = [0.002 * (i + 1) for i in range(10)] + [rng.uniform(0.0, 1.0) for _ in range(17)]
        res_s = test_catalog_pvalue_uniformity(p_skew)
        self.assertLess(res_s["ks_pvalue"], 0.005)
        self.assertLess(res_s["fisher_pvalue"], 1e-6)
        self.assertLess(res_s["anderson_darling_pvalue"], 0.005)

    def test_cpu_single_event_benchmark_budget(self) -> None:
        """Sanity check that a realistic 40x30 (M_f, chi_f) 2-detector CPU grid completes swiftly."""
        if not _has_numpy():
            self.skipTest("CPU speed benchmark requires NumPy")
        fs = 2048.0
        n_post = 128
        acf = _lorentzian_osc_acf(0.05 * 0.05, 0.08, 0.45, n_post)
        rng = random.Random(42)
        dets = [
            DetectorData(
                name=name, sample_rate_hz=fs, t_start_s=dt_d,
                strain_post=[rng.gauss(0.0, 0.05) for _ in range(n_post)],
                acf=acf, f_plus=fp, f_cross=fx, time_delay_s=dt_d,
            )
            for name, dt_d, fp, fx in (("H1", 0.0, 0.72, -0.35), ("L1", 0.0069, -0.64, 0.48))
        ]
        cfg = RingdownGridConfig(
            mass_grid_msun=[40.0 + 1.5 * i for i in range(40)],
            spin_grid=[0.0 + 0.99 * i / 29.0 for i in range(30)],
            modes=((2, 2, 0), (2, 2, 1)),
            polarization_mode="elliptical",
            amplitude_prior_sigma=2.0,
            use_numpy=True,
        )
        t0 = time.perf_counter()
        res = evaluate_ringdown_grid(dets, cfg)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 5.0, msg=f"Single-event 40x30 2-tone grid took {dt:.3f}s")
        self.assertEqual(len(res.mass_grid_msun), 40)
        self.assertEqual(len(res.spin_grid), 30)


if __name__ == "__main__":
    unittest.main()
