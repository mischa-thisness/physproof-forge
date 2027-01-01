#!/usr/bin/env python3
"""Unit tests for campaigns/r8_area_instrument.py (Round 8 AREA clean-room instrument).

Pure-stdlib tests run under bare Python >= 3.10 (including `guard_mutation.py`);
exact symmetry-block parity, slab separation, and A1 numerical checks run under
`numpy`, with `scipy`/`mpmath` checks enabled whenever those packages are present.
"""
from __future__ import annotations

import importlib.util
import math
import os
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from campaigns import r8_area_instrument as r8

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_MPMATH = importlib.util.find_spec("mpmath") is not None


class TestR8AreaGuardsAndVerdicts(unittest.TestCase):
    """Pure-stdlib tests for precision guards, A2/A3/A4 evaluators, combinatorics & receipts."""

    def test_student_t_quantiles_match_known_values(self) -> None:
        # Known two-sided 99.9% (p = 0.9995) Student-t critical values
        self.assertAlmostEqual(r8.student_t_ppf(0.9995, 1), 636.619248768, places=4)
        self.assertAlmostEqual(r8.student_t_ppf(0.9995, 2), 31.599054565, places=5)
        self.assertAlmostEqual(r8.student_t_ppf(0.9995, 5), 6.868826911, places=5)
        self.assertAlmostEqual(r8.student_t_ppf(0.9995, 10), 4.586893938, places=5)
        self.assertAlmostEqual(r8.student_t_ppf(0.9995, 30), 3.645958632, places=5)
        self.assertAlmostEqual(r8.student_t_ppf(0.5, 7), 0.0, places=12)
        self.assertAlmostEqual(r8.student_t_ppf(0.025, 10), -r8.student_t_ppf(0.975, 10), places=10)

    def test_ols_fit_exact_linear_recovery(self) -> None:
        xs = [[1.0, float(k), 1.0 / float(k)] for k in range(1, 11)]
        ys = [2.5 + 0.75 * row[1] - 1.25 * row[2] for row in xs]
        fit = r8.ols_fit(xs, ys)
        self.assertAlmostEqual(fit["beta"][0], 2.5, places=11)
        self.assertAlmostEqual(fit["beta"][1], 0.75, places=11)
        self.assertAlmostEqual(fit["beta"][2], -1.25, places=11)
        self.assertAlmostEqual(fit["r2"], 1.0, places=12)
        self.assertEqual(fit["dof"], 7)

    def test_boson_fp64_guard_positive_control(self) -> None:
        diag = r8.check_boson_fp64_guard(
            matrix_dim=8,
            entropy=1.5,
            cond_x=25.0,
            cond_p=12.0,
            nu_values=[0.55, 0.72, 1.15, 2.0],
            fail_closed=True,
        )
        self.assertTrue(diag.safe)
        self.assertEqual(diag.reasons, ())
        self.assertLess(diag.estimated_rel_err, 1e-12)

    def test_boson_fp64_guard_rejects_cond_cliff(self) -> None:
        # Large entropy keeps estimated_rel_err tiny so ONLY max_cond > boson_max_cond fires
        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_boson_fp64_guard(
                matrix_dim=4,
                entropy=1.0e6,
                cond_x=5.0e8,
                cond_p=10.0,
                nu_values=[1.5, 2.0, 3.0, 4.0],
                fail_closed=True,
            )

    def test_boson_fp64_guard_rejects_symplectic_violation(self) -> None:
        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_boson_fp64_guard(
                matrix_dim=4,
                entropy=1.0,
                cond_x=5.0,
                cond_p=5.0,
                nu_values=[0.5 - 1e-7, 1.0, 1.5, 2.0],
                fail_closed=True,
            )

    def test_fermion_fp64_guard_positive_and_negative(self) -> None:
        ok = r8.check_fermion_fp64_guard(
            matrix_dim=8,
            entropy=1.2,
            raw_eigenvalues=[0.01, 0.1, 0.35, 0.5, 0.65, 0.9, 0.99, 0.5],
            fail_closed=True,
        )
        self.assertTrue(ok.safe)

        # Out-of-bounds spectrum
        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_fermion_fp64_guard(
                matrix_dim=4,
                entropy=0.5,
                raw_eigenvalues=[-1e-6, 0.2, 0.8, 1.0],
                fail_closed=True,
            )

        # Extreme gapped cliff: tiny entropy drowned in FP64 rounding noise
        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_fermion_fp64_guard(
                matrix_dim=8,
                entropy=1.0e-7,
                raw_eigenvalues=[0.0, 0.0, 0.0, 1e-9, 1.0 - 1e-9, 1.0, 1.0, 1.0],
                fail_closed=True,
            )

    def test_a2_positive_control_log_violation(self) -> None:
        sizes = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        # 2D Fermi-surface-like S(L) = 0.5 * L * ln(L) + 1.2 * L + tiny jitter
        entropies = [
            L * (0.5 * math.log(L) + 1.2 + 1e-4 * math.sin(L)) for L in sizes
        ]
        res = r8.evaluate_a2_area_break(sizes, entropies, dimension=2)
        self.assertTrue(res["breaks_area_rule"])
        self.assertEqual(res["verdict"], "breaks the area rule")
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertTrue(res["doubling_ok"])
        self.assertLess(res["doubling_rel_change"], 0.01)

    def test_a2_rejects_pure_area_law(self) -> None:
        sizes = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        entropies = [L * (1.25 + 1e-3 * math.cos(L)) for L in sizes]
        res = r8.evaluate_a2_area_break(sizes, entropies, dimension=2)
        self.assertFalse(res["breaks_area_rule"])
        self.assertEqual(res["verdict"], "no break seen up to size 64")

    def test_a2_rejects_doubling_drift_over_10pct(self) -> None:
        # Strictly positive 99.9% CI across all 3 nested ranges, max size doubles (32 -> 64),
        # but the fitted slope drops by > 20% across the doubling (curvature / plateauing)
        sizes = [8, 12, 16, 24, 32, 40, 48, 56, 64]
        # S(L)/L grows steeply for L <= 32 then flattens sharply for L > 32
        y_area = [
            1.0 + 0.80 * math.log(L) if L <= 32 else 1.0 + 0.80 * math.log(32.0) + 0.15 * (math.log(L) - math.log(32.0))
            for L in sizes
        ]
        entropies = [L * y for L, y in zip(sizes, y_area)]
        res = r8.evaluate_a2_area_break(
            sizes,
            entropies,
            dimension=2,
            nested_ranges=[(0, 5), (0, 7), (0, 9)],
        )
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertGreaterEqual(res["doubling_rel_change"], 0.10)
        self.assertFalse(res["breaks_area_rule"])
        self.assertEqual(res["verdict"], "no break seen up to size 64")

    def test_a3_positive_control_three_methods(self) -> None:
        res = r8.evaluate_a3_largest_found(
            {
                "gradient": {"n_starts": 50, "best_value": 0.412},
                "evolutionary": {"n_starts": 60, "best_value": 0.420},
                "random_multistart": {"n_starts": 50, "best_value": 0.405},
            }
        )
        self.assertTrue(res["verified"])
        self.assertEqual(res["verdict"], "largest found")
        self.assertLessEqual(res["rel_spread"], 0.05)

    def test_a3_rejects_fewer_than_50_starts(self) -> None:
        res = r8.evaluate_a3_largest_found(
            {
                "gradient": {"n_starts": 50, "best_value": 0.412},
                "evolutionary": {"n_starts": 49, "best_value": 0.415},
                "random_multistart": {"n_starts": 50, "best_value": 0.410},
            }
        )
        self.assertFalse(res["verified"])
        self.assertEqual(res["verdict"], "unconfirmed_search")

    def test_a3_rejects_spread_over_5pct_or_too_few_methods(self) -> None:
        bad_spread = r8.evaluate_a3_largest_found(
            {
                "gradient": {"n_starts": 50, "best_value": 0.50},
                "evolutionary": {"n_starts": 50, "best_value": 0.42},
                "random_multistart": {"n_starts": 50, "best_value": 0.49},
            }
        )
        self.assertFalse(bad_spread["verified"])

        too_few = r8.evaluate_a3_largest_found(
            {
                "gradient": {"n_starts": 50, "best_value": 0.41},
                "evolutionary": {"n_starts": 50, "best_value": 0.41},
            }
        )
        self.assertFalse(too_few["verified"])

    def test_a4_positive_and_negative_controls(self) -> None:
        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]  # 12x >= 10x
        good_power = {
            "a=1": {"distances": dists, "eta": [0.0055 * (d ** -2.01) for d in dists]},
            "a=1/2": {"distances": dists, "eta": [0.00554 * (d ** -2.00) for d in dists]},
            "a=1/3": {"distances": dists, "eta": [0.00553 * (d ** -1.99) for d in dists]},
        }
        res_ok = r8.evaluate_a4_share_fades(good_power, decay_law="power_law")
        self.assertTrue(res_ok["fades"])
        self.assertEqual(res_ok["verdict"], "fades")

        good_exp = {
            "a=1": {"distances": dists, "eta": [0.02 * math.exp(-0.98 * d) for d in dists]},
            "a=1/2": {"distances": dists, "eta": [0.02 * math.exp(-1.00 * d) for d in dists]},
            "a=1/3": {"distances": dists, "eta": [0.02 * math.exp(-1.01 * d) for d in dists]},
        }
        res_exp = r8.evaluate_a4_share_fades(good_exp, decay_law="exponential")
        self.assertTrue(res_exp["fades"])

        # Short distance range (< 10x) MUST fail
        short_dists = [1.0, 2.0, 4.0, 8.0]
        bad_span = {
            k: {"distances": short_dists, "eta": [0.0055 * (d ** -2.0) for d in short_dists]}
            for k in ("a=1", "a=1/2", "a=1/3")
        }
        self.assertFalse(r8.evaluate_a4_share_fades(bad_span)["fades"])

        # Only 2 lattice spacings MUST fail
        bad_spacings = {"a=1": good_power["a=1"], "a=1/2": good_power["a=1/2"]}
        self.assertFalse(r8.evaluate_a4_share_fades(bad_spacings)["fades"])

        # Constant (non-fading) eta MUST fail
        flat = {
            k: {"distances": dists, "eta": [0.5 for _ in dists]}
            for k in ("a=1", "a=1/2", "a=1/3")
        }
        self.assertFalse(r8.evaluate_a4_share_fades(flat)["fades"])

    def test_validate_area_receipt_controls(self) -> None:
        good = {
            "schema": r8.SCHEMA_VERSION,
            "kernel_authority": 0,
            "epistemic_label": "computed_not_proved",
            "a1_checks": {
                "a1_all_passed": True,
                "check1_1d_fermion": {"passed": True},
                "check2_3d_massless_boson": {"passed": True},
                "check3_2d_fermion_gk": {"passed": True},
                "check4_mpmath_cliff": {"passed": True},
            },
        }
        r8.validate_area_receipt(good)

        bad_ka = dict(good, kernel_authority=1)
        with self.assertRaises(ValueError):
            r8.validate_area_receipt(bad_ka)

        bad_a1 = dict(good, a1_checks=dict(good["a1_checks"], a1_all_passed=False))
        with self.assertRaises(ValueError):
            r8.validate_area_receipt(bad_a1)

    def test_motzkin_and_fredkin_exact_combinatorics(self) -> None:
        # Check s=2 Motzkin chain matches arXiv:1408.1657 sqrt(n) asymptotic scaling
        # (converging monotonically to 1.0 up to the O(1) discrete ballot shift)
        m64 = r8.motzkin_half_chain_entropy(64, s=2, base="bits")
        m256 = r8.motzkin_half_chain_entropy(256, s=2, base="bits")
        m1024 = r8.motzkin_half_chain_entropy(1024, s=2, base="bits")
        r64 = m64["entropy"] / m64["asymptotic_leading"]
        r256 = m256["entropy"] / m256["asymptotic_leading"]
        r1024 = m1024["entropy"] / m1024["asymptotic_leading"]
        self.assertLess(r64, r256)
        self.assertLess(r256, r1024)
        self.assertAlmostEqual(r1024, 1.0, delta=0.03)
        self.assertGreater(m256["entropy"], 1.8 * m64["entropy"])

        # Colored Fredkin (Dyck) chain also grows as sqrt(n) for s=2
        f64 = r8.fredkin_half_chain_entropy(64, s=2, base="nats")
        f256 = r8.fredkin_half_chain_entropy(256, s=2, base="nats")
        self.assertGreater(f256["entropy"], 1.7 * f64["entropy"])

    def test_geometry_helpers_1d_to_4d_and_gioev_klich_formula(self) -> None:
        self.assertEqual(len(r8.box_sites((2, 3, 2, 2))), 24)
        self.assertEqual(r8.box_surface_faces((5,)), 2)
        self.assertEqual(r8.box_surface_faces((4, 6)), 20)
        self.assertEqual(r8.box_surface_faces((3, 4, 5)), 94)
        self.assertEqual(r8.box_surface_faces((2, 2, 2, 2)), 64)
        # 2D ball of radius 1 centered at origin = 5 sites (origin + 4 neighbors), 12 cut bonds
        b2 = r8.ball_sites(2, 1.0, center_shift=0.0)
        self.assertEqual(len(b2), 5)
        self.assertEqual(r8.ball_surface_faces(b2), 12)
        # 3D ball of radius 1 = 7 sites, 30 cut bonds
        b3 = r8.ball_sites(3, 1.0, center_shift=0.0)
        self.assertEqual(len(b3), 7)
        self.assertEqual(r8.ball_surface_faces(b3), 30)

        # Gioev-Klich exact constants (quant-ph/0504151 Eq. (1))
        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("tight_binding", mu=0.0), 2.0 / 3.0, places=14)
        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("tight_binding", mu=-1.0), 4.0 / 9.0, places=14)
        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("circular", k_f=1.5), 1.0 / math.pi, places=14)


@unittest.skipUnless(HAS_NUMPY, "numpy required for matrix parity and numerical checks")
class TestR8AreaSymmetryAndNumericalParity(unittest.TestCase):
    """Exact parity tests: 2^d symmetry blocks vs full matrices, slab k-separation, and A1."""

    def test_boson_symmetry_blocks_match_full_matrix_1d_2d_3d_4d(self) -> None:
        # Test both even and odd side lengths across 1D, 2D, 3D, and 4D using exact periodic FFT correlators
        cases = [
            (1, (16,), (7,)),
            (1, (16,), (8,)),
            (2, (10, 10), (4, 5)),
            (2, (10, 10), (4, 4)),
            (3, (6, 6, 6), (3, 4, 3)),
            (3, (6, 6, 6), (4, 4, 4)),
            (4, (4, 4, 4, 4), (2, 3, 2, 2)),
            (4, (4, 4, 4, 4), (3, 3, 3, 3)),
        ]
        for dim, lat_shape, box_shape in cases:
            corrs = r8.boson_finite_periodic_correlators(lat_shape, mass=0.5)
            x_tab, p_tab = corrs["X"], corrs["P"]
            res_full = r8.boson_box_entropy(
                dim, box_shape, mass=0.5, use_symmetry=False, correlator_tables=(x_tab, p_tab)
            )
            res_sym = r8.boson_box_entropy(
                dim, box_shape, mass=0.5, use_symmetry=True, use_axis_degeneracy=True,
                correlator_tables=(x_tab, p_tab),
            )
            self.assertAlmostEqual(
                res_sym["entropy"], res_full["entropy"], places=11,
                msg=f"Boson parity mismatch for dim={dim}, box={box_shape}",
            )

    def test_fermion_symmetry_blocks_match_full_matrix_1d_2d_3d(self) -> None:
        # 1D odd and even
        c1 = r8.fermion_1d_half_filling_correlator(15)
        for L in (7, 12):
            s_full = r8.fermion_box_entropy(c1[:L], (L,), use_symmetry=False)["entropy"]
            s_sym = r8.fermion_box_entropy(c1[:L], (L,), use_symmetry=True)["entropy"]
            self.assertAlmostEqual(s_sym, s_full, places=12)

        # 2D non-square and square (both half-filled and smooth tight-binding)
        for mu in (0.0, -1.0):
            c2 = r8.fermion_2d_tight_binding_correlator(9, mu=mu, n_quad=256)
            for shape in ((5, 6), (6, 6), (7, 7)):
                s_full = r8.fermion_box_entropy(c2, shape, use_symmetry=False)["entropy"]
                s_sym = r8.fermion_box_entropy(c2, shape, use_symmetry=True)["entropy"]
                self.assertAlmostEqual(s_sym, s_full, places=12)

        # 3D synthetic reflection-symmetric positive-definite fermion correlator
        import numpy as np

        lat = (6, 6, 6)
        k_axes = [2.0 * math.pi * np.fft.fftfreq(n) for n in lat]
        kx, ky, kz = np.meshgrid(*k_axes, indexing="ij")
        eps = -2.0 * (np.cos(kx) + np.cos(ky) + np.cos(kz))
        c3 = np.fft.ifftn((eps <= -0.5).astype(np.float64)).real
        for shape in ((3, 4, 3), (4, 4, 4)):
            s_full = r8.fermion_box_entropy(c3, shape, use_symmetry=False)["entropy"]
            s_sym = r8.fermion_box_entropy(c3, shape, use_symmetry=True)["entropy"]
            self.assertAlmostEqual(s_sym, s_full, places=12)

    def test_ball_symmetry_blocks_match_full_matrix_2d_and_3d(self) -> None:
        # 2D fermion ball (both site-centered and cell-centered)
        c2 = r8.fermion_2d_tight_binding_correlator(10, mu=-1.0, n_quad=256)
        for shift in (0.0, 0.5):
            s_full = r8.fermion_ball_entropy(c2, 2, 2.6, center_shift=shift, use_symmetry=False)["entropy"]
            s_sym = r8.fermion_ball_entropy(c2, 2, 2.6, center_shift=shift, use_symmetry=True)["entropy"]
            self.assertAlmostEqual(s_sym, s_full, places=12)

        # 3D boson ball (using finite periodic correlator via direct block assembly)
        corrs = r8.boson_finite_periodic_correlators((10, 10, 10), mass=0.6)
        x_tab, p_tab = corrs["X"], corrs["P"]
        sites = r8.ball_sites(3, 2.1, center_shift=0.0)
        s_full, _ = r8.boson_entropy_from_xp(
            r8.assemble_full_matrix_from_kernel(x_tab, sites),
            r8.assemble_full_matrix_from_kernel(p_tab, sites),
        )
        xb = r8.assemble_ball_parity_blocks(x_tab, 3, 2.1, center_shift=0.0)
        pb = r8.assemble_ball_parity_blocks(p_tab, 3, 2.1, center_shift=0.0)
        s_sym = sum(r8.boson_entropy_from_xp(x, p)[0] for (_, x), (_, p) in zip(xb, pb))
        self.assertAlmostEqual(s_sym, s_full, places=11)

    def test_slab_transverse_momentum_separation_matches_full_periodic_lattice(self) -> None:
        import numpy as np

        # 2D boson slab: infinite along x (approximated by N_x=256), periodic N_y=6, thickness w=4
        n_x, n_y, w = 256, 6, 4
        corrs = r8.boson_finite_periodic_correlators((n_x, n_y), mass=0.7)
        slab_sites = [(x, y) for x in range(w) for y in range(n_y)]
        # Periodic displacement along y, open along x
        x_mat = np.zeros((len(slab_sites), len(slab_sites)), dtype=np.float64)
        p_mat = np.zeros_like(x_mat)
        for i, (xi, yi) in enumerate(slab_sites):
            for j, (xj, yj) in enumerate(slab_sites):
                dx = abs(xi - xj) % n_x
                dy = (yi - yj) % n_y
                x_mat[i, j] = corrs["X"][dx, dy]
                p_mat[i, j] = corrs["P"][dx, dy]
        s_full_per_cell = r8.boson_entropy_from_xp(x_mat, p_mat)[0] / n_y
        s_sep = r8.boson_slab_entropy_per_cell(2, w, mass=0.7, transverse_sizes=(n_y,))
        self.assertAlmostEqual(s_sep["entropy_per_transverse_cell"], s_full_per_cell, places=8)

        # 2D fermion slab: periodic N_y=8, thickness w=4
        n_x_f, n_y_f, w_f = 512, 8, 4
        kx = 2.0 * math.pi * np.fft.fftfreq(n_x_f)
        ky = 2.0 * math.pi * np.fft.fftfreq(n_y_f)
        kx_g, ky_g = np.meshgrid(kx, ky, indexing="ij")
        occ = (-2.0 * (np.cos(kx_g) + np.cos(ky_g)) <= -0.7).astype(np.float64)
        c_full_tab = np.fft.ifftn(occ).real
        f_sites = [(x, y) for x in range(w_f) for y in range(n_y_f)]
        c_mat = np.zeros((len(f_sites), len(f_sites)), dtype=np.float64)
        for i, (xi, yi) in enumerate(f_sites):
            for j, (xj, yj) in enumerate(f_sites):
                c_mat[i, j] = c_full_tab[(xi - xj) % n_x_f, (yi - yj) % n_y_f]
        sf_full_per_cell = r8.fermion_entropy_from_corr(c_mat)[0] / n_y_f
        sf_sep = r8.fermion_slab_entropy_per_cell(2, w_f, mu=-0.7, transverse_sizes=(n_y_f,))
        self.assertAlmostEqual(sf_sep["entropy_per_transverse_cell"], sf_full_per_cell, places=3)

    def test_general_boson_cov_and_quench_engine(self) -> None:
        import numpy as np

        # Equilibrium parity: general 2n x 2n covariance matches X-P Cholesky engine
        corrs = r8.boson_finite_periodic_correlators((32,), mass=0.5)
        sites = r8.box_sites((6,))
        x_a = r8.assemble_full_matrix_from_kernel(corrs["X"], sites)
        p_a = r8.assemble_full_matrix_from_kernel(corrs["P"], sites)
        s_xp, _ = r8.boson_entropy_from_xp(x_a, p_a)
        gamma = np.block([[x_a, np.zeros_like(x_a)], [np.zeros_like(x_a), p_a]])
        s_gen, _ = r8.boson_entropy_from_general_cov(gamma)
        self.assertAlmostEqual(s_gen, s_xp, places=11)

        # Post-quench state (R != 0) produces strictly larger entanglement than ground state
        q_corrs = r8.boson_finite_periodic_correlators(
            (32,), mass=0.5, quench={"mass_0": 4.0, "time": 3.0}
        )
        xq = r8.assemble_full_matrix_from_kernel(q_corrs["X"], sites)
        pq = r8.assemble_full_matrix_from_kernel(q_corrs["P"], sites)
        rq = r8.assemble_full_matrix_from_kernel(q_corrs["R"], sites)
        self.assertGreater(float(np.max(np.abs(rq))), 1e-3)
        gamma_q = np.block([[xq, rq], [rq.T, pq]])
        s_q, diag_q = r8.boson_entropy_from_general_cov(gamma_q)
        self.assertTrue(diag_q.safe)
        self.assertGreater(s_q, s_xp)

    def test_a1_check1_1d_gapless_fermion_passes(self) -> None:
        c1 = r8.run_a1_check1_1d_fermion()
        self.assertTrue(c1["passed"])
        self.assertLess(c1["rel_err_ols"], 0.01)

    def test_a1_check3_2d_fermion_gioev_klich_fast_sizes(self) -> None:
        c3 = r8.run_a1_check3_2d_fermion_gioev_klich(sizes=(12, 16, 20, 24, 32, 40, 48))
        self.assertTrue(c3["smooth_convex"]["passed_3pct"])
        self.assertLess(c3["half_filling"]["rel_err_3term"], 0.03)


@unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy+scipy required for 3D Schwinger-Bessel checks")
class TestR8AreaSciPy3DBoson(unittest.TestCase):
    """3D Schwinger-Bessel infinite-lattice correlator & plate/cube consistency tests."""

    def test_3d_massless_plate_and_small_cubes(self) -> None:
        plate = r8.boson_slab_entropy_per_cell(3, 24, mass=0.0, n_quad=32)
        self.assertAlmostEqual(plate["entropy_per_surface_cell"], 0.02425715, places=6)

        x_tab, p_tab = r8.boson_nd_infinite_correlators(3, 6, mass=0.0)
        # Check discrete Laplacian P(0,0,0) = 6 X(0,0,0) - 6 X(1,0,0)
        self.assertAlmostEqual(float(p_tab[0, 0, 0]), 6.0 * float(x_tab[0, 0, 0] - x_tab[1, 0, 0]), places=12)

        # Symmetry block vs full matrix on 4x4x4 infinite-lattice cube
        c_full = r8.boson_box_entropy(3, (4, 4, 4), mass=0.0, use_symmetry=False, correlator_tables=(x_tab, p_tab))
        c_sym = r8.boson_box_entropy(3, (4, 4, 4), mass=0.0, use_symmetry=True, correlator_tables=(x_tab, p_tab))
        self.assertAlmostEqual(c_sym["entropy"], c_full["entropy"], places=11)


@unittest.skipUnless(HAS_NUMPY and HAS_MPMATH, "numpy+mpmath required for 50-digit cliff probe")
class TestR8AreaMpmathCliff(unittest.TestCase):
    """50-digit mpmath reference parity & fail-closed cliff capture."""

    def test_a1_check4_mpmath_precision_cliff_passes(self) -> None:
        c4 = r8.run_a1_check4_precision_cliff_mpmath()
        self.assertTrue(c4["passed"])
        self.assertEqual(c4["missed_cliffs_count"], 0)
        self.assertIsNotNone(c4["boson_ir_cliff_cond"])
        self.assertIsNotNone(c4["fermion_cliff_gap"])


if __name__ == "__main__":
    unittest.main()
