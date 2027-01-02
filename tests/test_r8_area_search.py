#!/usr/bin/env python3
"""Unit tests for campaigns/r8_area_search.py (Round 8 AREA-3 search suite).

Runs cleanly under BOTH bare Python >= 3.10 stdlib (zero third-party imports at
module top level) AND `venv-gpu8` (full numpy/scipy/mpmath parity, symmetry,
Chern, sheared signed-kernel, and 50-digit mpmath verification checks).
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
from campaigns import r8_area_search as s3

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_MPMATH = importlib.util.find_spec("mpmath") is not None


class TestR8AreaSearchStdlib(unittest.TestCase):
    """Pure-stdlib tests for orbit specs, bounds, gap ladder, starts, and receipt validation."""

    def test_canonical_nonzero_offsets_counts_and_range(self) -> None:
        o1 = s3.canonical_nonzero_offsets(1, 3)
        o2 = s3.canonical_nonzero_offsets(2, 3)
        o3 = s3.canonical_nonzero_offsets(3, 3)
        self.assertEqual(len(o1), 3)
        self.assertEqual(len(o2), 24)
        self.assertEqual(len(o3), 171)
        for offsets in (o1, o2, o3):
            seen = set(offsets)
            self.assertEqual(len(seen), len(offsets))
            for d in offsets:
                self.assertGreaterEqual(max(abs(c) for c in d), 1)
                self.assertLessEqual(max(abs(c) for c in d), 3)
                neg = tuple(-c for c in d)
                self.assertNotIn(neg, seen)

    def test_boson_parameter_specs_all_tracks_and_bounds(self) -> None:
        s1a = s3.boson_parameter_spec(1, "A")
        s2a = s3.boson_parameter_spec(2, "A")
        s2b1 = s3.boson_parameter_spec(2, "B1")
        s2b2 = s3.boson_parameter_spec(2, "B2")
        s3a = s3.boson_parameter_spec(3, "A")
        s3b1_full = s3.boson_parameter_spec(3, "B1", compact_3d_aniso=False)
        s3b1_cmp = s3.boson_parameter_spec(3, "B1", compact_3d_aniso=True)
        s3b2 = s3.boson_parameter_spec(3, "B2")

        self.assertEqual(len(s1a["param_names"]), 3)
        self.assertEqual(len(s2a["param_names"]), 9)
        self.assertEqual(len(s2b1["param_names"]), 15)
        self.assertEqual(len(s2b2["param_names"]), 24)
        self.assertEqual(len(s3a["param_names"]), 19)
        self.assertEqual(len(s3b1_full["param_names"]), 63)
        self.assertEqual(len(s3b1_cmp["param_names"]), 27)
        self.assertEqual(len(s3b2["param_names"]), 31)

        # Every exhaustive spec partitions all canonical offsets with zero duplicates
        for spec, expected_bonds in ((s1a, 3), (s2a, 24), (s2b1, 24), (s2b2, 24), (s3a, 171), (s3b1_full, 171)):
            flat = [d for offs in spec["orbit_map"].values() for d in offs]
            self.assertEqual(len(flat), expected_bonds)
            self.assertEqual(len(set(flat)), expected_bonds)
            self.assertEqual(spec["uv_cap_sq"], 16.0 * spec["dim"])
            for bnd in spec["bounds"].values():
                self.assertEqual(bnd, (-4.0, 4.0))

        # Verify cap_mult scaling (0.5x, 1.0x, 2.0x) on both bosons and fermions
        for cm in s3.CAP_MULTIPLIERS:
            sb = s3.boson_parameter_spec(2, "A", cap_mult=cm)
            self.assertAlmostEqual(sb["uv_cap_sq"], 32.0 * cm, places=12)
            self.assertAlmostEqual(sb["coupling_bound"], 4.0 * cm, places=12)
            sf = s3.fermion_parameter_spec(2, "A_chern", cap_mult=cm)
            self.assertAlmostEqual(sf["w_max"], 8.0 * cm, places=12)
            self.assertAlmostEqual(sf["harmonic_bound"], 2.0 * cm, places=12)

    def test_fermion_parameter_specs_bounds_and_harmonics(self) -> None:
        cases = [
            (1, "A"),
            (1, "B2"),
            (2, "A_chern"),
            (2, "A_even"),
            (2, "B1"),
            (2, "B2"),
            (3, "A"),
            (3, "B1"),
            (3, "B2"),
        ]
        for dim, track in cases:
            spec = s3.fermion_parameter_spec(dim, track)
            self.assertEqual(spec["w_max"], 4.0 * dim)
            self.assertEqual(set(spec["param_names"]), set(spec["bounds"].keys()))
            for pname, entries in spec["terms"].items():
                is_const = any(trig == "const" for _, trig, _, _ in entries)
                lo, hi = spec["bounds"][pname]
                if is_const:
                    self.assertEqual((lo, hi), (-4.0 * dim, 4.0 * dim))
                else:
                    self.assertEqual((lo, hi), (-2.0, 2.0))
                for pauli, trig, delta, _ in entries:
                    self.assertIn(pauli, (0, 1, 2))
                    self.assertIn(trig, ("const", "cos", "sin"))
                    self.assertEqual(len(delta), dim)
                    if trig != "const":
                        self.assertGreaterEqual(max(abs(c) for c in delta), 1)
                        self.assertLessEqual(max(abs(c) for c in delta), 3)

    def test_gap_ladder_thickness_and_saturation_flags(self) -> None:
        for gap in s3.GAP_LADDER_UNSATURATED:
            info = s3.ladder_thickness_for_gap(gap)
            self.assertFalse(info["finite_thickness_saturated"], msg=f"gap={gap} should not be saturated")
            self.assertGreaterEqual(info["w_over_xi"], 4.0 - 1e-12)
            self.assertGreaterEqual(info["thickness_w"], 24)
            self.assertLessEqual(info["thickness_w"], 64)
            self.assertEqual(info["thickness_w"] % 2, 0)

        for gap in s3.GAP_LADDER_SATURATED_EXPLORATORY:
            info = s3.ladder_thickness_for_gap(gap)
            self.assertTrue(info["finite_thickness_saturated"], msg=f"gap={gap} must be flagged saturated")
            self.assertEqual(info["thickness_w"], 64)
            self.assertLess(info["w_over_xi"], 4.0)

    def test_track_b2_sheared_couplings_rejected_by_real_even_slab_guard(self) -> None:
        spec = s3.boson_parameter_spec(2, "B2")
        theta = {n: 0.0 for n in spec["param_names"]}
        theta["K_sh_1_0"] = 1.0
        theta["K_sh_0_1"] = 1.0
        theta["K_sh_1_1"] = 0.6
        theta["K_sh_1_m1"] = -0.3
        couplings = s3.boson_params_to_couplings(spec, theta)
        with self.assertRaises(ValueError):
            r8._effective_1d_couplings_for_kperp(2, 1.0, couplings, [0.5])

    def test_latin_hypercube_starts_distinct_and_bounded(self) -> None:
        bounds = [(-4.0, 4.0), (-2.0, 2.0), (-1.0, 3.0)]
        pts_a = s3._latin_hypercube_starts(50, bounds, s3.SEED_BASE_GRADIENT)
        pts_b = s3._latin_hypercube_starts(50, bounds, s3.SEED_BASE_GRADIENT)
        self.assertEqual(pts_a, pts_b)
        self.assertEqual(len(pts_a), 50)
        self.assertEqual(len({tuple(round(x, 12) for x in p) for p in pts_a}), 50)
        for p in pts_a:
            for val, (lo, hi) in zip(p, bounds):
                self.assertGreaterEqual(val, lo)
                self.assertLessEqual(val, hi)

    def test_validate_area3_receipt_positive_and_fail_closed(self) -> None:
        good = {
            "schema": s3.SCHEMA_VERSION,
            "kernel_authority": 0,
            "epistemic_label": "computed_not_proved",
            "plan_commit": s3.PLAN_COMMIT,
            "hunts": {
                "boson_1d_trackA": {
                    "a3_evaluation": {
                        "criterion": "A3",
                        "verdict": "boundary_limited",
                        "boundary_limited": True,
                        "verified": False,
                    }
                }
            },
        }
        s3.validate_area3_receipt(good)

        with self.assertRaises(ValueError):
            s3.validate_area3_receipt(dict(good, kernel_authority=1))
        with self.assertRaises(ValueError):
            s3.validate_area3_receipt(dict(good, plan_commit="0000000"))
        with self.assertRaises(ValueError):
            s3.validate_area3_receipt(
                dict(
                    good,
                    hunts={
                        "bad": {
                            "a3_evaluation": {
                                "criterion": "A3",
                                "verdict": "largest found",
                                "boundary_limited": True,
                                "verified": True,
                            }
                        }
                    },
                )
            )
        with self.assertRaises(ValueError):
            s3.validate_area3_receipt(dict(good, note="/" + "home" + "/example/secret"))
        # Mismatch between max(values) and best_value MUST fail closed
        bad_mv = dict(
            good,
            hunts={
                "boson_1d_trackA": {
                    "a3_evaluation": {
                        "criterion": "A3",
                        "verdict": "boundary_limited",
                        "boundary_limited": True,
                        "verified": False,
                    },
                    "method_results": {
                        "m1": {"values": [0.3, 0.5], "best_value": 0.4},
                    },
                }
            },
        )
        with self.assertRaises(ValueError):
            s3.validate_area3_receipt(bad_mv)


@unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, "numpy and scipy required for numerical parity checks")
class TestR8AreaSearchNumericalParity(unittest.TestCase):
    """Exact parity, symmetry, Chern, sheared signed-kernel, and mpmath tests."""

    def test_boson_1d_batched_matches_instrument_graded_gl(self) -> None:
        spec = s3.boson_parameter_spec(1, "A")
        theta = [0.6, -0.8, 1.4]
        ver = s3.verify_boson_winner_exact(spec, theta, m_gap=0.8, thickness=16)
        self.assertTrue(ver["precision_safe"])
        self.assertLess(ver["instrument_crosscheck"]["rel_diff_vs_fft"], 1e-11)
        self.assertLess(ver["quad_rel_diff"], 1e-10)

    def test_boson_2d_trackB2_sheared_complex_kperp_matches_signed_kernel_exact(self) -> None:
        spec = s3.boson_parameter_spec(2, "B2")
        th = {n: 0.0 for n in spec["param_names"]}
        th["K_sh_1_0"] = 1.0
        th["K_sh_0_1"] = 1.0
        th["K_sh_1_1"] = 0.7
        th["K_sh_1_m1"] = -0.35
        th["K_sh_2_m1"] = 0.25
        th_vec = [th[n] for n in spec["param_names"]]
        ver = s3.verify_boson_winner_exact(spec, th_vec, m_gap=1.0, thickness=12)
        self.assertTrue(ver["precision_safe"])
        chk = ver["instrument_crosscheck"]
        self.assertTrue(chk["signed_guard_safe"])
        self.assertLess(chk["signed_vs_kperp_rel_diff"], 1e-12)

    def test_boson_2d_trackA_and_B1_reflection_and_axis_symmetry(self) -> None:
        # Track A obeys exact axis swap (SameInAllDirections) AND k_y -> -k_y reflection symmetry!
        spec_a = s3.boson_parameter_spec(2, "A")
        th_a = [0.5, -0.7, 0.9, -1.1, 0.2, -0.3, 0.4, -0.2, 0.1]
        d_min, d_max = s3.exact_boson_dispersion_extrema(spec_a, th_a)
        ev_a = s3._BosonSlabEvaluator(spec_a, m_gap=1.0, thickness=12, n_kx=128, n_kperp=64)
        r_half = ev_a.evaluate(th_a, project=False, d_min_exact=d_min, d_max_exact=d_max)
        # Compare against Track B2 evaluator (full [-pi, pi) periodic mesh without reflection reduction)
        spec_b2 = s3.boson_parameter_spec(2, "B2")
        cmap = s3.boson_params_to_couplings(spec_a, th_a)
        th_b2 = [cmap[spec_b2["orbit_map"][n][0]] for n in spec_b2["param_names"]]
        ev_full = s3._BosonSlabEvaluator(spec_b2, m_gap=1.0, thickness=12, n_kx=128, n_kperp=128)
        r_full = ev_full.evaluate(th_b2, project=False, d_min_exact=d_min, d_max_exact=d_max)
        self.assertAlmostEqual(r_half["sigma"], r_full["sigma"], delta=1e-8)
        # Axis-swap invariance via Track B1 view (x <-> y)
        spec_b1 = s3.boson_parameter_spec(2, "B1")
        th_b1 = [cmap[spec_b1["orbit_map"][n][0]] for n in spec_b1["param_names"]]
        ver_b1 = s3.verify_boson_winner_exact(spec_b1, th_b1, m_gap=1.0, thickness=12)
        self.assertEqual(len(ver_b1["face_sigmas"]), 2)
        self.assertAlmostEqual(ver_b1["face_sigmas"][0], ver_b1["face_sigmas"][1], delta=1e-12)

    def test_fermion_2d_chern_quantization_and_signed_kernel_parity(self) -> None:
        # Classic QWZ Chern insulator: d_z = 1.0 + cos kx + cos ky, d_x = sin kx, d_y = sin ky -> |C| = 1
        spec = s3.fermion_parameter_spec(2, "A_chern")
        th = {n: 0.0 for n in spec["param_names"]}
        th["c0_z"] = 1.0
        th["dz_0_1"] = 1.0
        th["dxy_s_1_0"] = 1.0
        th_vec = [th[n] for n in spec["param_names"]]
        chern_1 = s3.compute_2d_chern_number(spec, th_vec, n_grid=64)
        self.assertAlmostEqual(abs(chern_1), 1.0, places=5)

        # Range-3 harmonic QWZ: d_z = 1.0 + cos(3kx) + cos(3ky), d_x = sin(3kx), d_y = sin(3ky) -> |C| = 9!
        th3 = {n: 0.0 for n in spec["param_names"]}
        th3["c0_z"] = 1.0
        th3["dz_0_3"] = 1.0
        th3["dxy_s_3_0"] = 1.0
        chern_9 = s3.compute_2d_chern_number(spec, [th3[n] for n in spec["param_names"]], n_grid=64)
        self.assertAlmostEqual(abs(chern_9), 9.0, places=4)

        # Exact parity between batched complex-k_perp evaluator and full 2D periodic signed-kernel matrix
        ev_c = s3._FermionSlabEvaluator(spec, delta_gap=1.0, thickness=8, n_kx=48, n_kperp=12)
        ver = s3.verify_fermion_winner_exact(spec, th_vec, delta_gap=1.0, thickness=8)
        self.assertTrue(ver["feasible"])
        self.assertTrue(ver["precision_safe"])
        self.assertTrue(ver["instrument_crosscheck"]["signed_guard_safe"])

        # Exact match on the same finite 48 x 12 periodic strip
        import numpy as np

        spec_b2_view = dict(spec, track="B2")
        ev_per = s3._FermionSlabEvaluator(spec_b2_view, delta_gap=1.0, thickness=8, n_kx=48, n_kperp=12)
        r_per = ev_per.evaluate(ver["theta"], canonicalize=False, allow_penalized_infeasible=True)
        self.assertAlmostEqual(
            r_per["sigma"],
            ver["instrument_crosscheck"]["sigma_signed_kernel"],
            places=11,
        )

    def test_fermion_2d_trackB1_reflection_symmetry_exact(self) -> None:
        spec_b1 = s3.fermion_parameter_spec(2, "B1")
        th = {n: 0.0 for n in spec_b1["param_names"]}
        th["c0_z"] = 0.4
        th["dz_3_0"] = 1.5
        th["dz_1_1"] = -0.6
        th["dy_s_3_0"] = 1.1
        th["dy_s_1_1"] = 0.4
        th["c0_x"] = 0.7
        th["dx_c_0_2"] = -0.3
        th_vec = [th[n] for n in spec_b1["param_names"]]
        ev_half = s3._FermionSlabEvaluator(spec_b1, delta_gap=0.5, thickness=8, n_kx=64, n_kperp=64)
        spec_full = dict(spec_b1, track="B2")
        ev_full = s3._FermionSlabEvaluator(spec_full, delta_gap=0.5, thickness=8, n_kx=64, n_kperp=128)
        r1 = ev_half.evaluate(th_vec, canonicalize=False, allow_penalized_infeasible=True)
        r2 = ev_full.evaluate(th_vec, canonicalize=False, allow_penalized_infeasible=True)
        self.assertAlmostEqual(r1["sigma"], r2["sigma"], delta=1e-8)

        # Pointwise k_y -> -k_y reflection invariance of d(kx, ky) to machine precision
        import numpy as np

        d_slab = np.tensordot(ev_full.f_slab, np.asarray(th_vec, dtype=np.float64), axes=(1, 0))
        max_refl_diff = max(
            float(np.max(np.abs(d_slab[:, :, j] - d_slab[:, :, (128 - j) % 128])))
            for j in range(1, 64)
        )
        self.assertLess(max_refl_diff, 1e-14)

        # Also verify Track A-Chern exact D_4 axis-swap symmetry (sigma_x0 == sigma_x1)!
        spec_ac = s3.fermion_parameter_spec(2, "A_chern")
        th_ac = {n: 0.0 for n in spec_ac["param_names"]}
        th_ac["c0_z"] = 1.0
        th_ac["dz_0_1"] = 1.0
        th_ac["dz_0_3"] = 0.4
        th_ac["dxy_s_1_0"] = 1.0
        th_ac["dxy_s_2_1"] = -0.3
        th_ac_vec = [th_ac[n] for n in spec_ac["param_names"]]
        ev_ac_x = s3._FermionSlabEvaluator(spec_ac, delta_gap=0.5, thickness=8, n_kx=64, n_kperp=64)
        rot_terms = {
            pname: [(pauli, trig, (d[1], d[0]), mult) for pauli, trig, d, mult in tlist]
            for pname, tlist in spec_ac["terms"].items()
        }
        ev_ac_y = s3._FermionSlabEvaluator(
            dict(spec_ac, terms=rot_terms, track="B2"), delta_gap=0.5, thickness=8, n_kx=64, n_kperp=128
        )
        ev_ac_y_half = s3._FermionSlabEvaluator(
            dict(spec_ac, terms=rot_terms, track="A_chern"), delta_gap=0.5, thickness=8, n_kx=64, n_kperp=64
        )
        rx = ev_ac_x.evaluate(th_ac_vec, canonicalize=False, allow_penalized_infeasible=True)
        ry_half = ev_ac_y_half.evaluate(th_ac_vec, canonicalize=False, allow_penalized_infeasible=True)
        ry_full = ev_ac_y.evaluate(th_ac_vec, canonicalize=False, allow_penalized_infeasible=True)
        self.assertAlmostEqual(rx["sigma"], ry_half["sigma"], delta=1e-13)
        self.assertAlmostEqual(rx["sigma"], ry_full["sigma"], delta=1e-7)

    def test_continuous_extrema_accuracy_frustrated_r3(self) -> None:
        # 1D boson D(k) = 2*K1*(1-cos k) + 2*K2*(1-cos 2k) with K1=-1, K2=1:
        # f(x) = -2(1-x) + 2(1 - (2x^2-1)) = 2 + 2x - 4x^2 on x in [-1, 1]
        # max at x = 1/4: f(1/4) = 2.25; min at x = -1: f(-1) = -4.0
        spec = s3.boson_parameter_spec(1, "A")
        d_min, d_max = s3.exact_boson_dispersion_extrema(spec, [-1.0, 1.0, 0.0])
        self.assertAlmostEqual(d_min, -4.0, places=9)
        self.assertAlmostEqual(d_max, 2.25, places=9)

        # 1D fermion: d_z = 2 cos(3k), d_x = 1, d_y = 0 -> min |d| = 1.0, max |d| = sqrt(5)
        fspec = s3.fermion_parameter_spec(1, "A")
        fth = [0.0] * len(fspec["param_names"])
        fth[fspec["param_names"].index("az_3")] = 2.0
        fth[fspec["param_names"].index("c0_x")] = 1.0
        fmin, fmax = s3.exact_fermion_norm_extrema(fspec, fth)
        self.assertAlmostEqual(fmin, 1.0, places=9)
        self.assertAlmostEqual(fmax, math.sqrt(5.0), places=9)

    def test_mini_three_optimizer_boson_1d_honestly_flags_boundary_limited(self) -> None:
        res = s3.run_boson_hunt(
            1,
            "A",
            m_gap=1.0,
            thickness=16,
            n_starts=6,
            seed_offset=10,
            lbfgs_maxiter=8,
            de_pop=8,
            de_gens=8,
            pattern_iters=5,
        )
        ev = res["a3_evaluation"]
        # All 3 optimizers converge tightly onto K(3) at the UV cap -> uv_cap_ratio >= 0.999!
        self.assertGreater(res["winner"]["sigma"], 0.38)
        self.assertGreater(res["winner"]["uv_cap_ratio"], 0.999)
        self.assertTrue(ev["boundary_limited"])
        self.assertFalse(ev["verified"])
        self.assertEqual(ev["verdict"], "boundary_limited")
        for rec in res["method_results"].values():
            self.assertAlmostEqual(max(rec["values"]), rec["best_value"], places=12)

    def test_cap_mult_exact_scale_invariance_collapse(self) -> None:
        # Boson exact scale invariance: (2x cap, m=1.0) == (1x cap, m=1/sqrt(2)) at same w
        sb2 = s3.boson_parameter_spec(1, "A", cap_mult=2.0)
        sb1 = s3.boson_parameter_spec(1, "A", cap_mult=1.0)
        v2 = s3.verify_boson_winner_exact(sb2, [0.4, -0.6, 5.0], m_gap=1.0, thickness=16, run_instrument_crosscheck=False)
        v1 = s3.verify_boson_winner_exact(sb1, [0.2, -0.3, 2.5], m_gap=1.0 / math.sqrt(2.0), thickness=16, run_instrument_crosscheck=False)
        self.assertAlmostEqual(v2["sigma"], v1["sigma"], places=12)

        # Fermion exact scale invariance: (2x cap, Delta=1.0) == (1x cap, Delta=0.5) at same w
        sf2 = s3.fermion_parameter_spec(1, "A", cap_mult=2.0)
        sf1 = s3.fermion_parameter_spec(1, "A", cap_mult=1.0)
        th2 = [0.0] * len(sf2["param_names"])
        th2[sf2["param_names"].index("az_3")] = 3.6
        th2[sf2["param_names"].index("by_3")] = 1.0
        th1 = [0.5 * x for x in th2]
        vf2 = s3.verify_fermion_winner_exact(sf2, th2, delta_gap=1.0, thickness=16, run_instrument_crosscheck=False)
        vf1 = s3.verify_fermion_winner_exact(sf1, th1, delta_gap=0.5, thickness=16, run_instrument_crosscheck=False)
        self.assertAlmostEqual(vf2["sigma"], vf1["sigma"], places=12)

    @unittest.skipUnless(HAS_MPMATH, "mpmath required for 50-digit spot checks")
    def test_mpmath_50digit_spot_check_boson_sheared_and_fermion_chern(self) -> None:
        # Build minimal hunt dict for sheared 2D boson and 2D Chern fermion
        b_spec = s3.boson_parameter_spec(2, "B2")
        b_th = {n: 0.0 for n in b_spec["param_names"]}
        b_th["K_sh_1_0"] = 1.0
        b_th["K_sh_0_1"] = 1.0
        b_th["K_sh_1_1"] = 0.6
        b_th["K_sh_1_m1"] = -0.3
        b_ver = s3.verify_boson_winner_exact(b_spec, [b_th[n] for n in b_spec["param_names"]], m_gap=1.0, thickness=8)

        f_spec = s3.fermion_parameter_spec(2, "A_chern")
        f_th = {n: 0.0 for n in f_spec["param_names"]}
        f_th["c0_z"] = 1.0
        f_th["dz_0_1"] = 1.0
        f_th["dxy_s_1_0"] = 1.0
        f_ver = s3.verify_fermion_winner_exact(f_spec, [f_th[n] for n in f_spec["param_names"]], delta_gap=1.0, thickness=8)

        hunts = {
            "boson_2d_trackB2": {"particle": "boson", "dim": 2, "track": "B2", "m_gap": 1.0, "winner": b_ver, "exhaustive_r3": True},
            "fermion_2d_trackA_chern": {"particle": "fermion", "dim": 2, "track": "A_chern", "delta_gap": 1.0, "winner": f_ver},
        }
        mp_res = s3.run_mpmath_spot_checks(hunts, dps=50)
        for key in ("boson_2d_trackB2", "fermion_2d_trackA_chern"):
            self.assertTrue(mp_res[key]["passed"], msg=f"mp50 check failed for {key}: {mp_res[key]}")
            self.assertLess(mp_res[key]["rel_err"], 1e-12)


if __name__ == "__main__":
    unittest.main()
