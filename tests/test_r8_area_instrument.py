#!/usr/bin/env python3
"""Unit tests for campaigns/r8_area_instrument.py (Round 8 AREA clean-room instrument).

Pure-stdlib tests run under bare Python >= 3.10 (including `guard_mutation.py`);
exact symmetry-block parity, slab separation, MI cancellation, complex/anisotropic
guards, and A1 numerical checks run under `numpy`, with `scipy`/`mpmath` checks
enabled whenever those packages are present.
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

        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_fermion_fp64_guard(
                matrix_dim=4,
                entropy=0.5,
                raw_eigenvalues=[-1e-6, 0.2, 0.8, 1.0],
                fail_closed=True,
            )

        with self.assertRaises(r8.PrecisionCliffError):
            r8.check_fermion_fp64_guard(
                matrix_dim=8,
                entropy=1.0e-7,
                raw_eigenvalues=[0.0, 0.0, 0.0, 1e-9, 1.0 - 1e-9, 1.0, 1.0, 1.0],
                fail_closed=True,
            )

    def test_mi_subtraction_guard_positive_control(self) -> None:
        ok = r8._check_mi_subtraction_guard(
            mi_raw=1.0e-3,
            est_abs_err=1.0e-14,
            hard_reasons=[],
            guard_config=r8.PrecisionGuardConfig(),
            fail_closed=True,
        )
        self.assertTrue(ok["safe"])

    def test_mi_subtraction_guard_rejects_cancellation_cliff(self) -> None:
        # Catastrophic subtraction cliff (est_rel_err = 1e-5 > 1e-8) MUST fail closed
        with self.assertRaises(r8.PrecisionCliffError):
            r8._check_mi_subtraction_guard(
                mi_raw=1.0e-9,
                est_abs_err=1.0e-14,
                hard_reasons=[],
                guard_config=r8.PrecisionGuardConfig(),
                fail_closed=True,
            )

        # Negative cancellation noise beyond floor MUST fail closed
        with self.assertRaises(r8.PrecisionCliffError):
            r8._check_mi_subtraction_guard(
                mi_raw=-1.0e-13,
                est_abs_err=1.0e-14,
                hard_reasons=[],
                guard_config=r8.PrecisionGuardConfig(),
                fail_closed=True,
            )

    # --- A2 Positive Controls & Critic False-YES Negative Controls ---

    def test_a2_positive_control_log_violation(self) -> None:
        sizes = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        entropies = [
            L * (0.5 * math.log(L) + 1.2 + 1e-4 * math.sin(L)) for L in sizes
        ]
        res = r8.evaluate_a2_area_break(sizes, entropies, dimension=2)
        self.assertTrue(res["growth_seen"])
        self.assertTrue(res["breaks_area_rule"])
        self.assertEqual(res["verdict"], "growth seen up to size 64")
        self.assertNotIn("breaks the area rule", res["verdict"])
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertTrue(res["doubling_ok"])
        self.assertLess(res["doubling_rel_change"], 0.01)
        self.assertGreaterEqual(res["delta_bic_vs_bounded_null"], 2.0)

    def test_a2_tiny_gap_1e4_chain_uses_finite_size_growth_wording(self) -> None:
        # A gapped chain with tiny gap 1e-4 (xi ~ 1e4, asymptotically area-law) looks
        # like growth on L = 8..128 -> verdict MUST say "growth seen up to size 128",
        # NEVER bare "breaks the area rule" (2027-01-01 Amendment 3).
        L128 = [8, 12, 16, 20, 24, 32, 48, 64, 96, 128]
        xi = 1.0e4
        ents = [(1.0 / 3.0) * math.log(L * xi / math.hypot(L, xi)) for L in L128]
        res = r8.evaluate_a2_area_break(L128, ents, dimension=1)
        self.assertTrue(res["growth_seen"])
        self.assertEqual(res["verdict"], "growth seen up to size 128")
        self.assertNotIn("breaks the area rule", res["verdict"])

    def test_a2_passes_on_all_planned_table4_grids_and_true_growth_laws(self) -> None:
        # Verify EVERY planned AREA-2 grid in docs/research/2027-01-01_r8_area_plan.md
        # cleanly passes evaluate_a2_area_break for genuine log, power-law, and volume-law growth!
        planned_grids = [
            (2, [4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80]),
            (3, [3, 4, 5, 6, 7, 8, 10, 12, 14, 16]),
            (1, [8, 12, 16, 20, 24, 32, 48, 64, 96, 128]),
            (1, [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]),
            (2, [3, 4, 5, 6, 7, 8, 10, 12, 14, 16]),
            (2, [3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24]),
            (1, [6, 8, 12, 16, 20, 24, 32, 40, 48, 64]),
        ]
        for dim, grid in planned_grids:
            ent_log = [(L ** (dim - 1)) * (1.0 + 0.5 * math.log(L)) for L in grid]
            res = r8.evaluate_a2_area_break(grid, ent_log, dimension=dim)
            self.assertTrue(
                res["breaks_area_rule"],
                msg=f"Planned Table 4 grid dim={dim} grid={grid} failed: {res['failure_reasons']}",
            )
            res_sub = r8.evaluate_a2_area_break(
                grid,
                [(L ** (dim - 1)) * (1.0 + 0.5 * math.log(L) + 0.4 / L) for L in grid],
                dimension=dim,
                include_subleading_inv_l=True,
            )
            self.assertTrue(
                res_sub["breaks_area_rule"],
                msg=f"Planned Table 4 grid (sub=True) dim={dim} failed: {res_sub['failure_reasons']}",
            )

        # Volume law & power law
        L64 = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        res_vol = r8.evaluate_a2_area_break(
            L64, [L * (0.3 * L + 1.1) for L in L64], dimension=2, growth_fn=lambda L: L
        )
        self.assertTrue(res_vol["breaks_area_rule"])

        res_pow = r8.evaluate_a2_area_break(
            L64, [L * (0.4 * (L ** 0.4) + 1.1) for L in L64], dimension=2, growth_fn=lambda L: L ** 0.4
        )
        self.assertTrue(res_pow["breaks_area_rule"])

        # Pre-registration enforcement (forbids in-sample gamma tuning)
        res_unreg = r8.evaluate_a2_area_break(
            L64,
            [L * (0.4 * (L ** 0.4) + 1.1) for L in L64],
            dimension=2,
            growth_fn=lambda L: L ** 0.4,
            growth_exponent_pre_registered=False,
        )
        self.assertFalse(res_unreg["breaks_area_rule"])

    def test_a2_rejects_all_critic_bounded_area_law_counterexamples(self) -> None:
        # Every single bounded area-law curve approaching sigma from below MUST return
        # "no growth above area seen up to size L" (CRITICAL-1 regression suite)!
        L32 = [4, 6, 8, 10, 12, 16, 20, 24, 28, 32]
        L64 = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        L256 = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]

        cases = [
            ("pure_area_law", 2, L64, [L * (1.25 + 1e-3 * math.cos(L)) for L in L64], False),
            ("3D_boson_poly", 3, L32, [6 * L * L * (0.02425 - 0.011 / L + 0.025 / (L * L)) for L in L32], False),
            ("exp_sat_L20", 2, L64, [L * (1.0 - math.exp(-L / 20.0)) for L in L64], False),
            ("rational_L16", 2, L64, [L * (1.25 - 5.0 / (L + 16.0)) for L in L64], False),
            ("rational_L24", 2, L64, [L * (1.25 - 5.0 / (L + 24.0)) for L in L64], False),
            ("rational_L40", 2, L64, [L * (1.25 - 5.0 / (L + 40.0)) for L in L64], False),
            ("inv_log_subT", 2, L64, [L * (1.25 - 1.0 / math.log(L)) for L in L64], True),
            ("inv_pow_0p2", 2, L64, [L * (1.25 - L ** (-0.2)) for L in L64], False),
            ("inv_pow_0p25", 2, L64, [L * (1.25 - L ** (-0.25)) for L in L64], False),
            ("1D_gapped_xi200", 1, L256, [(1.0 / 3.0) * math.log(L * 200.0 / math.hypot(L, 200.0)) for L in L256], False),
        ]
        for label, dim, grid, ents, sub in cases:
            res = r8.evaluate_a2_area_break(grid, ents, dimension=dim, include_subleading_inv_l=sub)
            self.assertFalse(
                res["breaks_area_rule"],
                msg=f"CRITICAL-1 false-YES on {label}: {res}",
            )
            self.assertEqual(res["verdict"], f"no growth above area seen up to size {grid[-1]}")

    def test_a2_rejects_bounded_null_only_curve_for_bic_mutant(self) -> None:
        # Crafted specifically so 99.9% CIs pass, doubling < 10%, AND upper/lower slope
        # does NOT collapse (b_hi > b_lo), isolating the bounded-null BIC guard!
        L64 = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        ents = [L * (1.25 - 5.0 / (L + 40.0)) for L in L64]
        res = r8.evaluate_a2_area_break(L64, ents, dimension=2)
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertTrue(res["doubling_ok"])
        self.assertLessEqual(res["upper_slope_drop"], r8.A2_MAX_UPPER_SLOPE_DROP)
        self.assertGreaterEqual(res["terminal_slope_ratio"], r8.A2_MIN_TERMINAL_SLOPE_RATIO)
        self.assertLess(res["delta_bic_vs_bounded_null"], r8.A2_MIN_DELTA_BIC)
        self.assertFalse(res["breaks_area_rule"])

    def test_a2_rejects_upper_half_slope_collapse_isolating_mutant(self) -> None:
        # Piecewise curve: linear in ln(L) for L <= 32, then gently bent down on upper half
        # so upper_slope_drop > 0.10 while doubling_ok (< 10% on nested [0..32] vs [0..64])
        # and terminal slope stays >= 0.90 of mid, isolating upper_slope_drop!
        sizes = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        # Make slope = 1.00 on [8..32] and 0.85 on [32..64]:
        # nested [0..64] slope ~ 0.96 (< 5% doubling drift!), mid_slope=0.85, last_slope=0.85 (ratio=1.0),
        # upper_slope_drop = (1.00 - 0.85) / 0.96 = 0.156 > 0.10!
        y_vals = [
            1.0 + 1.00 * math.log(L) if L <= 32 else 1.0 + 1.00 * math.log(32.0) + 0.85 * (math.log(L) - math.log(32.0))
            for L in sizes
        ]
        ents = [L * y for L, y in zip(sizes, y_vals)]
        res = r8.evaluate_a2_area_break(
            sizes, ents, dimension=2, min_delta_bic=-1e9, min_terminal_slope_ratio=0.0
        )
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertTrue(res["doubling_ok"])
        self.assertGreater(res["upper_slope_drop"], r8.A2_MAX_UPPER_SLOPE_DROP)
        self.assertFalse(res["breaks_area_rule"])

    def test_a2_rejects_doubling_drift_over_10pct(self) -> None:
        # Construct data where ONLY doubling_rel_change >= 10% fails (upward kink so
        # upper_slope_drop < 0 and terminal_slope_ratio > 1; relax BIC to isolate doubling mutant)
        sizes = [8, 12, 16, 20, 24, 32, 40, 48, 56, 64]
        y_vals = [
            1.0 + 0.50 * math.log(L) if L <= 32 else 1.0 + 0.50 * math.log(32.0) + 1.20 * (math.log(L) - math.log(32.0))
            for L in sizes
        ]
        ents = [L * y for L, y in zip(sizes, y_vals)]
        res = r8.evaluate_a2_area_break(sizes, ents, dimension=2, min_delta_bic=-1e9)
        self.assertTrue(res["all_ci_exclude_zero"])
        self.assertLessEqual(res["upper_slope_drop"], r8.A2_MAX_UPPER_SLOPE_DROP)
        self.assertGreaterEqual(res["terminal_slope_ratio"], r8.A2_MIN_TERMINAL_SLOPE_RATIO)
        self.assertGreaterEqual(res["doubling_rel_change"], 0.10)
        self.assertFalse(res["breaks_area_rule"])
        self.assertEqual(res["verdict"], "no growth above area seen up to size 64")

    # --- A3 Positive Controls, Boundary-Hit, Key Parity, Feasibility & Audit Guards ---

    def _make_valid_a3_methods(self) -> tuple[dict[str, tuple[float, float]], dict[str, dict[str, object]]]:
        bounds = {"J1": (-4.0, 4.0), "J2": (-4.0, 4.0), "J3": (-4.0, 4.0)}
        methods = {
            "gradient": {
                "values": [0.35 + 0.0012 * i for i in range(50)],
                "best_params": {"J1": 1.2, "J2": -0.35, "J3": 0.12},
                "uv_cap_ratio": 0.72,
                "precision_safe": True,
            },
            "evolutionary": {
                "values": [0.36 + 0.0012 * i for i in range(50)],
                "best_params": {"J1": 1.22, "J2": -0.34, "J3": 0.11},
                "uv_cap_ratio": 0.74,
                "precision_safe": True,
            },
            "random_multistart": {
                "values": [0.34 + 0.0012 * i for i in range(50)],
                "best_params": {"J1": 1.18, "J2": -0.36, "J3": 0.13},
                "uv_cap_ratio": 0.71,
                "precision_safe": True,
            },
        }
        return bounds, methods

    def test_a3_positive_control_three_methods(self) -> None:
        bounds, methods = self._make_valid_a3_methods()
        res = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertTrue(res["verified"], msg=f"Unexpected failure: {res['failure_reasons']}")
        self.assertFalse(res["boundary_limited"])
        self.assertEqual(res["verdict"], "largest found")
        self.assertLessEqual(res["rel_spread"], 0.05)

    def test_a3_rejects_fewer_than_50_starts(self) -> None:
        bounds, methods = self._make_valid_a3_methods()
        methods["evolutionary"]["values"] = [0.36 + 0.0012 * i for i in range(49)]
        res = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertFalse(res["verified"])
        self.assertEqual(res["verdict"], "unconfirmed_search")

    def test_a3_flags_boundary_limited_on_box_or_uv_cap(self) -> None:
        # All 3 methods pass every audit check & agree tightly, but optimum sits on J1 = 4.0 -> boundary_limited!
        bounds, methods = self._make_valid_a3_methods()
        methods["gradient"]["best_params"] = {"J1": 4.0, "J2": 0.1, "J3": 0.0}
        methods["evolutionary"]["best_params"] = {"J1": 3.999, "J2": 0.1, "J3": 0.0}
        methods["random_multistart"]["best_params"] = {"J1": 3.998, "J2": 0.1, "J3": 0.0}
        res_box = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertFalse(res_box["verified"])
        self.assertTrue(res_box["boundary_limited"])
        self.assertEqual(res_box["verdict"], "boundary_limited")

        # Optimum sits on UV spectrum cap (uv_cap_ratio = 0.9995, feasible <= 1.0 + tol) -> boundary_limited!
        bounds2, methods2 = self._make_valid_a3_methods()
        methods2["gradient"]["uv_cap_ratio"] = 0.9995
        methods2["evolutionary"]["uv_cap_ratio"] = 0.9998
        methods2["random_multistart"]["uv_cap_ratio"] = 0.9992
        res_uv = r8.evaluate_a3_largest_found(methods2, bounds=bounds2)
        self.assertFalse(res_uv["verified"])
        self.assertTrue(res_uv["boundary_limited"])
        self.assertEqual(res_uv["verdict"], "boundary_limited")

    def test_a3_rejects_omitted_boundary_audit_metadata(self) -> None:
        # Omitting bounds / best_params / uv_cap_ratio / precision_safe / start diversity MUST fail closed!
        res_bare = r8.evaluate_a3_largest_found(
            {
                "gradient": {"n_starts": 50, "best_value": 0.41},
                "evolutionary": {"n_starts": 50, "best_value": 0.41},
                "random_multistart": {"n_starts": 50, "best_value": 0.41},
            }
        )
        self.assertFalse(res_bare["verified"])
        self.assertEqual(res_bare["verdict"], "unconfirmed_search")
        self.assertTrue(any("missing_bounds" in r for r in res_bare["failure_reasons"]))

        # Omitting ONLY uv_cap_ratio on one method still fails closed
        bounds, methods = self._make_valid_a3_methods()
        del methods["gradient"]["uv_cap_ratio"]
        res_no_uv = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertFalse(res_no_uv["verified"])
        self.assertEqual(res_no_uv["verdict"], "unconfirmed_search")

    def test_a3_rejects_param_bounds_key_mismatch(self) -> None:
        # Typo "j1" instead of "J1" MUST fail closed (never silently skip the bound check!)
        bounds, methods = self._make_valid_a3_methods()
        methods["gradient"]["best_params"] = {"j1": 4.0, "J2": -0.35, "J3": 0.12}
        res = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertFalse(res["verified"])
        self.assertEqual(res["verdict"], "unconfirmed_search")
        self.assertTrue(any("param_bounds_key_mismatch" in r for r in res["failure_reasons"]))

        # Sequence length mismatch MUST also fail closed!
        seq_bounds = [(-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)]
        _, seq_methods = self._make_valid_a3_methods()
        for m in seq_methods.values():
            m["best_params"] = [1.2, -0.35, 0.12]
        seq_methods["gradient"]["best_params"] = [1.2, -0.35]
        res_seq = r8.evaluate_a3_largest_found(seq_methods, bounds=seq_bounds)
        self.assertFalse(res_seq["verified"])
        self.assertEqual(res_seq["verdict"], "unconfirmed_search")
        self.assertTrue(any("param_bounds_length_mismatch" in r for r in res_seq["failure_reasons"]))

    def test_a3_rejects_strictly_infeasible_solution_as_constraint_violated(self) -> None:
        # Parameter strictly outside box bound (J1 = 4.5 > 4.0) MUST be unconfirmed_search / constraint_violated,
        # NOT boundary_limited!
        bounds, methods = self._make_valid_a3_methods()
        methods["gradient"]["best_params"] = {"J1": 4.5, "J2": -0.35, "J3": 0.12}
        res_box = r8.evaluate_a3_largest_found(methods, bounds=bounds)
        self.assertFalse(res_box["verified"])
        self.assertEqual(res_box["verdict"], "unconfirmed_search")
        self.assertTrue(any("constraint_violated" in r for r in res_box["failure_reasons"]))

        # uv_cap_ratio = 1.05 > 1.0 + tol MUST also be unconfirmed_search / constraint_violated!
        bounds2, methods2 = self._make_valid_a3_methods()
        methods2["gradient"]["uv_cap_ratio"] = 1.05
        res_uv = r8.evaluate_a3_largest_found(methods2, bounds=bounds2)
        self.assertFalse(res_uv["verified"])
        self.assertEqual(res_uv["verdict"], "unconfirmed_search")
        self.assertTrue(any("constraint_violated" in r for r in res_uv["failure_reasons"]))

    def test_a3_rejects_degenerate_starts_precision_fail_and_spread(self) -> None:
        bounds, methods = self._make_valid_a3_methods()
        methods["gradient"]["values"] = [0.41] * 50
        self.assertFalse(r8.evaluate_a3_largest_found(methods, bounds=bounds)["verified"])

        bounds2, methods2 = self._make_valid_a3_methods()
        methods2["gradient"]["precision_safe"] = False
        self.assertFalse(r8.evaluate_a3_largest_found(methods2, bounds=bounds2)["verified"])

        bounds3, methods3 = self._make_valid_a3_methods()
        methods3["evolutionary"]["values"] = [0.20 + 0.001 * i for i in range(50)]
        self.assertFalse(r8.evaluate_a3_largest_found(methods3, bounds=bounds3)["verified"])

    # --- A4 Positive Controls & Critic Loophole Negative Controls ---

    def _make_good_a4_power(self) -> dict[str, dict[str, object]]:
        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        return {
            "a=1": {
                "spacing": 1.0,
                "distances": dists,
                "eta": [0.00550 * (d ** -2.01) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00550, "eta_2w": 0.00552}],
                "box_length": 64.0,
            },
            "a=1/2": {
                "spacing": 0.5,
                "distances": dists,
                "eta": [0.00554 * (d ** -2.00) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00554, "eta_2w": 0.00555}],
                "box_length": 64.0,
            },
            "a=1/3": {
                "spacing": 1.0 / 3.0,
                "distances": dists,
                "eta": [0.00553 * (d ** -1.99) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00553, "eta_2w": 0.00554}],
                "box_length": 64.0,
            },
        }

    def test_a4_positive_controls_power_and_exponential(self) -> None:
        good_power = self._make_good_a4_power()
        res_ok = r8.evaluate_a4_share_fades(good_power, decay_law="power_law")
        self.assertTrue(res_ok["fades"], msg=f"Unexpected failure: {res_ok['failure_reasons']}")
        self.assertEqual(res_ok["verdict"], "fades")

        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        good_exp = {
            "a=1": {
                "spacing": 1.0,
                "distances": dists,
                "eta": [0.0200 * math.exp(-0.996 * d) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.0075, "eta_2w": 0.0075}],
            },
            "a=1/2": {
                "spacing": 0.5,
                "distances": dists,
                "eta": [0.0203 * math.exp(-1.000 * d) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.0075, "eta_2w": 0.0075}],
            },
            "a=1/3": {
                "spacing": 1.0 / 3.0,
                "distances": dists,
                "eta": [0.0201 * math.exp(-1.003 * d) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.0075, "eta_2w": 0.0075}],
            },
        }
        res_exp = r8.evaluate_a4_share_fades(good_exp, decay_law="exponential")
        self.assertTrue(res_exp["fades"], msg=f"Unexpected failure: {res_exp['failure_reasons']}")

    def test_a4_positive_controls_run2_refined_spacings_half_third_quarter(self) -> None:
        # 2027-01-01 Amendment 1: Run-2 refined spacings a = 1/2, 1/3, 1/4 over d_phys in [1, 12]
        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        run2_power = {
            "a=1/2": {
                "spacing": 0.5,
                "distances": dists,
                "eta": [0.00554 * (d ** -2.00) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00554, "eta_2w": 0.00555}],
                "box_length": 64.0,
            },
            "a=1/3": {
                "spacing": 1.0 / 3.0,
                "distances": dists,
                "eta": [0.00553 * (d ** -1.99) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00553, "eta_2w": 0.00554}],
                "box_length": 64.0,
            },
            "a=1/4": {
                "spacing": 0.25,
                "distances": dists,
                "eta": [0.00552 * (d ** -2.00) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.00552, "eta_2w": 0.00553}],
                "box_length": 64.0,
            },
        }
        res_r2 = r8.evaluate_a4_share_fades(run2_power, decay_law="power_law")
        self.assertTrue(res_r2["fades"], msg=f"Unexpected Run-2 failure: {res_r2['failure_reasons']}")
        self.assertEqual(res_r2["verdict"], "fades")

    def test_a4_rejects_non_saturated_3d_fermi_surface_thickness_growth(self) -> None:
        # Simulates a 3D Fermi surface: fixed-w slice looks decaying, but doubling w -> 2w
        # raises eta(d) by +25% (ln(w/d) growth) -> MUST fail thickness saturation guard!
        bad_fermi = self._make_good_a4_power()
        for rec in bad_fermi.values():
            rec["w_doubling_checks"] = [{"distance": 1.0, "eta_w": 0.050, "eta_2w": 0.064}]
        res = r8.evaluate_a4_share_fades(bad_fermi, decay_law="power_law")
        self.assertFalse(res["fades"])
        self.assertTrue(any("thickness_not_saturated" in r for r in res["failure_reasons"]))

    def test_a4_rejects_diverging_continuum_prefactor(self) -> None:
        # Same decay exponent alpha = 2.0 across all 3 spacings, but prefactor diverges as 1/a^2!
        # Disable pointwise check so ONLY prefactor_spread > max_prefactor_spread fires for mutant!
        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        div_pref = {
            "a=1": {
                "spacing": 1.0,
                "distances": dists,
                "eta": [0.005 * (d ** -2.0) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.005, "eta_2w": 0.005}],
            },
            "a=1/2": {
                "spacing": 0.5,
                "distances": dists,
                "eta": [0.020 * (d ** -2.0) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.020, "eta_2w": 0.020}],
            },
            "a=1/3": {
                "spacing": 1.0 / 3.0,
                "distances": dists,
                "eta": [0.045 * (d ** -2.0) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.045, "eta_2w": 0.045}],
            },
        }
        res = r8.evaluate_a4_share_fades(div_pref, decay_law="power_law", max_pointwise_spread=10.0)
        self.assertFalse(res["fades"])
        self.assertTrue(any("prefactor_spread" in r for r in res["failure_reasons"]))

    def test_a4_rejects_nonzero_floor_bell_sheet(self) -> None:
        # eta(d) = c_0 + C / d^2 with non-zero floor c_0 = 0.002 (Bell-pair sheet):
        # Relax R^2 and tail drift to isolate the explicit floored-BIC detector for mutation testing!
        dists = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        floored = {
            label: {
                "spacing": sp,
                "distances": dists,
                "eta": [0.002 + 0.05 * (d ** -2.0) for d in dists],
                "w_doubling_checks": [{"distance": 1.0, "eta_w": 0.052, "eta_2w": 0.052}],
            }
            for label, sp in (("a=1", 1.0), ("a=1/2", 0.5), ("a=1/3", 1.0 / 3.0))
        }
        res_strict = r8.evaluate_a4_share_fades(floored, decay_law="power_law")
        self.assertFalse(res_strict["fades"])

        res_iso = r8.evaluate_a4_share_fades(
            floored, decay_law="power_law", min_r2=0.5, max_tail_slope_drift=10.0
        )
        self.assertFalse(res_iso["fades"])
        self.assertTrue(any("nonzero_floor_detected" in r for r in res_iso["failure_reasons"]))

    def test_a4_rejects_nonoverlapping_window_duplicate_spacings_and_wraparound(self) -> None:
        # Periodic box wrap-around (d_max = 12 > 32/4 = 8)
        wrap = self._make_good_a4_power()
        wrap["a=1"]["box_length"] = 32.0
        res_wrap = r8.evaluate_a4_share_fades(wrap, decay_law="power_law")
        self.assertFalse(res_wrap["fades"])
        self.assertTrue(any("wraparound" in r for r in res_wrap["failure_reasons"]))

        # Duplicate numeric spacings
        dup = self._make_good_a4_power()
        dup["a=1/3"]["spacing"] = 0.5
        res_dup = r8.evaluate_a4_share_fades(dup, decay_law="power_law")
        self.assertFalse(res_dup["fades"])
        self.assertTrue(any("distinct_numeric_spacings" in r for r in res_dup["failure_reasons"]))

        # Disjoint / short common overlapping window (< 10x) even though each spans >= 10x
        shifted = self._make_good_a4_power()
        d_hi = [2.0, 4.0, 6.0, 10.0, 16.0, 24.0]
        shifted["a=1/3"]["distances"] = d_hi
        shifted["a=1/3"]["eta"] = [0.00553 * (d ** -1.99) for d in d_hi]
        res_win = r8.evaluate_a4_share_fades(shifted, decay_law="power_law")
        self.assertFalse(res_win["fades"])
        self.assertTrue(any("common_distance_window" in r for r in res_win["failure_reasons"]))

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

        with self.assertRaises(ValueError):
            r8.validate_area_receipt(dict(good, kernel_authority=1))
        with self.assertRaises(ValueError):
            r8.validate_area_receipt(dict(good, a1_checks=dict(good["a1_checks"], a1_all_passed=False)))

    def test_motzkin_and_fredkin_exact_combinatorics(self) -> None:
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

        f64 = r8.fredkin_half_chain_entropy(64, s=2, base="nats")
        f256 = r8.fredkin_half_chain_entropy(256, s=2, base="nats")
        self.assertGreater(f256["entropy"], 1.7 * f64["entropy"])

    def test_geometry_helpers_1d_to_4d_and_gioev_klich_formula(self) -> None:
        self.assertEqual(len(r8.box_sites((2, 3, 2, 2))), 24)
        self.assertEqual(r8.box_surface_faces((5,)), 2)
        self.assertEqual(r8.box_surface_faces((4, 6)), 20)
        self.assertEqual(r8.box_surface_faces((3, 4, 5)), 94)
        self.assertEqual(r8.box_surface_faces((2, 2, 2, 2)), 64)
        b2 = r8.ball_sites(2, 1.0, center_shift=0.0)
        self.assertEqual(len(b2), 5)
        self.assertEqual(r8.ball_surface_faces(b2), 12)
        b3 = r8.ball_sites(3, 1.0, center_shift=0.0)
        self.assertEqual(len(b3), 7)
        self.assertEqual(r8.ball_surface_faces(b3), 30)

        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("tight_binding", mu=0.0), 2.0 / 3.0, places=14)
        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("tight_binding", mu=-1.0), 4.0 / 9.0, places=14)
        self.assertAlmostEqual(r8.gioev_klich_2d_square_box_coeff("circular", k_f=1.5), 1.0 / math.pi, places=14)

    def test_axis_anisotropy_guard_stdlib_positive_control(self) -> None:
        iso_2d = [[1.0, 0.4, 0.1], [0.4, 0.2, 0.05], [0.1, 0.05, 0.02]]
        r8._assert_axis_permutation_symmetry(iso_2d, iso_2d, context="bosonic")

    def test_axis_anisotropy_guard_stdlib_rejects_anisotropic(self) -> None:
        aniso_2d = [[1.0, 0.4, 0.1], [0.8, 0.2, 0.05], [0.3, 0.05, 0.02]]
        with self.assertRaises(ValueError):
            r8._assert_axis_permutation_symmetry(aniso_2d, context="bosonic")

    def test_complex_kernel_guard_stdlib_positive_control(self) -> None:
        r8._validate_real_even_kernel([[0.5, 0.2], [0.2, 0.1]], context="test_real")

    def test_complex_kernel_guard_stdlib_rejects_complex(self) -> None:
        with self.assertRaises(ValueError):
            r8._validate_real_even_kernel([0.5 + 0.0j, 0.2j, -0.2j], context="test_complex")

    def test_effective_1d_couplings_stdlib_positive_symmetric(self) -> None:
        sym = {(1, 0): 1.0, (0, 1): 1.0, (1, 1): 0.4, (1, -1): 0.4}
        eff_m, c1d = r8._effective_1d_couplings_for_kperp(2, 0.7, sym, [0.5])
        expected_m2 = 0.49 + 2.0 * 1.0 * (1.0 - math.cos(0.5)) + 4.0 * 0.4 * (1.0 - math.cos(0.5))
        self.assertAlmostEqual(eff_m * eff_m, expected_m2, places=12)
        self.assertAlmostEqual(c1d[1], 1.0 + 0.8 * math.cos(0.5), places=12)

    def test_effective_1d_couplings_stdlib_rejects_sheared(self) -> None:
        with self.assertRaises(ValueError):
            r8._effective_1d_couplings_for_kperp(2, 0.7, {(1, 0): 1.0, (0, 1): 1.0, (1, 1): 0.4}, [0.5])
        with self.assertRaises(ValueError):
            r8._effective_1d_couplings_for_kperp(
                3, 0.7, {(1, 0, 0): 1.0, (0, 1, 0): 1.0, (0, 0, 1): 1.0, (0, 1, 1): 0.3}, [0.2, 0.4]
            )


@unittest.skipUnless(HAS_NUMPY, "numpy required for matrix parity and numerical checks")
class TestR8AreaSymmetryAndNumericalParity(unittest.TestCase):
    """Exact parity tests: 2^d symmetry blocks, anisotropy/complex guards, slabs, MI, and A1."""

    def test_boson_symmetry_blocks_match_full_matrix_1d_2d_3d_4d(self) -> None:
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
            self.assertAlmostEqual(res_sym["entropy"], res_full["entropy"], places=11)

    def test_axis_anisotropy_guard_rejects_degeneracy_and_allows_explicit_blocks(self) -> None:
        # Anisotropic 2D boson lattice: K_x = 1.0, K_y = 3.0
        corrs = r8.boson_finite_periodic_correlators(
            (10, 10), mass=0.5, couplings={(1, 0): 1.0, (0, 1): 3.0}
        )
        x_tab, p_tab = corrs["X"], corrs["P"]
        # Positive control: isotropic cube succeeds with use_axis_degeneracy=True
        iso = r8.boson_finite_periodic_correlators((10, 10), mass=0.5)
        r_iso = r8.boson_box_entropy(
            2, (4, 4), mass=0.5, use_symmetry=True, use_axis_degeneracy=True,
            correlator_tables=(iso["X"], iso["P"]),
        )
        self.assertGreater(r_iso["entropy"], 0.0)

        # Negative control: anisotropic cube MUST fail closed when use_axis_degeneracy=True
        with self.assertRaises(ValueError):
            r8.boson_box_entropy(
                2, (4, 4), mass=0.5, use_symmetry=True, use_axis_degeneracy=True,
                correlator_tables=(x_tab, p_tab),
            )

        # With use_axis_degeneracy=False, all 4 parity blocks match full matrix to 12 digits!
        s_full = r8.boson_box_entropy(
            2, (4, 4), mass=0.5, use_symmetry=False, correlator_tables=(x_tab, p_tab)
        )["entropy"]
        s_sym = r8.boson_box_entropy(
            2, (4, 4), mass=0.5, use_symmetry=True, use_axis_degeneracy=False,
            correlator_tables=(x_tab, p_tab),
        )["entropy"]
        self.assertAlmostEqual(s_sym, s_full, places=11)

    def test_complex_hermitian_kernel_guard_and_signed_assembler(self) -> None:
        import numpy as np

        # Positive control: real even kernel works in assemble_full_matrix_from_kernel
        c1 = r8.fermion_1d_half_filling_correlator(5)
        m_real = r8.assemble_full_matrix_from_kernel(c1, r8.box_sites((4,)))
        self.assertEqual(m_real.shape, (4, 4))

        # Negative control: complex Hermitian odd-in-r kernel MUST raise ValueError in ALL real-even |r| assemblers
        c_cplx = np.array([0.5 + 0.0j, 0.2j, 0.0 + 0.0j, -0.2j], dtype=np.complex128)
        with self.assertRaises(ValueError):
            r8.assemble_full_matrix_from_kernel(c_cplx, r8.box_sites((3,)))
        with self.assertRaises(ValueError):
            r8.assemble_box_parity_block(c_cplx, (3,), (1,))
        c_cplx_2d = np.zeros((5, 5), dtype=np.complex128)
        c_cplx_2d[0, 1] = 0.1j
        with self.assertRaises(ValueError):
            r8.assemble_ball_parity_blocks(c_cplx_2d, 2, 1.5)

        # Signed assembler preserves full complex Hermiticity AND supports 2-band spinor/Chern tables!
        m_signed = r8.assemble_full_matrix_from_signed_kernel(c_cplx, r8.box_sites((3,)))
        self.assertTrue(np.allclose(m_signed, m_signed.conj().T))
        self.assertAlmostEqual(complex(m_signed[1, 0]), 0.2j)
        self.assertAlmostEqual(complex(m_signed[0, 1]), -0.2j)

        # 2-band 2D Chern-insulator-style Bloch projector P_-(k) -> signed 2x2 orbital correlator
        n_lat = 6
        kx = 2.0 * math.pi * np.fft.fftfreq(n_lat)
        ky = 2.0 * math.pi * np.fft.fftfreq(n_lat)
        kxg, kyg = np.meshgrid(kx, ky, indexing="ij")
        dx = np.sin(kxg)
        dy = np.sin(kyg)
        dz = 1.0 - np.cos(kxg) - np.cos(kyg)
        en = np.sqrt(dx * dx + dy * dy + dz * dz)
        pk = np.zeros((n_lat, n_lat, 2, 2), dtype=np.complex128)
        pk[..., 0, 0] = 0.5 * (1.0 - dz / en)
        pk[..., 1, 1] = 0.5 * (1.0 + dz / en)
        pk[..., 0, 1] = -0.5 * (dx - 1j * dy) / en
        pk[..., 1, 0] = -0.5 * (dx + 1j * dy) / en
        c_orb = np.fft.ifftn(pk, axes=(0, 1))
        c_sub = r8.assemble_full_matrix_from_signed_kernel(c_orb, r8.box_sites((3, 3)))
        self.assertEqual(c_sub.shape, (18, 18))
        self.assertTrue(np.allclose(c_sub, c_sub.conj().T, atol=1e-13))
        s_chern, diag_chern = r8.fermion_entropy_from_corr(c_sub)
        self.assertTrue(diag_chern.safe)
        self.assertGreater(s_chern, 0.5)

    def test_fermion_symmetry_blocks_match_full_matrix_1d_2d_3d(self) -> None:
        import numpy as np

        c1 = r8.fermion_1d_half_filling_correlator(15)
        for L in (7, 12):
            s_full = r8.fermion_box_entropy(c1[:L], (L,), use_symmetry=False)["entropy"]
            s_sym = r8.fermion_box_entropy(c1[:L], (L,), use_symmetry=True)["entropy"]
            self.assertAlmostEqual(s_sym, s_full, places=12)

        for mu in (0.0, -1.0):
            c2 = r8.fermion_2d_tight_binding_correlator(9, mu=mu, n_quad=256)
            for shape in ((5, 6), (6, 6), (7, 7)):
                s_full = r8.fermion_box_entropy(c2, shape, use_symmetry=False)["entropy"]
                s_sym = r8.fermion_box_entropy(c2, shape, use_symmetry=True)["entropy"]
                self.assertAlmostEqual(s_sym, s_full, places=12)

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
        c2 = r8.fermion_2d_tight_binding_correlator(10, mu=-1.0, n_quad=256)
        for shift in (0.0, 0.5):
            s_full = r8.fermion_ball_entropy(c2, 2, 2.6, center_shift=shift, use_symmetry=False)["entropy"]
            s_sym = r8.fermion_ball_entropy(c2, 2, 2.6, center_shift=shift, use_symmetry=True)["entropy"]
            self.assertAlmostEqual(s_sym, s_full, places=12)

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

    def test_slab_transverse_momentum_and_multistep_couplings(self) -> None:
        import numpy as np

        # 2D boson slab with multi-step couplings (r <= 2) matches full periodic lattice!
        n_x, n_y, w = 256, 6, 4
        couplings = {(1, 0): 1.0, (0, 1): 1.0, (2, 0): 0.25, (0, 2): 0.25}
        corrs = r8.boson_finite_periodic_correlators((n_x, n_y), mass=0.7, couplings=couplings)
        slab_sites = [(x, y) for x in range(w) for y in range(n_y)]
        x_mat = np.zeros((len(slab_sites), len(slab_sites)), dtype=np.float64)
        p_mat = np.zeros_like(x_mat)
        for i, (xi, yi) in enumerate(slab_sites):
            for j, (xj, yj) in enumerate(slab_sites):
                dx = abs(xi - xj) % n_x
                dy = (yi - yj) % n_y
                x_mat[i, j] = corrs["X"][dx, dy]
                p_mat[i, j] = corrs["P"][dx, dy]
        s_full_per_cell = r8.boson_entropy_from_xp(x_mat, p_mat)[0] / n_y
        s_sep = r8.boson_slab_entropy_per_cell(2, w, mass=0.7, transverse_sizes=(n_y,), couplings=couplings)
        self.assertAlmostEqual(s_sep["entropy_per_transverse_cell"], s_full_per_cell, places=8)

        # 2D boson slab with reflection-symmetric diagonal couplings {(1,1): 0.4, (1,-1): 0.4}
        # matches full periodic lattice to 8+ digits!
        sym_diag = {(1, 0): 1.0, (0, 1): 1.0, (1, 1): 0.4, (1, -1): 0.4}
        corrs_d = r8.boson_finite_periodic_correlators((n_x, n_y), mass=0.7, couplings=sym_diag)
        xd_mat = np.zeros((len(slab_sites), len(slab_sites)), dtype=np.float64)
        pd_mat = np.zeros_like(xd_mat)
        for i, (xi, yi) in enumerate(slab_sites):
            for j, (xj, yj) in enumerate(slab_sites):
                xd_mat[i, j] = corrs_d["X"][(xi - xj) % n_x, (yi - yj) % n_y]
                pd_mat[i, j] = corrs_d["P"][(xi - xj) % n_x, (yi - yj) % n_y]
        sd_full = r8.boson_entropy_from_xp(xd_mat, pd_mat)[0] / n_y
        sd_sep = r8.boson_slab_entropy_per_cell(2, w, mass=0.7, transverse_sizes=(n_y,), couplings=sym_diag)
        self.assertAlmostEqual(sd_sep["entropy_per_transverse_cell"], sd_full, places=8)

        # Fermion infinite slab splits panels at Fermi-surface cusp k_c = arccos((-2 - mu)/2)
        f_slab = r8.fermion_slab_entropy_per_cell(2, 6, mu=-1.0, n_quad=32)
        self.assertGreater(len(f_slab["panel_edges"]), 2)
        self.assertGreater(f_slab["entropy_per_surface_cell"], 0.0)

    def test_slab_multistep_rejects_sheared_non_reflection_symmetric_couplings(self) -> None:
        # Sheared coupling {(1,0): 1.0, (0,1): 1.0, (1,1): 0.4} (missing (1,-1)) MUST fail closed!
        sheared = {(1, 0): 1.0, (0, 1): 1.0, (1, 1): 0.4}
        with self.assertRaises(ValueError):
            r8.boson_slab_entropy_per_cell(2, 4, mass=0.7, transverse_sizes=(6,), couplings=sheared)
        # 3D sheared transverse coupling {(0,1,1): 0.3} (missing (0,1,-1)) MUST also fail closed!
        sheared_3d = {(1, 0, 0): 1.0, (0, 1, 0): 1.0, (0, 0, 1): 1.0, (0, 1, 1): 0.3}
        with self.assertRaises(ValueError):
            r8.boson_slab_entropy_per_cell(3, 4, mass=0.7, transverse_sizes=(4, 4), couplings=sheared_3d)

    def test_mutual_information_1d_and_slab_cancellation_guard(self) -> None:
        # Short separation passes cleanly
        ok = r8.boson_mutual_information_1d(4, 2, 4, mass=0.8, fail_closed=True)
        self.assertTrue(ok["mi_diagnostic"]["safe"])
        self.assertGreater(ok["mutual_info"], 1e-4)

        # Huge separation triggers fail-closed PrecisionCliffError (zero silent clamping!)
        with self.assertRaises(r8.PrecisionCliffError):
            r8.boson_mutual_information_1d(4, 20, 4, mass=0.8, fail_closed=True)

        # 3D massless facing slabs: I(A, B)/A * d^2 is positive & near Casini-Huerta kappa_B = 5.54e-3
        mi3 = r8.boson_mutual_information_slabs(3, 12, 4, 12, mass=0.0, n_quad=16, fail_closed=True)
        self.assertTrue(mi3["mi_diagnostic"]["safe"])
        kappa_est = mi3["mutual_info_per_area"] * (4.0 ** 2)
        self.assertGreater(kappa_est, 0.003)
        self.assertLess(kappa_est, 0.009)

    def test_general_boson_cov_and_quench_engine(self) -> None:
        import numpy as np

        corrs = r8.boson_finite_periodic_correlators((32,), mass=0.5)
        sites = r8.box_sites((6,))
        x_a = r8.assemble_full_matrix_from_kernel(corrs["X"], sites)
        p_a = r8.assemble_full_matrix_from_kernel(corrs["P"], sites)
        s_xp, _ = r8.boson_entropy_from_xp(x_a, p_a)
        gamma = np.block([[x_a, np.zeros_like(x_a)], [np.zeros_like(x_a), p_a]])
        s_gen, _ = r8.boson_entropy_from_general_cov(gamma)
        self.assertAlmostEqual(s_gen, s_xp, places=11)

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
    """3D Schwinger-Bessel infinite-lattice correlator, plate/cube consistency & real A2 negative control."""

    def test_3d_massless_plate_small_cubes_and_real_a2_negative_control(self) -> None:
        plate = r8.boson_slab_entropy_per_cell(3, 24, mass=0.0, n_quad=32)
        self.assertAlmostEqual(plate["entropy_per_surface_cell"], 0.02425715, places=6)

        x_tab, p_tab = r8.boson_nd_infinite_correlators(3, 12, mass=0.0)
        self.assertAlmostEqual(float(p_tab[0, 0, 0]), 6.0 * float(x_tab[0, 0, 0] - x_tab[1, 0, 0]), places=12)

        c_full = r8.boson_box_entropy(
            3, (4, 4, 4), mass=0.0, use_symmetry=False, correlator_tables=(x_tab[:4, :4, :4], p_tab[:4, :4, :4])
        )
        c_sym = r8.boson_box_entropy(
            3, (4, 4, 4), mass=0.0, use_symmetry=True, correlator_tables=(x_tab[:4, :4, :4], p_tab[:4, :4, :4])
        )
        self.assertAlmostEqual(c_sym["entropy"], c_full["entropy"], places=11)

        # Real 3D massless boson cubes + real 2D gapped boson boxes MUST return "no growth above area seen"!
        L_3d = [3, 4, 5, 6, 8, 10, 12]
        S_3d = [
            r8.boson_box_entropy(
                3, (L, L, L), mass=0.0, correlator_tables=(x_tab[:L, :L, :L], p_tab[:L, :L, :L])
            )["entropy"]
            for L in L_3d
        ]
        res_3d = r8.evaluate_a2_area_break(L_3d, S_3d, dimension=3)
        self.assertFalse(res_3d["breaks_area_rule"])
        self.assertEqual(res_3d["verdict"], "no growth above area seen up to size 12")

        x2, p2 = r8.boson_nd_infinite_correlators(2, 16, mass=0.5)
        L_2d = [4, 6, 8, 10, 12, 14, 16]
        S_2d = [
            r8.boson_box_entropy(2, (L, L), mass=0.5, correlator_tables=(x2[:L, :L], p2[:L, :L]))["entropy"]
            for L in L_2d
        ]
        res_2d = r8.evaluate_a2_area_break(L_2d, S_2d, dimension=2)
        self.assertFalse(res_2d["breaks_area_rule"])
        self.assertEqual(res_2d["verdict"], "no growth above area seen up to size 16")


@unittest.skipUnless(HAS_NUMPY and HAS_MPMATH, "numpy+mpmath required for 50-digit cliff probe")
class TestR8AreaMpmathCliff(unittest.TestCase):
    """50-digit mpmath reference parity & fail-closed cliff capture (incl. MI subtraction)."""

    def test_a1_check4_mpmath_precision_cliff_passes(self) -> None:
        c4 = r8.run_a1_check4_precision_cliff_mpmath()
        self.assertTrue(c4["passed"])
        self.assertEqual(c4["missed_cliffs_count"], 0)
        self.assertIsNotNone(c4["boson_ir_cliff_cond"])
        self.assertIsNotNone(c4["fermion_cliff_gap"])
        self.assertIsNotNone(c4["mi_cliff_separation"])


if __name__ == "__main__":
    unittest.main()
