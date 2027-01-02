"""Unit tests & fail-closed anti-trap controls for campaigns.r8_order_worlds_train (ORDER-1a)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import unittest

from campaigns import map4b_single_order_discriminability as map4b
from campaigns import r8_order_worlds_train as mod

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import numpy as _np  # type: ignore[import-not-found]
    HAS_NUMPY = True
except ImportError:
    _np = None
    HAS_NUMPY = False

try:
    import torch as _torch  # type: ignore[import-not-found]
    HAS_TORCH = True
except ImportError:
    _torch = None
    HAS_TORCH = False


class TestOrderStdlibAndGeometry(unittest.TestCase):
    def test_zero_third_party_top_level_imports(self) -> None:
        """Top-level imports in r8_order_worlds_train.py must remain strictly Python stdlib."""
        src = (REPO_ROOT / "campaigns" / "r8_order_worlds_train.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"numpy", "torch", "scipy", "sklearn", "networkx", "jax", "pandas"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertTrue(
            top_imports.isdisjoint(forbidden),
            f"Forbidden top-level imports detected: {sorted(top_imports & forbidden)}",
        )
        self.assertEqual(mod.KERNEL_AUTHORITY, 0)
        self.assertEqual(mod.EPISTEMIC_BANNER, "computed, not proved")

    def test_exact_geometry_matches_map4b_and_nd_volumes(self) -> None:
        """4D de Sitter volume and equal-volume flat matching agree with MAP-4b to < 1e-13."""
        for h_tau in mod.DS_H_TAU_GRID:
            v_r8 = mod.desitter_diamond_volume(4, h_tau, H=1.0)
            v_m4 = map4b.desitter4_upright_volume(h_tau, H=1.0)
            self.assertLessEqual(abs(v_r8 - v_m4) / v_m4, 1e-13)

            l_r8 = mod.matched_flat_diamond_length_nd(4, h_tau, H=1.0)
            l_m4 = map4b.matched_flat_diamond_length(h_tau, H=1.0)
            self.assertLessEqual(abs(l_r8 - l_m4) / l_m4, 1e-13)

            # Equal-volume identity holds in all dimensions d = 2..5
            for dim in mod.TRAIN_DIMS:
                v_ds = mod.desitter_diamond_volume(dim, h_tau, H=1.0)
                l_eq = mod.matched_flat_diamond_length_nd(dim, h_tau, H=1.0)
                v_fl = mod.flat_diamond_volume(dim, l_eq)
                self.assertLessEqual(abs(v_ds - v_fl) / v_ds, 1e-13)

        # Flat small-curvature limit: V_dS(dim, h_tau) / V_flat(dim, h_tau) -> 1 as h_tau -> 0
        eps = 1e-3
        for dim in mod.TRAIN_DIMS:
            v_ds = mod.desitter_diamond_volume(dim, eps, H=1.0)
            v_fl = mod.flat_diamond_volume(dim, eps)
            self.assertLessEqual(abs(v_ds - v_fl) / v_fl, 1e-5)

        # Exact Myrheim-Meyer ordering fractions for flat diamonds
        self.assertAlmostEqual(mod.f2_myrheim_meyer(2.0), 0.5, places=12)
        self.assertAlmostEqual(mod.f2_myrheim_meyer(3.0), 8.0 / 35.0, places=12)
        self.assertAlmostEqual(mod.f2_myrheim_meyer(4.0), 0.1, places=12)
        self.assertAlmostEqual(mod.f2_myrheim_meyer(5.0), 128.0 / 3003.0, places=12)


class TestSpacetimeAndFakeWorldGenerators(unittest.TestCase):
    def test_all_spacetime_families_dims_regions_valid_and_deterministic(self) -> None:
        """Every (spacetime, dim, region) produces deterministic, valid strict posets with label=1."""
        n_pts = 48
        for fam in ("flat", "ds", "ads"):
            for dim in mod.TRAIN_DIMS:
                for region in mod.TRAIN_REGIONS:
                    curv = 0.0 if fam == "flat" else 1.0
                    seed = mod.derive_world_seed(fam, n_pts, "test", 0, dim=dim, region=region)
                    s1 = mod.generate_spacetime_order(fam, n_pts, dim, region, seed, curvature=curv, backend="python")
                    s2 = mod.generate_spacetime_order(fam, n_pts, dim, region, seed, curvature=curv, backend="python")
                    self.assertEqual(s1.label, 1)
                    self.assertEqual(s1.dim, dim)
                    self.assertEqual(s1.region, region)
                    self.assertEqual(s1.future_masks, s2.future_masks)
                    self.assertGreater(s1.f2, 0.0)
                    mod.assert_valid_strict_poset(s1)

    def test_desitter_4d_h_tau_grid_and_matched_flat_diamond(self) -> None:
        """4D dS diamond covers H*tau in {0.5, 1.0, 1.5, 2.0} and supports equal-volume flat matching."""
        for h_tau in mod.DS_H_TAU_GRID:
            s_ds = mod.generate_spacetime_order("ds", 48, 4, "double_cone", 101, curvature=h_tau, backend="python")
            s_fl = mod.generate_spacetime_order(
                "flat", 48, 4, "double_cone", 102, matched_flat_to_ds_h_tau=h_tau, backend="python"
            )
            self.assertEqual(s_ds.label, 1)
            self.assertEqual(s_fl.label, 1)
            self.assertAlmostEqual(s_ds.curvature, h_tau)
            self.assertIn("length_flat", s_fl.params)
            mod.assert_valid_strict_poset(s_ds)
            mod.assert_valid_strict_poset(s_fl)

    def test_flat_and_ads_small_curvature_converge_to_myrheim_meyer(self) -> None:
        """Mean f2 of flat, tiny-dS, and tiny-AdS diamonds agrees with Myrheim-Meyer p2(d)."""
        n_pts = 96
        for dim in (2, 3, 4):
            expected_p2 = mod.f2_myrheim_meyer(float(dim))
            flat_f2 = [
                mod.generate_spacetime_order("flat", n_pts, dim, "double_cone", 500 + i, backend="python").f2
                for i in range(12)
            ]
            ads_f2 = [
                mod.generate_spacetime_order("ads", n_pts, dim, "double_cone", 600 + i, curvature=0.05, backend="python").f2
                for i in range(12)
            ]
            self.assertLess(abs(sum(flat_f2) / len(flat_f2) - expected_p2), 0.035)
            self.assertLess(abs(sum(ads_f2) / len(ads_f2) - expected_p2), 0.035)

    def test_all_fake_families_valid_and_trap1_matched(self) -> None:
        """Every non-spacetime family supports matched=True and hits target_f2 within <= 0.015 on average."""
        n_pts = 128
        target_f2 = 0.10  # 4D flat Minkowski diamond benchmark
        n_trials = 8

        # 1. Layered orders k in {2, 3, 4, 5}
        for k in mod.LAYERED_K_VALUES:
            samples = [
                mod.generate_layered_order(n_pts, k, 1000 + 20 * k + i, matched=True, target_f2=target_f2, backend="python")
                for i in range(n_trials)
            ]
            mean_f2 = sum(s.f2 for s in samples) / len(samples)
            self.assertLessEqual(
                abs(mean_f2 - target_f2),
                mod.MAX_MATCHED_F2_TOL,
                f"Layered k={k} missed target_f2={target_f2}: got {mean_f2:.5f}",
            )
            for s in samples:
                self.assertEqual(s.label, 0)
                mod.assert_valid_strict_poset(s)

        # 2. Transitive percolation
        perc_samples = [
            mod.generate_transitive_percolation_order(n_pts, 2000 + i, matched=True, target_f2=target_f2, backend="python")
            for i in range(16)
        ]
        perc_mean = sum(s.f2 for s in perc_samples) / len(perc_samples)
        self.assertLessEqual(abs(perc_mean - target_f2), mod.MAX_MATCHED_F2_TOL)

        # 3. Perturbed + transitively re-closed sprinklings (both flat and dS bases)
        for base_fam in ("flat", "ds"):
            pert_samples = [
                mod.generate_perturbed_sprinkling_order(
                    n_pts,
                    3000 + i,
                    base_family=base_fam,
                    dim=4,
                    region="double_cone",
                    curvature=1.0 if base_fam == "ds" else 0.0,
                    matched=True,
                    target_f2=target_f2,
                    backend="python",
                )
                for i in range(16)
            ]
            pert_mean = sum(s.f2 for s in pert_samples) / len(pert_samples)
            self.assertLessEqual(
                abs(pert_mean - target_f2),
                mod.MAX_MATCHED_F2_TOL,
                f"Perturbed ({base_fam}) missed target_f2={target_f2}: got {pert_mean:.5f}",
            )

        # 4. Regular / lightly jittered lattices across d = 2..5
        for dim in mod.TRAIN_DIMS:
            lat_samples = [
                mod.generate_lattice_order(n_pts, dim, 4000 + 20 * dim + i, matched=True, target_f2=target_f2, backend="python")
                for i in range(4)
            ]
            lat_mean = sum(s.f2 for s in lat_samples) / len(lat_samples)
            self.assertLessEqual(
                abs(lat_mean - target_f2),
                mod.MAX_MATCHED_F2_TOL,
                f"Lattice d={dim} missed target_f2={target_f2}: got {lat_mean:.5f}",
            )

    def test_balanced_on_the_fly_stream_enforces_all_traps(self) -> None:
        """iter_balanced_training_batch yields stripped, shuffled, valid strict posets on the fly."""
        items = list(mod.iter_balanced_training_batch(64, 16, "train", 777, matched=True, backend="python"))
        self.assertEqual(len(items), 32)
        labels = [tgt["label"] for _, tgt in items]
        self.assertEqual(labels.count(1), 16)
        self.assertEqual(labels.count(0), 16)
        fams = [tgt["family"] for _, tgt in items]
        for inp, _ in items:
            self.assertIsInstance(inp, mod.ModelInputOrder)
            mod.assert_model_input_stripped(inp)
            mod.assert_valid_strict_poset(inp)
        mod.validate_no_order_leak([inp for inp, _ in items], families=fams)

    def test_extreme_low_and_high_target_f2_no_clamp_and_no_crash(self) -> None:
        """Cover extreme target_f2 = 0.005 (5D slab regime) and target_f2 = 0.85 (> layered max) without crash."""
        n_pts = 128
        for extreme_f2 in (0.005, 0.85):
            # All non-layered families must reach extreme_f2 cleanly and produce valid strict posets
            s_perc = mod.generate_transitive_percolation_order(
                n_pts, 6100, matched=True, target_f2=extreme_f2, backend="python"
            )
            s_lat = mod.generate_lattice_order(
                n_pts, 4, 6200, matched=True, target_f2=extreme_f2, backend="python"
            )
            s_pert = mod.generate_perturbed_sprinkling_order(
                n_pts,
                6300,
                base_family="flat",
                dim=4,
                region="double_cone",
                q_del=0.25,
                matched=True,
                target_f2=extreme_f2,
                backend="python",
            )
            for s in (s_perc, s_lat, s_pert):
                mod.assert_valid_strict_poset(s)
            self.assertLess(abs(s_lat.f2 - extreme_f2), 0.015)

        # Layered at target_f2 = 0.005 must work across all k in {2,3,4,5}
        for k in mod.LAYERED_K_VALUES:
            s_lay = mod.generate_layered_order(n_pts, k, 6400 + k, matched=True, target_f2=0.005, backend="python")
            mod.assert_valid_strict_poset(s_lay)
            self.assertLess(s_lay.f2, 0.02)

        # Streamer must handle 2D AdS ball (high f2 > 0.77125) and 5D slab (low f2 < 0.015) without crashing
        stream_items = list(mod.iter_balanced_training_batch(64, 24, "train", 202708, matched=True, backend="python"))
        self.assertEqual(len(stream_items), 48)
        # Verify lattice matched=True documents effective_jitter_clamped when jitter=0.0
        s_clamp = mod.generate_lattice_order(64, 4, 6500, jitter=0.0, matched=True, target_f2=0.10, backend="python")
        self.assertTrue(s_clamp.params["effective_jitter_clamped"])
        self.assertEqual(s_clamp.params["jitter"], mod.MIN_MATCHED_LATTICE_JITTER)

    def test_perturbed_calibration_cache_hits_and_q_del_variation(self) -> None:
        """Quantized target_f2_3dp hits lru_cache cleanly across nearby f2 values and varied q_del."""
        mod.calibrate_perturbed_params.cache_clear()
        mod.generate_perturbed_sprinkling_order(
            64, 7001, base_family="flat", dim=4, region="double_cone", q_del=0.10, matched=True, target_f2=0.1001, backend="python"
        )
        mod.generate_perturbed_sprinkling_order(
            64, 7002, base_family="flat", dim=4, region="double_cone", q_del=0.10, matched=True, target_f2=0.1004, backend="python"
        )
        info = mod.calibrate_perturbed_params.cache_info()
        self.assertGreaterEqual(info.hits, 1)
        for qd in mod.PERTURBED_Q_DEL_CHOICES:
            s = mod.generate_perturbed_sprinkling_order(
                64, 7010, base_family="flat", dim=4, region="double_cone", q_del=qd, matched=True, target_f2=0.10, backend="python"
            )
            mod.assert_valid_strict_poset(s)

        # Dense 2D dS regression case (target_f2 just slightly above f2_0 ~ 0.505 needs tiny qa ~ 1e-6)
        qd2, qa2 = mod.calibrate_perturbed_params(128, "ds", 2, "double_cone", 1.0, 0.525, default_q_del_2dp=0.10)
        self.assertGreaterEqual(qa2, 0.0)
        self.assertLessEqual(qd2, 1.0)

    def test_stratified_paired_batch_and_paired_trap1_guard(self) -> None:
        """generate_stratified_matched_batch passes strict paired per-family Trap-1 without loosening tolerances."""
        batch = mod.generate_stratified_matched_batch(
            128, 32, "test_strat", 202709, backend="python", verify_poset=True, enforce_trap1=True
        )
        rep = batch["trap1_report"]
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["paired_spacetime"])
        self.assertLessEqual(rep["abs_delta_f2"], mod.MAX_MATCHED_F2_TOL_SMALL_N)
        self.assertEqual(set(rep["per_fake_family"].keys()), set(mod.NON_SPACETIME_TRAIN_FAMILIES))
        for fam, stats in rep["per_fake_family"].items():
            self.assertLessEqual(stats["abs_delta_f2"], mod.MAX_MATCHED_F2_TOL_SMALL_N, fam)

        # Negative control: corrupt one family's pairing by swapping in unmatched high-f2 orders -> must fail closed!
        bad_pairs = list(batch["pairs"])
        for idx, (sp_s, fk_s) in enumerate(bad_pairs):
            if fk_s.family == "layered":
                bad_fk = mod.generate_layered_order(128, 3, 9900 + idx, edge_prob=0.5, matched=False, backend="python")
                bad_pairs[idx] = (sp_s, bad_fk)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_trap1_paired_families(bad_pairs)


class TestAntiTrapFailClosedGuards(unittest.TestCase):
    """Explicit positive & negative controls backing guard_mutation.py ORDER-1 mutants."""

    def test_trap5_strict_poset_positive_control(self) -> None:
        s = mod.generate_spacetime_order("flat", 32, 4, "double_cone", 17, backend="python")
        adj = mod.to_adj_matrix(s, backend="python")
        res = mod.assert_valid_strict_poset(adj)
        self.assertTrue(res["valid"])
        self.assertEqual(res["n_elements"], 32)

    def test_trap5_strict_poset_rejects_broken_orders(self) -> None:
        # 1. Reflexive diagonal
        refl = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_strict_poset(refl)

        # 2. Antisymmetry violation (2-cycle)
        sym = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_strict_poset(sym)

        # 3. Transitivity violation: 0 -> 1, 1 -> 2, missing 0 -> 2
        nontrans = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_strict_poset(nontrans)

        # 4. Non-binary entry
        nonbin = [[0, 2, 0], [0, 0, 0], [0, 0, 0]]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_strict_poset(nonbin)

    def test_trap2_shuffle_and_no_leak_positive_control(self) -> None:
        shuffled_inputs = []
        for i in range(8):
            s = mod.generate_spacetime_order("flat", 48, 4, "double_cone", 900 + i, backend="python")
            inp = mod.to_model_input(s, random.Random(1900 + i))
            # Isomorphism invariants preserved under permutation
            inv_orig = mod.compute_order_invariants(s)
            inv_shuf = mod.compute_order_invariants(inp)
            self.assertEqual(inv_orig["c2_pairs"], inv_shuf["c2_pairs"])
            self.assertEqual(inv_orig["c3_chains"], inv_shuf["c3_chains"])
            self.assertEqual(sorted(inv_orig["out_degrees"]), sorted(inv_shuf["out_degrees"]))
            mod.assert_model_input_stripped(inp)
            shuffled_inputs.append(inp)

        rep = mod.validate_no_order_leak(shuffled_inputs)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["n_orders"], 8)

    def test_trap2_unshuffled_and_metadata_leak_rejected(self) -> None:
        # 1. Unshuffled (time-sorted) spacetime orders must be rejected by validate_no_order_leak
        unshuffled = [
            mod.to_adj_matrix(
                mod.generate_spacetime_order("flat", 64, 4, "double_cone", 950 + i, backend="python"),
                backend="python",
            )
            for i in range(4)
        ]
        with self.assertRaises(mod.OrderValidationError):
            mod.validate_no_order_leak(unshuffled)

        # 2. Missing rng to to_model_input must fail closed
        s = mod.generate_spacetime_order("flat", 24, 4, "double_cone", 999, backend="python")
        with self.assertRaises(mod.OrderValidationError):
            mod.to_model_input(s, rng=None)

        # 3. Leaked coordinates / labels in a model input dict must be rejected
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_model_input_stripped({"adj": [[0]], "coords": [(0.0, 0.0)]})
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_model_input_stripped({"adj": [[0]], "curvature": 1.0})

    def test_trap2_folded_symmetric_and_per_family_leak_rejected(self) -> None:
        """Folded/symmetric index leaks with linear Pearson r ~ 0 must still be caught fail-closed."""
        n = 64
        folded_adjs = []
        for i in range(4):
            s = mod.generate_spacetime_order("flat", n, 4, "double_cone", 960 + i, backend="python")
            # Folded V-shape: even time indices on left ascending, odd on right descending -> linear r ~ 0!
            perm_fold = [(old_i // 2) if (old_i % 2 == 0) else (n - 1 - (old_i // 2)) for old_i in range(n)]
            folded_adjs.append(mod.bitsets_to_adj_list(mod._permute_bitsets(s.future_masks, perm_fold), n))
        diag = mod.validate_no_order_leak(folded_adjs, fail_closed=False)
        self.assertLess(abs(diag["mean_r_rank"]), 0.12)
        self.assertFalse(diag["passed"])
        self.assertTrue(diag["folded_or_gap_leak"])
        with self.assertRaises(mod.OrderValidationError):
            mod.validate_no_order_leak(folded_adjs, fail_closed=True)

        # Per-family check: one family sorted forward, another reversed (canceling pooled signed mean)
        fwd = [mod.to_adj_matrix(mod.generate_spacetime_order("flat", n, 4, "double_cone", 970 + i, backend="python")) for i in range(3)]
        rev_perm = list(range(n - 1, -1, -1))
        rev = [
            mod.bitsets_to_adj_list(
                mod._permute_bitsets(mod.generate_layered_order(n, 3, 980 + i, matched=True, target_f2=0.10).future_masks, rev_perm),
                n,
            )
            for i in range(3)
        ]
        with self.assertRaises(mod.OrderValidationError):
            mod.validate_no_order_leak(fwd + rev, families=["flat"] * 3 + ["layered"] * 3, fail_closed=True)

    def test_trap1_matched_comparison_positive_control(self) -> None:
        n_pts = 128
        sp = [mod.generate_spacetime_order("flat", n_pts, 4, "double_cone", 5100 + i, backend="python") for i in range(6)]
        mean_sp = sum(s.f2 for s in sp) / len(sp)
        fk = [
            mod.generate_layered_order(n_pts, 3, 5200 + i, matched=True, target_f2=mean_sp, backend="python")
            for i in range(6)
        ]
        rep = mod.assert_trap1_matched_comparison(sp, fk)
        self.assertTrue(rep["passed"])
        self.assertLessEqual(rep["abs_delta_f2"], mod.MAX_MATCHED_F2_TOL)

    def test_trap1_unmatched_size_or_f2_rejected(self) -> None:
        sp = [mod.generate_spacetime_order("flat", 64, 4, "double_cone", 5300 + i, backend="python") for i in range(4)]
        # 1. Size mismatch rejected
        fk_wrong_n = [mod.generate_layered_order(48, 3, 5400 + i, matched=True, target_f2=0.10, backend="python") for i in range(4)]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_trap1_matched_comparison(sp, fk_wrong_n)

        # 2. Pair-fraction mismatch rejected (f2 ~ 0.50 vs ~ 0.10), both pooled-only and with per-family enabled
        fk_wrong_f2 = [mod.generate_layered_order(64, 3, 5500 + i, edge_prob=0.5, matched=False, backend="python") for i in range(4)]
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_trap1_matched_comparison(sp, fk_wrong_f2)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_trap1_matched_comparison(sp, fk_wrong_f2, check_per_family=False)

        # 3. Impossible Turan target for k=2 layered poset (f2 > 0.50) rejected fail-closed
        with self.assertRaises(mod.OrderValidationError):
            mod.generate_layered_order(64, 2, 5600, matched=True, target_f2=0.65, backend="python")

    def test_trap1_per_family_and_nonlinear_f2_spread_leak_rejected(self) -> None:
        """Opposing fake families averaging to spacetime f2 must fail per-family Trap 1 and nonlinear AUC audit."""
        n_pts = 128
        sp = [mod.generate_spacetime_order("flat", n_pts, 4, "double_cone", 5700 + i, backend="python") for i in range(10)]
        mean_sp = sum(s.f2 for s in sp) / len(sp)
        # Two opposing fake families whose pooled mean equals mean_sp (~0.10) while each family is off by ~0.05
        fk_lo = [mod.generate_layered_order(n_pts, 3, 5800 + i, matched=True, target_f2=max(0.02, mean_sp - 0.05), backend="python") for i in range(5)]
        fk_hi = [mod.generate_lattice_order(n_pts, 4, 5900 + i, matched=True, target_f2=mean_sp + 0.05, backend="python") for i in range(5)]
        # Pooled mean is close to mean_sp, yet per-family check MUST fail closed!
        self.assertLessEqual(abs(mean_sp - sum(f.f2 for f in fk_lo + fk_hi) / 10.0), 0.012)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_trap1_matched_comparison(sp, fk_lo + fk_hi)

        # Nonlinear f2-only distribution separability catches identical-mean spread/bimodality leak
        rng = random.Random(2027)
        narrow_sp = [0.10 + rng.gauss(0.0, 0.004) for _ in range(100)]
        bimodal_fk = [(0.05 if i % 2 == 0 else 0.15) + rng.gauss(0.0, 0.004) for i in range(100)]
        sep = mod.audit_f2_distribution_separability(narrow_sp, bimodal_fk)
        self.assertLess(abs(sep["linear_auc"] - 0.50), 0.08)
        self.assertGreater(sep["stump_cv_auc"], 0.90)
        self.assertGreater(sep["hist_cv_auc"], 0.90)
        with self.assertRaises(mod.OrderValidationError):
            mod.audit_f2_distribution_separability(narrow_sp, bimodal_fk, max_nonlinear_auc=0.60)

    def test_trap3_family_labels_positive_control(self) -> None:
        self.assertTrue(mod.assert_valid_family_label("flat", 1)["valid"])
        self.assertTrue(mod.assert_valid_family_label("ds", 1)["valid"])
        self.assertTrue(mod.assert_valid_family_label("ads", 1)["valid"])
        self.assertTrue(mod.assert_valid_family_label("layered", 0)["valid"])
        self.assertTrue(mod.assert_valid_family_label("transitive_percolation", 0)["valid"])
        self.assertTrue(mod.assert_valid_family_label("perturbed_sprinkling", 0)["valid"])
        self.assertTrue(mod.assert_valid_family_label("lattice", 0)["valid"])

    def test_trap3_smooth_density_flat_fake_rejected(self) -> None:
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("layered", 0, smooth_density_only=True)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("flat", 0, smooth_density_only=True)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("uneven_flat", 0)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("smooth_density_flat", 0)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("conformal_minkowski", 0)
        with self.assertRaises(mod.OrderValidationError):
            mod.assert_valid_family_label("flat", 0)

    def test_trap1_paired_f2_bounds_positive_control(self) -> None:
        """Valid f2 values inside [0.002, 0.95] and clean in-range paired batches pass without rejection."""
        self.assertTrue(mod._paired_f2_within_bounds(mod.PAIRED_F2_MIN))
        self.assertTrue(mod._paired_f2_within_bounds(0.15))
        self.assertTrue(mod._paired_f2_within_bounds(mod.PAIRED_F2_MAX))
        batch = mod.generate_stratified_matched_batch(
            64, 8, "pos_ctrl", 100, matched=True, backend="python", verify_poset=True, enforce_trap1=False
        )
        self.assertEqual(batch["f2_rejection_stats"]["n_rejected_total"], 0)
        for sp_s in batch["spacetime_samples"]:
            self.assertGreaterEqual(sp_s.f2, mod.PAIRED_F2_MIN)
            self.assertLessEqual(sp_s.f2, mod.PAIRED_F2_MAX)

    def test_trap1_paired_f2_floor_drop_resample_no_leak(self) -> None:
        """N=256 paired batch (incl. 5D dS slabs) drops/resamples f2 < 0.002 with zero clamping leak and fails closed if impossible."""
        self.assertFalse(mod._paired_f2_within_bounds(0.0))
        self.assertFalse(mod._paired_f2_within_bounds(0.00199))
        self.assertFalse(mod._paired_f2_within_bounds(0.95001))

        # Fast N=256 batch covering all (dim, region) strata including 5D dS slabs
        try:
            import numpy as _np  # noqa: F401

            be = "numpy"
        except Exception:
            be = "python"
        batch = mod.generate_stratified_matched_batch(
            256, 128, "verify_f2_floor", 202701, matched=True, backend=be, verify_poset=True, enforce_trap1=True
        )
        rej = batch["f2_rejection_stats"]
        self.assertGreater(rej["n_rejected_below_min"], 0)
        self.assertGreater(rej["rejection_rate"], 0.0)
        self.assertEqual(rej["n_spacetime_draws"], 128 + rej["n_rejected_total"])
        for sp_s, fk_s in batch["pairs"]:
            self.assertGreaterEqual(sp_s.f2, mod.PAIRED_F2_MIN)
            self.assertLessEqual(sp_s.f2, mod.PAIRED_F2_MAX)
            self.assertAlmostEqual(fk_s.params["target_f2"], sp_s.f2, places=12)
        mean_abs_diff = sum(abs(sp.f2 - fk.f2) for sp, fk in batch["pairs"]) / float(len(batch["pairs"]))
        max_abs_diff = max(abs(sp.f2 - fk.f2) for sp, fk in batch["pairs"])
        self.assertLess(mean_abs_diff, 0.015)
        self.assertLess(max_abs_diff, 0.08)
        self.assertTrue(batch["trap1_report"]["passed"])

        # Fail-closed check: impossible [f2_min, f2_max] window MUST raise RuntimeError
        with self.assertRaises(RuntimeError):
            list(
                mod._iter_stratified_pairs(
                    32,
                    2,
                    "impossible_f2",
                    999,
                    matched=True,
                    backend="python",
                    verify_poset=False,
                    f2_min=0.98,
                    f2_max=0.99,
                    max_f2_retries=2,
                )
            )


class TestKnownBayesOptimalSyntheticTasks(unittest.TestCase):
    def test_bayes_2layer_density_exact_matches_mc(self) -> None:
        n_pts = 32
        p0 = 0.40
        p1 = 0.45
        exact = mod.bayes_2layer_density_exact_metrics(n_pts, p0, p1)
        self.assertGreater(exact["exact_bayes_accuracy"], 0.70)
        self.assertLess(exact["exact_bayes_accuracy"], 0.99)

        correct = 0
        total = 200
        for idx in range(total):
            y = idx % 2
            inp, _ = mod.generate_bayes_2layer_density_sample(
                n_pts, y, 7000 + idx, p0=p0, p1=p1, shuffle_rng=random.Random(8000 + idx), backend="python"
            )
            pred, _ = mod.bayes_2layer_density_predict(inp, p0, p1)
            if pred == y:
                correct += 1
        emp = correct / float(total)
        se = math.sqrt(exact["exact_bayes_accuracy"] * (1.0 - exact["exact_bayes_accuracy"]) / total)
        self.assertLess(abs(emp - exact["exact_bayes_accuracy"]), 4.0 * se)

    def test_bayes_2layer_hetero_matched_f2_and_permutation_invariant_llr(self) -> None:
        n_pts = 64
        p_bar = 0.40
        delta = mod.default_bayes_hetero_delta(n_pts, p_bar=p_bar, snr_scale=16.0)
        est = mod.estimate_bayes_2layer_hetero_optimal_acc(n_pts, p_bar=p_bar, delta=delta, n_mc=600, seed=12345)
        self.assertGreater(est["bayes_accuracy_est"], 0.78)
        self.assertLess(est["bayes_accuracy_est"], 0.92)

        # Verify exact LLR is 100% invariant under vertex permutation and f2 is matched across classes
        f2_by_cls = {0: [], 1: []}
        correct = 0
        for idx in range(60):
            y = idx % 2
            sample, info = mod.generate_bayes_2layer_hetero_sample(n_pts, y, 9000 + idx, p_bar=p_bar, delta=delta, backend="python")
            self.assertIsInstance(info["task_label"], int)
            self.assertEqual(info["task_label"], y)
            f2_by_cls[y].append(sample.f2)
            pred_raw, llr_raw = mod.bayes_2layer_hetero_llr(sample, p_bar, delta)
            shuf = mod.to_model_input(sample, random.Random(9500 + idx))
            pred_shuf, llr_shuf = mod.bayes_2layer_hetero_llr(shuf, p_bar, delta)
            self.assertEqual(pred_raw, pred_shuf)
            self.assertAlmostEqual(llr_raw, llr_shuf, places=12)
            if pred_shuf == y:
                correct += 1

        mean0 = sum(f2_by_cls[0]) / len(f2_by_cls[0])
        mean1 = sum(f2_by_cls[1]) / len(f2_by_cls[1])
        self.assertLess(abs(mean0 - mean1), 0.015)
        self.assertGreater(correct / 60.0, 0.70)


class TestDualBackendParity(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in pure-stdlib test environment")
    def test_python_vs_numpy_exact_coordinate_and_operator_parity(self) -> None:
        """Exact bit-for-bit equality between pure-Python and NumPy on fixed coordinates, Hasse, closure, and stats."""
        for dim in mod.TRAIN_DIMS:
            coords = mod.sample_flat_coords(64, dim, "double_cone", 4200 + dim, backend="python")
            py_masks, _ = mod.coords_to_causal_adj(coords, backend="python")
            _, np_adj = mod.coords_to_causal_adj(coords, backend="numpy")
            py_adj = mod.bitsets_to_adj_list(py_masks, 64)
            self.assertEqual(py_adj, np_adj.tolist())

            # Hasse links exact parity
            py_links = mod.hasse_links(py_adj)
            np_links = mod.hasse_links(np_adj)
            self.assertEqual(py_links, np_links.tolist())

            # Transitive closure exact parity on random DAG
            rng = random.Random(4300 + dim)
            raw_mat = [[1 if (j > i and rng.random() < 0.06) else 0 for j in range(48)] for i in range(48)]
            _, raw_masks = mod.adj_to_bitsets(raw_mat)
            tc_py = mod.bitsets_to_adj_list(mod.transitive_closure_dag_bitsets(raw_masks), 48)
            tc_np = mod.transitive_closure_dag_numpy(_np.asarray(raw_mat, dtype=_np.uint8))
            self.assertEqual(tc_py, tc_np.tolist())

            # Exact invariant parity
            inv_py = mod.compute_order_invariants(py_adj)
            inv_np = mod.compute_order_invariants(np_adj)
            self.assertEqual(inv_py["c2_pairs"], inv_np["c2_pairs"])
            self.assertEqual(inv_py["c3_chains"], inv_np["c3_chains"])
            self.assertEqual(inv_py["topo_depth"], inv_np["topo_depth"])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in pure-stdlib test environment")
    def test_python_vs_numpy_statistical_f2_f3_agreement(self) -> None:
        """Statistical agreement on f2 and f3 between pure-Python and NumPy generators."""
        n_pts = 96
        for fam, kwargs in (
            ("flat", {"dim": 4, "region": "double_cone"}),
            ("ds", {"dim": 4, "region": "double_cone", "curvature": 1.0}),
            ("ads", {"dim": 4, "region": "double_cone", "curvature": 1.0}),
            ("layered", {"k_layers": 3, "matched": True, "target_f2": 0.10}),
            ("transitive_percolation", {"matched": True, "target_f2": 0.10}),
            ("lattice", {"dim": 4, "matched": True, "target_f2": 0.10}),
        ):
            py_f2, py_f3, np_f2, np_f3 = [], [], [], []
            for i in range(10):
                sp = mod.generate_training_world(fam, n_pts, 6100 + i, backend="python", **kwargs)
                sn = mod.generate_training_world(fam, n_pts, 6200 + i, backend="numpy", **kwargs)
                py_f2.append(sp.f2)
                py_f3.append(sp.f3)
                np_f2.append(sn.f2)
                np_f3.append(sn.f3)
            self.assertLess(abs(sum(py_f2) / 10.0 - sum(np_f2) / 10.0), 0.025, fam)
            self.assertLess(abs(sum(py_f3) / 10.0 - sum(np_f3) / 10.0), 0.015, fam)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in pure-stdlib test environment")
    def test_python_vs_torch_exact_parity_and_large_n_smoke(self) -> None:
        """Exact parity between pure-Python and PyTorch (CUDA/CPU), plus N=1024/2048 smoke test."""
        coords = mod.sample_desitter_coords(64, 4, "double_cone", 1.0, 8100, backend="python")
        py_masks, _ = mod.coords_to_causal_adj(coords, backend="python")
        _, th_adj = mod.coords_to_causal_adj(coords, backend="torch")
        self.assertEqual(mod.bitsets_to_adj_list(py_masks, 64), th_adj.cpu().tolist())

        # Hasse and transitive closure exact parity on Torch
        self.assertEqual(mod.hasse_links(mod.bitsets_to_adj_list(py_masks, 64)), mod.hasse_links(th_adj).cpu().tolist())
        rng = random.Random(8200)
        raw_mat = [[1 if (j > i and rng.random() < 0.06) else 0 for j in range(48)] for i in range(48)]
        _, raw_masks = mod.adj_to_bitsets(raw_mat)
        tc_py = mod.bitsets_to_adj_list(mod.transitive_closure_dag_bitsets(raw_masks), 48)
        tc_th = mod.transitive_closure_dag_torch(_torch.tensor(raw_mat, dtype=_torch.uint8, device=th_adj.device))
        self.assertEqual(tc_py, tc_th.cpu().tolist())

        # Full-scale N=1024 and N=2048 on-the-fly generation + shuffle + Trap 5 + Trap 2 check
        for n_big in (1024, 2048):
            s_ds = mod.generate_spacetime_order("ds", n_big, 4, "double_cone", 8300 + n_big, curvature=1.0, backend="torch")
            s_ads = mod.generate_spacetime_order("ads", n_big, 4, "double_cone", 8400 + n_big, curvature=1.0, backend="torch")
            s_lay = mod.generate_layered_order(n_big, 3, 8500 + n_big, matched=True, target_f2=0.10, backend="torch")
            s_lat = mod.generate_lattice_order(n_big, 4, 8600 + n_big, matched=True, target_f2=0.10, backend="torch")
            for s in (s_ds, s_ads, s_lay, s_lat):
                inp = mod.to_model_input(s, random.Random(8700 + n_big), verify_poset=True)
                mod.assert_model_input_stripped(inp)
                mod.validate_no_order_leak([inp])
            self.assertLess(abs(s_lay.f2 - 0.10), mod.MAX_MATCHED_F2_TOL)
            self.assertLess(abs(s_lat.f2 - 0.10), mod.MAX_MATCHED_F2_TOL)


if __name__ == "__main__":
    unittest.main()
