"""The scripts that the Combo A sweep sends to its machines publish only what they computed."""
from __future__ import annotations

import ast
import json
import math
import unittest

from campaigns import overnight_combo_a_sweep as sweep
from campaigns.c4_jax_cosmology import DESI_DR2_G6_CANONICAL_BAO

U1 = ast.parse(sweep.build_u1_c2c4_worker_script(sku_name="H100", cu_hr=14.5))
U2 = ast.parse(sweep.build_u2_c3a_worker_script(sku_name="T4", cu_hr=1.96))


def _run(nodes: list[ast.stmt], names: dict) -> dict:
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<worker>", "exec"), names)
    return names


def _function(tree: ast.Module, name: str, **names):
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    return _run([node], names)[name]


def _assigned(tree: ast.Module, name: str) -> ast.expr:
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name]
    return node.value


class TestComboAWorker(unittest.TestCase):
    def test_desi_numbers_are_those_of_the_table(self) -> None:
        table = DESI_DR2_G6_CANONICAL_BAO
        self.assertEqual(ast.literal_eval(_assigned(U1, "DESI_RHO")), [row["r_mh"] for row in table[1::2]])
        for name, key in (("DESI_MEAN", "value"), ("DESI_SIG", "sigma")):
            self.assertEqual(ast.literal_eval(_assigned(U1, name).args[0]), [row[key] for row in table])

    def test_trace_rises_to_its_peak(self) -> None:
        peak_weights = _function(U1, "peak_weights", math=math)
        self.assertEqual(peak_weights([-3.0, -1.0, 0.0, -2.0]), [0.04979, 0.36788, 1.0, 0.13534])

    def test_run_that_was_cut_off_is_not_complete(self) -> None:
        for tree in (U1, U2):
            final_status = _function(tree, "final_status")
            self.assertEqual(final_status((57, 57), (500000, 500000)), "COMPLETED")
            self.assertEqual(final_status((8, 57), (500000, 500000)), "PARTIAL")

    def _limit(self, cls_of_g) -> dict:
        """Run the loop over the couplings for one mass with a given CL_s curve."""
        (loop,) = [n for n in ast.walk(U2) if isinstance(n, ast.For) and ast.unparse(n.target) == "(i, m0)" and "cls_curve" in ast.unparse(n)]
        start = [i for i, n in enumerate(loop.body) if ast.unparse(n).startswith("g_excl =")][0]
        coupling_loop = loop.body[start + 2]
        self.assertIsInstance(coupling_loop, ast.For)
        # Keep only the two decisions that follow the value of CL_s.
        coupling_loop = ast.For(
            target=coupling_loop.target, iter=coupling_loop.iter, orelse=[],
            body=[ast.parse("cls_val = cls_of_g(g)").body[0], *coupling_loop.body[-2:]],
        )
        nodes = [*loop.body[start:start + 2], ast.fix_missing_locations(coupling_loop), loop.body[-1]]
        names = {"cls_of_g": cls_of_g, "g_grid": [0.04, 0.2, 0.5, 0.8], "m0": 300.0, "n_w": 1, "b_w": 1.0, "cls_curve": []}
        return _run(nodes, names)["cls_curve"][0]

    def test_no_exclusion_is_not_a_limit(self) -> None:
        self.assertIsNone(self._limit(lambda g: 1.0)["g_excl_95"])
        self.assertEqual(self._limit(lambda g: 0.01 if g >= 0.8 else 1.0)["g_excl_95"], 0.8)
        self.assertEqual(self._limit(lambda g: 0.01 if g >= 0.2 else 1.0)["g_excl_95"], 0.2)

    def _catalog(self, **changes) -> list[dict]:
        """Run the catalogue query on one event, with the first list only."""
        event = {
            "commonName": "GW1", "mass_1_source": 30.0, "mass_2_source": 25.0, "network_matched_filter_snr": 20.0,
            "redshift": 0.1, "chi_eff": 0.1, "mass_1_source_upper": 3.0, "mass_2_source_upper": 2.0, "chi_eff_upper": 0.1,
        }
        event.update(changes)
        (loop,) = [n for n in ast.walk(U1) if isinstance(n, ast.For) and ast.unparse(n.target) == "cat_url"]
        loop = ast.For(target=loop.target, iter=ast.parse("['x']").body[0].value, body=loop.body, orelse=[])
        names = {"http_json": lambda *a, **k: json.loads(json.dumps({"events": {"GW1": event}})), "gw_catalog_events": [], "n_incomplete": 0}
        return _run([ast.fix_missing_locations(loop)], names)["gw_catalog_events"]

    def test_catalog_values_are_not_made_up(self) -> None:
        self.assertEqual(self._catalog(chi_eff=0.0)[0]["chi_eff"], 0.0)
        for missing in ("chi_eff", "chi_eff_upper", "mass_1_source_upper", "mass_2_source_upper"):
            with self.subTest(missing=missing):
                self.assertEqual(self._catalog(**{missing: None}), [])

    def test_weights_use_the_published_detection_probability(self) -> None:
        """The weights had their own fixed formula, whatever table had been loaded."""
        (draws,) = [n for n in ast.walk(U1) if isinstance(n, ast.FunctionDef) and n.name == "fp64_kerr_draws"]
        self.assertIn("w = 1.0 / pdet(mtot, z_draw)", ast.unparse(draws))
        self.assertIn("float(pdet(", ast.unparse(_assigned(U1, "p_det_med")))

    def test_detection_probability_reads_the_table(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        bins = {"jnp": np, "m_bins": np.array([15.0, 30.0, 50.0]), "z_bins": np.array([0.0, 0.15, 0.3])}
        formula = _function(U1, "pdet", p_det_grid=None, **bins)
        table = _function(U1, "pdet", p_det_grid=np.array([[0.1, 0.2], [np.nan, 0.4]]), **bins)
        np.testing.assert_allclose(table(np.array([20.0, 40.0]), np.array([0.2, 0.2])), [0.2, 0.4])
        self.assertEqual(float(table(40.0, 0.1)), float(formula(40.0, 0.1)))

    def _valid_sweep_lanes(self) -> tuple[dict, dict, dict]:
        base_c2 = {"status": "COMPLETED", "events_done": 50, "events_total": 50, "events": [], "t0_sweeps": []}
        base_c3a = {
            "status": "COMPLETED",
            "files_done": 57,
            "files_total": 57,
            "cls_grid": {"kind": "observed", "expected_kind": "expected_asimov_b_only", "cls_95_g_curve": []},
        }
        base_c4 = {
            "status": "COMPLETED",
            "models": [{"id": "lcdm", "rhat": 1.0012, "ess": 2400}],
            "negative_controls": {
                "desi_dr2_z233_transpose_rejected": True,
                "dm_zp_scan_symmetric_both_models_shifted": True,
            },
        }
        return base_c2, base_c3a, base_c4

    def test_lab_sweep_snapshot_accepts_honest_lanes(self) -> None:
        base_c2, base_c3a, base_c4 = self._valid_sweep_lanes()
        snap = sweep.validate_and_assemble_lab_sweep_snapshot(
            run_id="remeasure-test", c2=base_c2, c3a={**base_c3a, "p_global_gv": 1.0, "lee_curve": [{"u": 9.0}]}, c4=base_c4, pools={}
        )
        self.assertEqual(snap["c3a"], base_c3a)  # the look-elsewhere estimate stays out
        self.assertEqual(snap["schema"], "ppl-lab-sweep-v1")
        self.assertEqual(snap["canaries"], [])

    def test_lab_sweep_snapshot_rejects_c3a_incomplete_files(self) -> None:
        base_c2, base_c3a, base_c4 = self._valid_sweep_lanes()
        with self.assertRaisesRegex(ValueError, "c3a_incomplete_files"):
            sweep.validate_and_assemble_lab_sweep_snapshot(
                run_id="bad", c2=base_c2, c3a={**base_c3a, "files_done": 8}, c4=base_c4, pools={}
            )

    def test_lab_sweep_snapshot_rejects_circular_c2_savi(self) -> None:
        base_c2, base_c3a, base_c4 = self._valid_sweep_lanes()
        with self.assertRaisesRegex(ValueError, "c2_circular_gr_savi_forbidden"):
            sweep.validate_and_assemble_lab_sweep_snapshot(
                run_id="bad", c2={**base_c2, "savi_log10_wealth": 6.21}, c3a=base_c3a, c4=base_c4, pools={}
            )

    def test_lab_sweep_snapshot_rejects_invalid_c4_rhat(self) -> None:
        base_c2, base_c3a, base_c4 = self._valid_sweep_lanes()
        for bad_rhat in (None, True, float("nan"), 1.15):
            with self.subTest(bad_rhat=bad_rhat), self.assertRaisesRegex(ValueError, "c4_invalid_rhat"):
                sweep.validate_and_assemble_lab_sweep_snapshot(
                    run_id="bad", c2=base_c2, c3a=base_c3a, c4={**base_c4, "models": [{"id": "lcdm", "rhat": bad_rhat, "ess": 1000}]}, pools={}
                )
        with self.assertRaisesRegex(ValueError, "c4_invalid_ess"):
            sweep.validate_and_assemble_lab_sweep_snapshot(
                run_id="bad", c2=base_c2, c3a=base_c3a, c4={**base_c4, "models": [{"id": "lcdm", "rhat": 1.001, "ess": True}]}, pools={}
            )

    def test_lab_sweep_snapshot_rejects_missing_desi_transpose_control(self) -> None:
        base_c2, base_c3a, base_c4 = self._valid_sweep_lanes()
        with self.assertRaisesRegex(ValueError, "c4_desi_transpose_control_missing"):
            sweep.validate_and_assemble_lab_sweep_snapshot(
                run_id="bad",
                c2=base_c2,
                c3a=base_c3a,
                c4={**base_c4, "negative_controls": {"desi_dr2_z233_transpose_rejected": False, "dm_zp_scan_symmetric_both_models_shifted": True}},
                pools={},
            )

    def test_u1_worker_computes_live_rhat_and_desi_transpose_control(self) -> None:
        src = sweep.build_u1_c2c4_worker_script(sku_name="A100", cu_hr=11.77)
        self.assertIn("def run_live_nuts_rhat_ess(", src)
        self.assertIn("def _check_desi_z233_transpose_guard(", src)
        self.assertIn('"rhat": rhat_live', src)


if __name__ == "__main__":
    unittest.main()
