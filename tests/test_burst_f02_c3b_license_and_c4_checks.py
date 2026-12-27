"""C3b reads the license from ATTRIBUTION.json; C4 checks packages, datasets and reference values before it trusts a run."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from campaigns import c4_jax_cosmology as c4
from campaigns.c3b_hepdata_pyhf import C3B_HEPDATA_RECORD_ID, verify_g1_human_staged_workspace


class TestC3bLicense(unittest.TestCase):
    def _gate(self, **attribution: object) -> dict:
        with tempfile.TemporaryDirectory() as td:
            ws, attr = Path(td) / "ws.json", Path(td) / "ATTRIBUTION.json"
            ws.write_text("{}", encoding="utf-8")
            attr.write_text(json.dumps({"record_id": C3B_HEPDATA_RECORD_ID, **attribution}), encoding="utf-8")
            return verify_g1_human_staged_workspace(
                ws, expected_sha256=hashlib.sha256(b"{}").hexdigest(), attribution_path=attr
            )

    def test_license_comes_from_the_attribution_file(self) -> None:
        self.assertEqual(self._gate(license_spdx="CC-BY-4.0")["license_spdx"], "CC-BY-4.0")
        self.assertEqual(self._gate(license_spdx="CC0-1.0")["spdx_tier"], "CC0_PUBLIC_DOMAIN")
        for bad in ({"license_spdx": "proprietary"}, {"license_spdx": "CC-BY-NC-4.0"}, {"license_spdx": None}, {}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "G0-SPDX rejected"):
                self._gate(**bad)


class TestC4RemoteScriptFirewall(unittest.TestCase):
    STAGE1 = {"reference_tools": c4.C4_STAGE1_REFERENCE_TOOLS}

    def test_shipped_scripts_pass(self) -> None:
        urls = (("sn_a_data", "https://example.org/sn_a.dat"),)
        stage1 = c4.build_c4_cpu_staging_script(ephemeral_sn_urls=urls)
        c4.validate_c4_remote_script(stage1, ephemeral_urls=urls, **self.STAGE1)
        c4.validate_c4_remote_script(c4.build_c4_gpu_fp64_script())

    def test_changed_scripts_are_refused(self) -> None:
        script = c4.build_c4_cpu_staging_script()
        for old, new, error in (
            ("install classy", "install classy cobaya", "c4_banned_package"),
            ("install classy", "install classy requests", "c4_unapproved_package"),
            ("optax chex", "optax classy chex", "c4_unapproved_package"),
            ("records/15825522", "records/11399276", "c4_undeclared_dataset"),
        ):
            with self.subTest(new=new):
                self.assertIn(old, script)
                with self.assertRaisesRegex(ValueError, error):
                    c4.validate_c4_remote_script(script.replace(old, new), **self.STAGE1)
        urls = (("x", "https://zenodo.org/records/11399276"),)
        with self.assertRaisesRegex(ValueError, "c4_spdx_hard_blocked"):
            c4.validate_c4_remote_script(
                c4.build_c4_cpu_staging_script(ephemeral_sn_urls=urls), ephemeral_urls=urls, **self.STAGE1
            )
        with self.assertRaisesRegex(ValueError, "c4_unapproved_package"):
            c4.validate_c4_remote_script("pip install classy\n")

    def test_run_is_refused_before_anything_starts(self) -> None:
        with (
            mock.patch.object(c4, "build_c4_cpu_staging_script", return_value="pip install cobaya\n"),
            mock.patch.object(c4, "CliColabBackend") as backend,
            self.assertRaisesRegex(ValueError, "c4_banned_package"),
        ):
            c4.run_c4_colab()
        backend.assert_not_called()


class TestC4CriticalShift(unittest.TestCase):
    BASE = {"sigma_w0": 0.057, "sigma_wa": 0.215, "rho_w0_wa": -0.82}

    def test_no_critical_shift_when_the_line_misses_the_ellipse(self) -> None:
        res = c4.compute_delta_mzp_conditioned_ellipsoid(
            w0_mean=-0.752, wa_mean=-0.86, dw0_per_mag=0.0, dwa_per_mag=-16.0, **self.BASE
        )
        self.assertIsNone(res["critical_delta_mzp_star_mag"])
        self.assertFalse(res["within_efstathiou_systematic_band"])

    def test_a_shift_of_the_wrong_sign_is_outside_the_band(self) -> None:
        kw = {"w0_mean": -0.752, "wa_mean": -0.86, **self.BASE}
        right = c4.compute_delta_mzp_conditioned_ellipsoid(dw0_per_mag=5.2, dwa_per_mag=-16.0, **kw)
        wrong = c4.compute_delta_mzp_conditioned_ellipsoid(dw0_per_mag=-5.2, dwa_per_mag=16.0, **kw)
        self.assertLess(right["critical_delta_mzp_star_mag"], 0.0)
        self.assertEqual(wrong["critical_delta_mzp_star_mag"], -right["critical_delta_mzp_star_mag"])
        self.assertTrue(right["within_efstathiou_systematic_band"])
        self.assertFalse(wrong["within_efstathiou_systematic_band"])

    def test_model_and_direct_distance_use_the_same_rounding(self) -> None:
        res = c4.compute_delta_mzp_conditioned_ellipsoid(
            w0_mean=-0.752, wa_mean=-0.86, dw0_per_mag=5.2, dwa_per_mag=-16.0, delta_mzp_grid_mag=(0.0,), **self.BASE
        )
        s0, sa, rho = self.BASE["sigma_w0"], self.BASE["sigma_wa"], self.BASE["rho_w0_wa"]
        direct = c4.exact_rational_mahalanobis_sq(
            [Fraction(248, 1000), Fraction(-86, 100)],
            c4.rational_w0wa_covariance(s0 * s0, rho * s0 * sa, sa * sa),
        )
        self.assertEqual(res["ablation_grid"][0]["mahalanobis_sq_rat"], direct["mahalanobis_sq_rat"])
        exact = (0.248**2 / s0**2 - 2 * rho * 0.248 * -0.86 / (s0 * sa) + 0.86**2 / sa**2) / (1 - rho**2)
        self.assertAlmostEqual(direct["mahalanobis_sq_float"], exact, places=1)

    def test_small_errors_are_not_rounded_to_zero(self) -> None:
        for sigma in (0.005, 1e-4):
            with self.subTest(sigma=sigma):
                c4.compute_delta_mzp_conditioned_ellipsoid(
                    w0_mean=-0.99, wa_mean=-0.01, sigma_w0=sigma, sigma_wa=0.02, rho_w0_wa=-0.8,
                    dw0_per_mag=1.0, dwa_per_mag=-1.0,
                )


class TestC4Witness(unittest.TestCase):
    def _witness(self, **gpu: object) -> dict:
        return c4.assemble_c4_witness(
            stage_manifest={}, gpu_results={"nss_runs": [], **gpu}, stage_run_meta={}, gpu_run_meta={}
        )

    def test_large_reference_errors_give_no_witness(self) -> None:
        good = {"candl_act_dr6_fp64": {"skipped": False, "abs_error_vs_official": 0.0},
                "class_v345_validation": {"cpl_bao_max_rel_err_vs_class": 4.0e-4}}
        self.assertEqual(set(self._witness(**good)["reference_checks"].values()), {"passed"})
        self.assertEqual(set(self._witness()["reference_checks"].values()), {"not_run"})
        for err in (9999.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "c4_candl_reference_mismatch"):
                self._witness(candl_act_dr6_fp64={"skipped": False, "abs_error_vs_official": err})
        with self.assertRaisesRegex(ValueError, "c4_candl_reference_mismatch"):
            self._witness(candl_act_dr6_fp64={"skipped": False})
        with self.assertRaisesRegex(ValueError, "c4_class_reference_mismatch"):
            self._witness(class_v345_validation={"lcdm_bao_max_rel_err_vs_class": 0.9})

    def test_remote_script_stops_on_a_large_reference_error(self) -> None:
        script = c4.build_c4_gpu_fp64_script()
        self.assertIn("assert candl_summary['abs_error_vs_official'] <= 1e-05", script)
        self.assertIn("assert all(v <= 0.001 for v in class_check.values())", script)

    def test_unconverged_sampling_is_named(self) -> None:
        run = {"dataset": "union3", "model": "lcdm", "prior": "nominal", "delta_mzp_mag": 0.0, "n_iters": 320}
        runs = [{**run, "stop_reason": "max_iterations_before_convergence"},
                {**run, "prior": "wide_plus1dec", "stop_reason": "converged"},
                {**run, "prior": "narrow_minus1dec"}]
        named = self._witness(nss_runs=runs)["nested_sampling_not_converged"]
        self.assertEqual(
            [(r["prior"], r["stop_reason"]) for r in named],
            [("nominal", "max_iterations_before_convergence"), ("narrow_minus1dec", "not_recorded")],
        )

    def test_attribution_says_what_the_hash_covers(self) -> None:
        attr = c4.build_c4_attribution_manifest({"candl_data": {"sha256": "a" * 64, "bytes": 1, "covers": "all files"}})
        entry = next(e for e in attr["primary_datasets"] if e["dataset_id"] == "candl_data")
        self.assertEqual(entry["verified_covers"], "all files")
        self.assertNotIn("sha256(test_spec.read_bytes())", c4.build_c4_cpu_staging_script())


if __name__ == "__main__":
    unittest.main()
