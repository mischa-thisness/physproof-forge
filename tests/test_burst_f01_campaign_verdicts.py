"""The verdicts of campaigns C1, C2 and C3a: what counts as consistent, excluded or a bound, and what stops a run."""
from __future__ import annotations

import ast
import json
import math
import os
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from campaigns import c1_nist_bell, c2_lvk_kerr_area
from campaigns.c1_nist_bell import NIST_C1_RUNS, build_c1_reduction_shell_script, synthesize_c1_certificate_bundle
from campaigns.c2_lvk_kerr_area import (
    DisjointInspiralRingdownGate,
    assemble_c2_witness,
    build_c2_cpu_staging_script,
    build_c2_gpu_fp64_script,
    evaluate_kerr_area_posterior,
)
from campaigns.c3a_cern_dimuon import (
    DIMUON_MASS_EDGES_GEV,
    _poisson_cdf_float,
    analyze_dimuon_histogram_for_c3a,
    conservative_poisson_lambda_rat,
)


def nist_counts(scale: int) -> list[int]:
    """Counts of one run that violate local realism, 100 million trials for ``scale`` 1."""
    small = {
        (0, 0): (600, 600, 2000), (0, 1): (600, 550, 2050), (1, 0): (550, 600, 2050), (1, 1): (2500, 2500, 80),
    }
    counts = []
    for xy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        counts += [25_000_000 - sum(small[xy]), *small[xy]]
    return [c * scale for c in counts]


def nist_reduction(scale: int = 1) -> dict:
    def run(run_id: str, factor: int) -> dict:
        counts = nist_counts(factor)
        return {
            "merkle": {"total_bytes": NIST_C1_RUNS[run_id]["expected_bytes"], "merkle_root": "0" * 64},
            "reduction": {
                "counts_16_full": counts, "counts_16_win5": counts, "valid_trials": sum(counts), "raw_lengths": {},
                "double_fire_a_mapped_to_0": 0, "double_fire_b_mapped_to_0": 0, "ch_j_full": 1, "ch_j_win5": 1,
            },
        }

    return {"runs": {"01_11": run("01_11", 1), "02_54": run("02_54", scale)}}


class TestC1Bounds(unittest.TestCase):
    def test_p_value_bound_is_never_zero(self) -> None:
        cert = synthesize_c1_certificate_bundle(nist_reduction(scale=4))
        holdout = cert["holdouts"]["02_54"]["k1_full16"]
        self.assertGreater(holdout["log10_wealth_lb"], 330.0)
        for bound in (
            holdout["ville_p_upper"],
            cert["combined_holdouts"]["full16"]["ville_p_upper"],
            cert["combined_holdouts"]["win5"]["ville_p_upper"],
            cert["tau_sensitivity_1e3"]["combined_ville_p_upper"],
        ):
            self.assertGreater(bound, 0.0)
            self.assertLessEqual(bound, 1e-299)

    def test_file_of_another_size_stops_the_certificate(self) -> None:
        for run_id in ("01_11", "02_54"):
            raw = nist_reduction()
            raw["runs"][run_id]["merkle"]["total_bytes"] -= 1
            with self.assertRaisesRegex(ValueError, f"c1_file_size_mismatch: '{run_id}'"):
                synthesize_c1_certificate_bundle(raw)
        cert = synthesize_c1_certificate_bundle(nist_reduction())
        self.assertEqual(cert["holdouts"]["02_54"]["merkle"]["expected_bytes"], NIST_C1_RUNS["02_54"]["expected_bytes"])
        self.assertIn("c1_file_size_mismatch", build_c1_reduction_shell_script())

    def test_failed_negative_control_stops_the_certificate(self) -> None:
        real = c1_nist_bell.evaluate_k1_ville_holdout
        uniform = c1_nist_bell.make_fair_coin_negative_control_counts(100_000_000)

        def broken(counts, *args, **kwargs):
            result = real(counts, *args, **kwargs)
            return {**result, "log10_wealth_lb": 4.0} if list(counts) == uniform else result

        with mock.patch.object(c1_nist_bell, "evaluate_k1_ville_holdout", broken):
            with self.assertRaisesRegex(ValueError, "c1_negative_control_failed: negative_control_lhv_uniform"):
                synthesize_c1_certificate_bundle(nist_reduction())


def witness(**changes) -> dict:
    arguments = {
        "stage_manifest": {}, "gpu_results": {"device": "cpu", "dtype": "float64", "t0_sweeps": []},
        "stage_run_meta": {"sku": "cpu-highram"}, "gpu_run_meta": {"sku": "cpu-highram"},
    }
    return assemble_c2_witness(**{**arguments, **changes})


def sweep(inspiral_file: str) -> dict:
    return {
        "t0_tag": "rd220_t0_0M", "inspiral_file": inspiral_file, "chif_median": 0.68, "mf_median_msun": 62.7,
        "a_final_median_km2": 370000.0,
    }


class TestC2AreaTest(unittest.TestCase):
    def test_consistent_needs_95_percent(self) -> None:
        def evaluate(n_up: int, **kwargs) -> dict:
            return evaluate_kerr_area_posterior(
                gate=DisjointInspiralRingdownGate(-2.0, -0.001, 0.006, 0.1, 0.006),
                inspiral_samples=[(33.6, 0.05, 32.2, 0.05)] * 100,
                ringdown_samples=[(62.7, 0.68)] * n_up + [(42.0, 0.95)] * (100 - n_up),
                **kwargs,
            )

        self.assertTrue(evaluate(96, require_area_theorem_pass=True)["area_theorem_consistent"])
        for n_up in (51, 94):
            self.assertFalse(evaluate(n_up)["area_theorem_consistent"])
            with self.assertRaisesRegex(ValueError, "c2_hawking_area_violation"):
                evaluate(n_up, require_area_theorem_pass=True)

    def test_staging_script_fills_in_no_masses_spins_or_redshift(self) -> None:
        script = build_c2_cpu_staging_script()
        self.assertNotRegex(script, r"np\.median\(m1_use\)\) >")
        self.assertNotIn("full_like", script)
        self.assertNotIn("z_event_med = 0.088", script)
        self.assertIn("c2_missing_event_redshift", script)
        for script in (script, build_c2_gpu_fp64_script()):
            ast.parse(script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0])

    def test_inspiral_masses_may_not_stay_in_the_detector_frame(self) -> None:
        def stage(frame: str) -> dict:
            return {"disjoint_posteriors_extracted": {"inspiral_files": [{"file": "x", "frame": frame}]}}

        for frame in ("source", "detector_converted_to_source"):
            witness(stage_manifest=stage(frame))
        with self.assertRaisesRegex(ValueError, "c2_mixed_mass_frame_violation"):
            witness(stage_manifest=stage("detector"))

    def test_full_imr_area_is_never_the_initial_area(self) -> None:
        self.assertNotIn("'lvk_gw250114_nrsur_area'", build_c2_gpu_fp64_script())
        with self.assertRaisesRegex(ValueError, "c2_full_imr_mode_banned"):
            witness(gpu_results={"t0_sweeps": [sweep("lvk_gw250114_nrsur_area[col=0]_km2")]})
        for source, quarantined in (("inspiral.h5", True), ("lvk_gw250114_imrct_area[col=0]_km2", False)):
            scope = witness(gpu_results={"t0_sweeps": [sweep(source)]})["inspiral_area_epistemic_scope"]
            self.assertIs(scope["pickled_imrct_area_npy_quarantined"], quarantined)

    def test_failed_negative_control_stops_the_witness(self) -> None:
        with mock.patch.object(c2_lvk_kerr_area, "compute_malmquist_weights", lambda raw, p_det: {
            "normalized_weights": [1.0 / len(raw)] * len(raw), "effective_sample_size": float(len(raw)),
        }):
            with self.assertRaisesRegex(ValueError, "c2_negative_control_failed: malmquist_blind_region_rejected"):
                witness()

    def test_chosen_cpu_is_not_reported_as_a_failed_gpu(self) -> None:
        marks = {
            "C2_STAGE": {"archives": {}},
            "C2_FP64": {"device": "cpu", "dtype": "float64", "t0_sweeps": []},
        }

        class Backend:
            def __init__(self, **_) -> None:
                self.answers = [f"{k}_JSON_BEGIN\n{json.dumps(v)}\n{k}_JSON_END" for k, v in marks.items()]

            def exec_script(self, *_):
                return 0, self.answers.pop(0)

        class Runner:
            cu_spent = 0.0

            def __init__(self, **_) -> None:
                pass

            def run_campaign(self, spec, payload_fn):
                return {"result": payload_fn(spec.session_name, lambda *_: None)}

            def raise_if_machine_may_be_running(self) -> None:
                pass

        # The campaign uses ./out, so it runs in a folder of its own.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = temporary.name
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder)
        with (
            mock.patch.object(c2_lvk_kerr_area, "CliColabBackend", Backend),
            mock.patch.object(c2_lvk_kerr_area, "LaneBCampaignRunner", Runner),
            mock.patch.object(c2_lvk_kerr_area, "open_lane_b_ledger", lambda path: None),
            mock.patch("builtins.print"),
        ):
            result = c2_lvk_kerr_area.run_c2_colab(
                gpu_sku="cpu-highram", out_witness_path=Path(folder, "w"), out_attribution_path=Path(folder, "a"),
            )
        self.assertIsNone(result["compute"]["gpu_fallback_reason"])


def dimuon(counts: list[int]) -> dict:
    return analyze_dimuon_histogram_for_c3a(
        mass_edges_gev=DIMUON_MASS_EDGES_GEV, counts=counts, total_events_scanned=1, total_dimuon_pairs=sum(counts),
        files_processed=57, total_bytes_streamed=1,
    )


class TestC3aExclusions(unittest.TestCase):
    def test_poisson_probability(self) -> None:
        for n, lam in ((0, 0.5), (3, 7.25), (12, 9.5), (361, 431.2), (361, 350.0), (1450, 1479.5)):
            exact = sum((Fraction(lam) ** k / math.factorial(k) for k in range(n + 1)), Fraction(0)) if n < 20 else None
            if exact is None:
                exact = math.fsum(math.exp(k * math.log(lam) - lam - math.lgamma(k + 1)) for k in range(n + 1))
                self.assertAlmostEqual(_poisson_cdf_float(n, lam) / exact, 1.0, places=9)
            else:
                self.assertAlmostEqual(_poisson_cdf_float(n, lam), float(exact) * math.exp(-lam), places=12)
        self.assertEqual(_poisson_cdf_float(0, 5000.0), 0.0)

    def test_data_below_the_background_exclude_nothing(self) -> None:
        # The window 1300-1800 GeV holds 20% less than the fit, and the expected signal is only 6.8 events.
        counts = []
        for lo, hi in zip(DIMUON_MASS_EDGES_GEV, DIMUON_MASS_EDGES_GEV[1:]):
            smooth = 9.4e5 * (math.sqrt(lo * hi) / 150.0) ** -4 * (hi - lo) / 100.0
            counts.append(int(smooth * (0.8 if 1300.0 <= lo < 1800.0 else 1.0)))
        window = dimuon(counts)["u1_b_minus_l_exclusions"][2]
        self.assertLess(window["n_obs"], window["b_est"])
        self.assertLess(window["cl_b_est"], 0.05)
        self.assertGreater(window["cl_s_upper"], 0.05)
        self.assertFalse(window["excluded_95cl"])

    def test_no_background_fit_no_exclusion(self) -> None:
        with self.assertRaisesRegex(ValueError, "c3a_background_fit_failed: 0 usable bins"):
            dimuon([0] * (len(DIMUON_MASS_EDGES_GEV) - 1))

    def test_poisson_mean_is_never_rounded_up(self) -> None:
        for lam in (0.001, 0.0099, 0.01, 0.5, 23.789, 1e-9):
            num, den = conservative_poisson_lambda_rat(lam)
            self.assertGreater(num, 0)
            self.assertLessEqual(Fraction(num, den), Fraction(lam))


if __name__ == "__main__":
    unittest.main()
