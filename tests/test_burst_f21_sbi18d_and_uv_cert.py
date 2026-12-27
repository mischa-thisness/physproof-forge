"""Tests for the 18D SBI report checks, its receipt and command, and the UV certificate renderer."""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import random
import tempfile
import time
import unittest
from pathlib import Path

from wave2.sbi_flow_boed_18d import (
    build_prospective_oed_commitment_bundle,
    build_sbi18d_class_c_pple_receipt,
    build_smoke_track_b_reports,
    build_u1_fp64_two_sampler_boed_script,
    build_u3_sbi_flow_training_script,
    main,
    validate_fp64_two_sampler_and_boed,
    validate_sbi18d_calibration_report,
)
from wave2.uv_models import (
    TEMPLATE_SCALAR_LQ_S3,
    TEMPLATE_U1_LMU_LTAU,
    build_uv_cert_controls,
    render_uv_theory_cert_lean,
    vector_zprime_uv_params,
)

NAN = float("nan")


def _bundle(rankings: list) -> dict:
    return build_prospective_oed_commitment_bundle(
        boed_rankings=rankings, pre_reg_timestamp_utc=1797790000, holdout_release_utc=1814400000
    )


def _run_main(argv: list) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue()


class TestReportChecks(unittest.TestCase):
    def test_nan_statistics_are_refused(self) -> None:
        sbi, fp64 = build_smoke_track_b_reports()
        sbi["estimators"]["affine_ensemble_5x"]["sbc"]["median_ks_pval"] = NAN
        _, errs = validate_sbi18d_calibration_report(sbi)
        self.assertEqual(errs, ["non_finite_value:estimators.affine_ensemble_5x.sbc.median_ks_pval"])
        fp64["two_sampler"]["max_split_rhat"] = NAN
        _, errs = validate_fp64_two_sampler_and_boed(fp64)
        self.assertEqual(errs, ["non_finite_value:two_sampler.max_split_rhat"])

    def test_calibration_without_flavio_is_refused(self) -> None:
        for value in (False, None):
            sbi, _ = build_smoke_track_b_reports()
            sbi["flavio_live_anchored"] = value
            _, errs = validate_sbi18d_calibration_report(sbi)
            self.assertEqual(errs, ["physics_cross_check_not_run:flavio_live_anchored"])

    def test_ranking_must_hold_each_design_once(self) -> None:
        _, fp64 = build_smoke_track_b_reports()
        copies = copy.deepcopy(fp64)
        copies["ipm_boed_rankings"] = [copies["ipm_boed_rankings"][0]] * 4
        unknown = copy.deepcopy(fp64)
        for i, row in enumerate(unknown["ipm_boed_rankings"]):
            row["design_id"] = f"unknown_{i}"
        for bad in (copies, unknown):
            _, errs = validate_fp64_two_sampler_and_boed(bad)
            self.assertEqual(errs, ["ipm_boed_rankings_incomplete"])


class TestCommitmentAndReceipt(unittest.TestCase):
    def test_eig_that_is_not_positive_gives_no_claim(self) -> None:
        for eig in (0.0, -3.0, 0.0004, NAN):
            with self.assertRaises(ValueError):
                _bundle([{"design_id": "belle2_5ab_q5_rkstar", "eig_nats": eig}])

    def test_bundle_has_no_bound_from_invented_samples(self) -> None:
        _, fp64 = build_smoke_track_b_reports()
        self.assertNotIn("bernstein", json.dumps(_bundle(fp64["ipm_boed_rankings"])))

    def test_receipt_names_no_lean_certificate_and_hashes_the_mm0_text(self) -> None:
        sbi, fp64 = build_smoke_track_b_reports()
        oed = _bundle(fp64["ipm_boed_rankings"])
        receipt = build_sbi18d_class_c_pple_receipt(sbi_report=sbi, fp64_report=fp64, oed_bundle=oed)
        cert = receipt["class_c_receipt"]["lean_class_a_certificate"]
        self.assertEqual((cert["module"], cert["source_sha256"]), ("none", ""))
        self.assertEqual(cert["nanoda_wasm"]["prospective_mm0_sha256"], oed["mm0_coanchor"]["mm0_sha256"])


class TestCommand(unittest.TestCase):
    def test_missing_input_path_is_an_error(self) -> None:
        for argv in ([], ["--sbi-json", "a.json"], ["--smoke", "--fp64-json", "b.json"]):
            code, out = _run_main(argv)
            self.assertEqual((code, out), (2, ""))

    def test_smoke_output_says_it_is_synthetic(self) -> None:
        code, out = _run_main(["--smoke"])
        receipt = json.loads(out)
        self.assertEqual(code, 0)
        self.assertIs(receipt["synthetic_smoke_fixture"], True)
        self.assertIs(receipt["class_c_receipt"]["empirical_class_c_gauntlet"]["synthetic_smoke_fixture"], True)

    def test_real_run_is_registered_at_the_time_it_runs(self) -> None:
        sbi, fp64 = build_smoke_track_b_reports()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, report in (("sbi", sbi), ("fp64", fp64)):
                del report["synthetic_smoke_fixture"]
                paths.append(Path(tmp) / f"{name}.json")
                paths[-1].write_text(json.dumps(report), encoding="utf-8")
            before = int(time.time())
            if before >= 1814400000:
                self.skipTest("the designs' release date has passed")
            _, out = _run_main(["--sbi-json", str(paths[0]), "--fp64-json", str(paths[1])])
        receipt = json.loads(out)
        self.assertIs(receipt["synthetic_smoke_fixture"], False)
        self.assertGreaterEqual(receipt["prospective_oed_bundle"]["manifest"]["pre_reg_timestamp_utc"], before)


class TestWorkerScripts(unittest.TestCase):
    def test_scripts_parse_and_flavio_failure_stops_the_training(self) -> None:
        ast.parse(build_u1_fp64_two_sampler_boed_script(output_path="o", session_name="s"))
        src = build_u3_sbi_flow_training_script(output_path="o", session_name="s")
        func = next(n for n in ast.parse(src).body if getattr(n, "name", "") == "calibrate_real_physics_jacobian")
        handlers = [h for n in ast.walk(func) if isinstance(n, ast.Try) for h in n.handlers]
        self.assertEqual([type(h.body[-1]) for h in handlers], [ast.Raise])

    def test_rank_c2st_tells_miscalibrated_ranks_from_uniform_ones(self) -> None:
        src = build_u3_sbi_flow_training_script(output_path="o", session_name="s")
        func = next(n for n in ast.parse(src).body if getattr(n, "name", "") == "rank_c2st")
        scope: dict = {}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "rank_c2st", "exec"), scope)
        rng = random.Random(21)
        uniform = [[rng.random() for _ in range(300)] for _ in range(18)]
        shifted = [[min(1.0, max(0.0, rng.gauss(0.60, 0.19))) for _ in range(300)] for _ in range(18)]
        mean = lambda dims: sum(map(scope["rank_c2st"], dims)) / len(dims)
        self.assertLess(mean(uniform), 0.53)
        self.assertGreater(mean(shifted), 0.62)


class TestUvCertificate(unittest.TestCase):
    def test_certificate_keeps_the_uv_matching_theorem_and_the_axiom_asserts(self) -> None:
        for g, m in ((-0.349, 1.988), (0.349992, 2.000482)):
            uv = vector_zprime_uv_params(TEMPLATE_U1_LMU_LTAU, g, m)
            candidate, mutants, _ = build_uv_cert_controls(
                candidate_g_eff=uv.g_1e4 / 10000.0, candidate_m_tev=uv.m_gev / 1000.0
            )
            src = render_uv_theory_cert_lean("UvZPrimeLeptoquark", candidate, mutants, uv_params=uv)
            self.assertIn("theorem candidate_uv_matching_ok :", src)
            pure = [ln.split()[1] for ln in src.splitlines() if ln.startswith("assert_pure_kernel ")]
            zero = [ln.split()[1] for ln in src.splitlines() if ln.startswith("assert_zero_axioms ")]
            self.assertIn("candidate_uv_matching_ok", pure)
            self.assertEqual(pure, zero)

    def test_template_without_a_matching_check_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            vector_zprime_uv_params(TEMPLATE_SCALAR_LQ_S3, -0.25, 3.5)


if __name__ == "__main__":
    unittest.main()
