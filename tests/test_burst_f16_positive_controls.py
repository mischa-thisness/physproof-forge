"""Valid inputs for guards in the mutation catalog: each test runs the guard and must pass on every mutant of it."""
from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from campaigns.c1_nist_bell import evaluate_k1_ville_holdout, validate_c1_run_role, verify_lhv_admissible_pef
from campaigns.c2_lvk_kerr_area import (
    DisjointInspiralRingdownGate,
    assert_consistent_source_frame,
    compute_malmquist_weights,
    evaluate_kerr_area_posterior,
    kerr_area_physical_km2,
    validate_disjoint_inspiral_ringdown_gate,
)
from campaigns.c3b_hepdata_pyhf import evaluate_histfactory_poisson_cls
from campaigns.c4_jax_cosmology import (
    exact_rational_ldlt,
    load_typed_desi_bao_vector,
    make_desi_dr2_file_order_rows,
    validate_c4_dataset_surface,
    validate_c4_package,
)
from campaigns.c5_qpu_shots import validate_arm_shot_budget, validate_c5_archive_metrics, validate_c5_zenodo_record
from campaigns.colab_runner import assert_safe_to_stop_session
from campaigns.fleet_arbiter import TENANT_PHYSPROOF, assert_cross_fleet_session_safe
from campaigns.omnibus_extractor import _mark_planned_status
from campaigns.physproof_bench_arena import (
    assert_forgesim_ablation_zero_heldout_leakage,
    assert_valid_run_mode_provenance,
    get_frontier_targets,
    partition_wave2_arena_targets,
    validate_frontier_tier_targets,
)
from forge.lifted_theory import PIN, check_loop_file, statement_pin
from forge.sim_ledger import alpha_rename_lean_target
from guards.kernel_primitives import counting_probe
from guards.pple_receipt import build_wave2_class_c_receipt, validate_wave2_class_c_receipt
from guards.rsi_guard import check_theory_cert_allowlist
from guards.spdx_audit import (
    SPDX_TIER_CC0,
    _classify_dist,
    audit_zero_byte_surface,
    validate_dataset_provenance_entry,
)
from tests import test_lean_check, test_lifted_theory
from tests.test_kernel_primitives import rejected_declarations


class TestGuards(unittest.TestCase):
    def test_theory_cert_path(self) -> None:
        self.assertEqual(check_theory_cert_allowlist(["PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean"]), [])

    def test_class_c_receipt(self) -> None:
        receipt = build_wave2_class_c_receipt(
            theory_id="Mvw2Pilot",
            lean_module="PhysProof.TheoryCerts.Mvw2Pilot.Cert",
            lean_cert_sha256="a" * 64,
            nanoda_wasm_report={"ok": True, "axioms": []},
            empirical_summary={"log_b10_sm_null": 0.0},
            negative_controls={"passed": 4, "total": 4},
            pple_bin_sha256="b" * 64,
            pple_chain_tip_sha256="c" * 64,
            trial_count_cumulative=1,
        )
        self.assertEqual(validate_wave2_class_c_receipt(receipt), (True, []))

    def test_counting_probe(self) -> None:
        text, theorem = counting_probe(True, 2)
        self.assertEqual(rejected_declarations(text, [theorem]), [])

    def test_spdx_dist(self) -> None:
        class Meta(dict):
            def get_all(self, key: str):
                return self.get(key, [])

        class Dist:
            metadata = Meta({"Name": "clean-mit", "License-Expression": "MIT"})
            version = "1.0.0"
            files = ["LICENSE"]

            def __init__(self, root: Path) -> None:
                self.root = root

            def locate_file(self, rel: str) -> Path:
                return self.root / rel

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge\n", "utf-8")
            self.assertEqual(_classify_dist(Dist(Path(td)))["status"], "PASS")

    def test_spdx_dataset(self) -> None:
        ok, errs, tier = validate_dataset_provenance_entry(
            {
                "dataset_id": "nist-shalm-2015",
                "spdx": "17 U.S.C. § 105",
                "source_ref": "https://s3.amazonaws.com/nist-belltestdata/belldata/",
                "target_surface": "physproof_cc0",
                "raw_bytes_in_target": 0,
                "zero_bundled_raw_data": True,
            }
        )
        self.assertTrue(ok, errs)
        self.assertEqual(tier, SPDX_TIER_CC0)

    def test_spdx_surface(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "Summary.lean").write_text("def count : Nat := 11892\n", "utf-8")
            ok, errs, summary = audit_zero_byte_surface(Path(td), surface="physproof_cc0")
            self.assertTrue(ok, errs)
            self.assertEqual(summary["files_scanned"], 1)


class TestCampaigns(unittest.TestCase):
    GATE = DisjointInspiralRingdownGate(
        inspiral_start_s=-2.0,
        inspiral_end_s=-0.001,
        ringdown_start_s=0.006,
        ringdown_end_s=0.100,
        post_transient_gap_s=0.006,
    )

    def test_c1_run_role(self) -> None:
        self.assertEqual(validate_c1_run_role("19_45_nolightconeshift", for_bell_claim=True)["role"], "holdout_test")

    def test_c1_holdout(self) -> None:
        flat = [1_000_000_000] * 16
        self.assertTrue(verify_lhv_admissible_pef(flat, 1_000_000_000, tau_num=1, tau_den=2000)[0])
        result = evaluate_k1_ville_holdout([1000] * 16, flat, 1_000_000_000, tau_num=1, tau_den=2000)
        self.assertFalse(result["violates_lhv_1e3"])

    def test_c2_gate_and_posterior(self) -> None:
        self.assertTrue(validate_disjoint_inspiral_ringdown_gate(self.GATE)["disjoint_verified"])
        weights = compute_malmquist_weights([1.0, 1.0], [0.25, 0.75])["normalized_weights"]
        self.assertAlmostEqual(weights[0], 0.75, places=6)
        self.assertGreater(kerr_area_physical_km2(30.0, 0.0), kerr_area_physical_km2(30.0, 0.68))
        result = evaluate_kerr_area_posterior(
            gate=self.GATE,
            inspiral_samples=[(33.6, 0.05, 32.2, 0.05), (34.0, 0.08, 31.8, 0.04)],
            ringdown_samples=[(62.7, 0.68), (63.1, 0.67)],
            p_det=[0.85, 0.80],
            require_area_theorem_pass=True,
        )
        self.assertTrue(result["area_theorem_consistent"])

    def test_c2_source_frame(self) -> None:
        assert_consistent_source_frame(
            [{"t0_tag": t, "frame": "detector_converted_to_source"} for t in ("rd220_t0_12M", "rd220_t0_15M")]
        )

    def test_c3b_limit(self) -> None:
        result = evaluate_histfactory_poisson_cls(
            model_id="vector_lq_u1", observed=[13], background=[10.0], signal=[6.0]
        )
        self.assertAlmostEqual(result["mu_hat_clamped"], 0.5, places=5)

    def test_c4_package_and_surface(self) -> None:
        self.assertEqual(validate_c4_package("blackjax==1.7.1"), "blackjax")
        self.assertEqual(
            validate_c4_dataset_surface(
                dataset_id="pantheon_plus",
                spdx=None,
                source_ref="https://github.com/PantheonPlusSH0ES/DataRelease",
                target_surface="ephemeral_tmp",
            ),
            "SPDX_NULL_EPHEMERAL_TMP_ONLY",
        )

    def test_c4_bao_vector_and_ldlt(self) -> None:
        self.assertEqual(load_typed_desi_bao_vector(make_desi_dr2_file_order_rows())["n_points"], 13)
        four, two, five = Fraction(4), Fraction(2), Fraction(5)
        self.assertEqual(exact_rational_ldlt([[four, two], [two, five]])[1], [four, four])

    def test_c5_archive(self) -> None:
        self.assertEqual(validate_c5_zenodo_record(20768087, license_spdx="CC-BY-4.0")["zenodo_id"], 20768087)
        validate_arm_shot_budget(
            claimed_arm_shots=18432, shots_per_basis=6144, n_bases=3, parent_job_total_shots=73728
        )
        validate_c5_archive_metrics(
            23683180,
            {
                "status": "checksum_verified_only",
                "n_shots_sampled": 0,
                "min_eig_observed": None,
                "choi_psd_within_slack": None,
            },
        )

    def test_own_session_may_be_stopped(self) -> None:
        assert_safe_to_stop_session("exp-c1-mine", pre_existing_sessions=(), owned_sessions={"exp-c1-mine"})
        assert_cross_fleet_session_safe(
            caller_tenant=TENANT_PHYSPROOF, target_session="exp-c1-mine", owned_sessions=("exp-c1-mine",)
        )

    def test_omnibus_status_of_a_finished_run(self) -> None:
        campaign = {"id": "C1", "etier": 2, "wave": "W2"}
        bridge = {"id": "B1"}
        merged = {"B1": {"lean_modules": ["PhysProof.B1"], "theorems": ["t"], "theorem_count": 1}}
        _mark_planned_status([campaign], [bridge], run_receipts={"C1": "receipt.json"}, detected_bridges=merged)
        self.assertEqual((bridge["kernel_checked"], bridge["lean_status"]), (True, "merged"))
        self.assertEqual((campaign["achieved_etier"], campaign["status"]), (2, "VERIFIED"))

    def test_bench_arena(self) -> None:
        assert_valid_run_mode_provenance(
            "live_verified",
            stock_lean_verified_count=12,
            colab_session_name="exp-bench-u3",
            teardown_confirmed=True,
            cu_consumed=0.12,
        )
        assert_forgesim_ablation_zero_heldout_leakage(
            "Use congrArg.", partition_wave2_arena_targets(), heldout_decl_names=()
        )
        self.assertEqual(validate_frontier_tier_targets(get_frontier_targets())["frontier_targets_total"], 8)


class TestForge(unittest.TestCase):
    def test_alpha_rename(self) -> None:
        renamed = alpha_rename_lean_target("theorem q411_scale (x y : Int) : x + y = y + x", seed="s")
        self.assertEqual(set(renamed["binder_map"]), {"x", "y"})

    def test_loop_file(self) -> None:
        claims = test_lifted_theory.TestClaims
        claims.setUpClass()
        case = claims("test_certificate_states_the_claim")
        self.addCleanup(case.doCleanups)
        receipt = {PIN: statement_pin(claims.system, "toy")}
        with mock.patch("forge.lifted_theory.verify_cic0_closure_with_nanoda", return_value=receipt):
            self.assertEqual(check_loop_file(case.file(claims.text), "toy", claims.system), receipt)

    def test_lean_check_of_a_file(self) -> None:
        driver = test_lean_check.TestDriver
        driver.setUpClass()
        case = driver("test_accepted_file")
        self.addCleanup(case.doCleanups)
        receipt = case.check(test_lean_check.StandIn())
        self.assertEqual((receipt["axioms"], receipt["kernel_authority"]), ([], 0))


if __name__ == "__main__":
    unittest.main()
