#!/usr/bin/env python3
"""Hermetic pure-stdlib unit tests for `campaigns/metal_smt_silicon_fuzz.py`."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from campaigns.metal_smt_silicon_fuzz import (
    AUTONOMOUS_FUZZ_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    MIN_FORGED_LRAT_CONTROLS,
    MIN_RTL_MUTANTS,
    MIN_SMT_QUERIES,
    REQUIRED_YOSYS_SELF_CHECK_MODULES,
    REQUIRED_YOSYS_SYNTH_EQUIV_MODULES,
    RTL_MUTATION_SPECS,
    SCHEMA_METAL_FUZZ_RECEIPT,
    MetalFuzzGuardError,
    assert_execute_flag_gate,
    assert_forged_lrat_mutants_killed,
    assert_gcp_credit_and_spot_guard,
    assert_rtl_mutation_floor,
    assert_zero_soundness_disagreements,
    assemble_verified_receipt,
    build_pple_v1_artifact_for_receipt,
    render_metal_smt_fuzz_driver_rs,
    render_rtl_fault_runner_py,
    validate_metal_fuzz_receipt,
    verify_rtl_anchors_against_source,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    find_pii_or_local_paths,
    validate_pple_v1_index_bytes,
)


def _sample_valid_run_result() -> dict:
    return {
        "platform": "gcp_u3_spot",
        "compute_pool": "U3",
        "sku": "c2d-highcpu-32",
        "zone": "us-central1-a",
        "vcpus": 32,
        "cpu_model": "AMD EPYC 7B13",
        "rustc_version": "rustc 1.93.0",
        "wall_time_s": 214.5,
        "estimated_credit_usd": 0.0215,
        "cu_consumed": 0.0,
        "metal_smt": {
            "total_queries": 1_000_000,
            "sat_count": 382_410,
            "unsat_count": 617_590,
            "soundness_disagreements": 0,
            "sat_model_failures": 0,
            "lrat_slice_verified": 617_590,
            "lrat_binary_verified": 617_590,
            "lrat_failures": 0,
            "total_lrat_steps": 4_120_330,
            "max_lrat_steps": 148,
            "total_lrat_wire_bytes": 48_900_120,
            "total_lrat_deletes": 312,
            "total_cegar_rounds": 1_240_000,
            "total_array_lemmas": 240_000,
            "threads": 32,
            "seed_hex": "0x5eedcafe20261221",
            "elapsed_s": 88.4,
            "queries_per_sec": 11312.2,
            "forged_lrat_controls": {
                "total": 6,
                "killed": 6,
                "cases": [
                    {"mutant_id": "truncated_proof", "slice_rejected": True, "binary_rejected": True},
                    {"mutant_id": "bogus_hint_id", "slice_rejected": True, "binary_rejected": True},
                    {"mutant_id": "flipped_literal", "slice_rejected": True, "binary_rejected": True},
                    {"mutant_id": "missing_empty_clause", "slice_rejected": True, "binary_rejected": True},
                    {"mutant_id": "deleted_hint_reuse", "slice_rejected": True, "binary_rejected": True},
                    {"mutant_id": "non_monotonic_clause_id", "slice_rejected": True, "binary_rejected": True},
                ],
            },
        },
        "rtl_mutation": {
            "baseline_tb_passed": True,
            "baseline_tb_marker": "RTL_TB_OK: All 9 PhysProof-SoC Verilog hardware gates passed!",
            "baseline_fail_count": 0,
            "yosys_baseline_ok": True,
            "yosys_self_equiv_modules": {
                mod: {"proved_equiv": True, "equiv_not_proven": False, "rc": 0, "elapsed_ms": 12.0}
                for mod in REQUIRED_YOSYS_SELF_CHECK_MODULES
            },
            "mutants_tested": 73,
            "killed": 66,
            "survived": 7,
            "build_errors": 0,
            "kill_rate": round(66 / 73, 6),
            "yosys_equiv_not_proven": 73,
            "yosys_equiv_not_proven_rate": 1.0,
            "elapsed_s": 14.2,
            "surviving_mutants": [],
        },
        "teardown": {
            "vm_name": "pp-metal-fuzz-u3-20261221-000000",
            "delete_command_ok": True,
            "running_vms_post_teardown": 0,
            "verified_zero_orphan_vms": True,
        },
    }


def _sample_provenance() -> dict:
    return {
        "tarball_bytes": 65536,
        "tarball_sha256": "a" * 64,
        "stage0_lrat_check_sha256": "b" * 64,
        "metal_smt_sha256": "c" * 64,
        "physproof_soc_v_sha256": "d" * 64,
        "tb_physproof_soc_v_sha256": "e" * 64,
    }


def _sample_valid_receipt() -> dict:
    receipt, _raw = assemble_verified_receipt(
        run_result=_sample_valid_run_result(),
        provenance=_sample_provenance(),
    )
    return receipt


class TestMetalSmtSiliconFuzzGuards(unittest.TestCase):
    def test_constants_and_execute_flag_gate_positive(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertFalse(AUTONOMOUS_FUZZ_DEFAULT_ENABLED)
        assert_execute_flag_gate(execute=True)

    def test_execute_flag_gate_blocks_default_and_autonomous(self) -> None:
        with self.assertRaises(MetalFuzzGuardError):
            assert_execute_flag_gate(execute=False)
        with self.assertRaises(MetalFuzzGuardError):
            assert_execute_flag_gate(execute=True, autonomous_default=True)

    def test_gcp_credit_and_spot_guard_accepts_valid_u3_spot(self) -> None:
        assert_gcp_credit_and_spot_guard(
            config_name="ultra-tertiary",
            spot=True,
            max_run_s=3600,
            verified_credits_usd=399.99,
            estimated_cost_usd=0.25,
        )

    def test_gcp_credit_and_spot_guard_blocks_default_and_non_allowlisted(self) -> None:
        for bad_cfg in ("default", "primary", "", "ultra-unknown", "non-allowlisted-proj"):
            with self.assertRaises(MetalFuzzGuardError, msg=f"expected rejection for {bad_cfg!r}"):
                assert_gcp_credit_and_spot_guard(
                    config_name=bad_cfg,
                    spot=True,
                    max_run_s=3600,
                    verified_credits_usd=399.99,
                )

    def test_gcp_credit_and_spot_guard_blocks_non_spot_overlong_and_low_credits(self) -> None:
        # Non-Spot VM rejected
        with self.assertRaises(MetalFuzzGuardError):
            assert_gcp_credit_and_spot_guard("ultra-tertiary", False, 3600, 399.99)
        # Duration > 3600s rejected
        with self.assertRaises(MetalFuzzGuardError):
            assert_gcp_credit_and_spot_guard("ultra-tertiary", True, 3601, 399.99)
        # Duration <= 0 rejected
        with self.assertRaises(MetalFuzzGuardError):
            assert_gcp_credit_and_spot_guard("ultra-tertiary", True, 0, 399.99)
        # Credits < $10.00 rejected
        with self.assertRaises(MetalFuzzGuardError):
            assert_gcp_credit_and_spot_guard("ultra-tertiary", True, 3600, 9.99)
        # Budget estimate > $1.50 rejected
        with self.assertRaises(MetalFuzzGuardError):
            assert_gcp_credit_and_spot_guard(
                "ultra-tertiary", True, 3600, 399.99, estimated_cost_usd=1.51
            )

    def test_zero_soundness_disagreements_passes_clean_receipt(self) -> None:
        receipt = _sample_valid_receipt()
        assert_zero_soundness_disagreements(receipt)

    def test_zero_soundness_disagreements_fails_closed_on_disagreement_or_lrat_gap(self) -> None:
        base = _sample_valid_receipt()

        # Non-zero soundness disagreement
        bad1 = copy.deepcopy(base)
        bad1["metal_smt"]["soundness_disagreements"] = 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_zero_soundness_disagreements(bad1)

        # Missing binary LRAT replay on even 1 UNSAT
        bad2 = copy.deepcopy(base)
        bad2["metal_smt"]["lrat_binary_verified"] -= 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_zero_soundness_disagreements(bad2)

        # SAT model check failure
        bad3 = copy.deepcopy(base)
        bad3["metal_smt"]["sat_model_failures"] = 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_zero_soundness_disagreements(bad3)

        # Below 1M query floor
        bad4 = copy.deepcopy(base)
        bad4["metal_smt"]["total_queries"] = MIN_SMT_QUERIES - 1
        bad4["metal_smt"]["sat_count"] -= 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_zero_soundness_disagreements(bad4)

    def test_forged_lrat_mutants_killed_passes_6_of_6(self) -> None:
        base = _sample_valid_receipt()
        assert_forged_lrat_mutants_killed(base)

    def test_forged_lrat_mutants_killed_fails_closed_on_escaped_or_too_few(self) -> None:
        base = _sample_valid_receipt()

        # One forged mutant escaped
        bad1 = copy.deepcopy(base)
        bad1["metal_smt"]["forged_lrat_controls"]["killed"] = 5
        with self.assertRaises(MetalFuzzGuardError):
            assert_forged_lrat_mutants_killed(bad1)

        # Binary verifier accepted a forged mutant
        bad2 = copy.deepcopy(base)
        bad2["metal_smt"]["forged_lrat_controls"]["cases"][0]["binary_rejected"] = False
        with self.assertRaises(MetalFuzzGuardError):
            assert_forged_lrat_mutants_killed(bad2)

        # Fewer than 4 forged controls
        bad3 = copy.deepcopy(base)
        bad3["metal_smt"]["forged_lrat_controls"]["cases"] = bad3["metal_smt"]["forged_lrat_controls"]["cases"][:3]
        bad3["metal_smt"]["forged_lrat_controls"]["total"] = 3
        bad3["metal_smt"]["forged_lrat_controls"]["killed"] = 3
        with self.assertRaises(MetalFuzzGuardError):
            assert_forged_lrat_mutants_killed(bad3)

    def test_rtl_mutation_floor_passes_honest_receipt(self) -> None:
        base = _sample_valid_receipt()
        assert_rtl_mutation_floor(base, min_kill_rate=0.90)

    def test_rtl_mutation_floor_fails_closed_on_bypassed_tb_build_errors_or_low_kill_rate(self) -> None:
        base = _sample_valid_receipt()

        # Corrupted / failed baseline testbench
        bad1 = copy.deepcopy(base)
        bad1["rtl_mutation"]["baseline_tb_passed"] = False
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad1)

        # Missing RTL_TB_OK marker
        bad2 = copy.deepcopy(base)
        bad2["rtl_mutation"]["baseline_tb_marker"] = "SIM_SKIPPED"
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad2)

        # Compile error masquerading in accounting
        bad3 = copy.deepcopy(base)
        bad3["rtl_mutation"]["build_errors"] = 1
        bad3["rtl_mutation"]["survived"] -= 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad3)

        # Below 90% kill rate floor
        bad4 = copy.deepcopy(base)
        bad4["rtl_mutation"]["killed"] = 60
        bad4["rtl_mutation"]["survived"] = 13
        bad4["rtl_mutation"]["kill_rate"] = round(60 / 73, 6)
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad4, min_kill_rate=0.90)

        # Incomplete Yosys equivalence check
        bad5 = copy.deepcopy(base)
        bad5["rtl_mutation"]["yosys_equiv_not_proven"] = 70
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad5)

        # Missing or failed unchanged-circuit Yosys self-check for pp_mac61_unit / pp_pmp_entry
        for req_mod in ("pp_mac61_unit", "pp_pmp_entry"):
            bad_missing = copy.deepcopy(base)
            del bad_missing["rtl_mutation"]["yosys_self_equiv_modules"][req_mod]
            with self.assertRaises(MetalFuzzGuardError, msg=f"expected failure when {req_mod} omitted"):
                assert_rtl_mutation_floor(bad_missing)

            bad_failed = copy.deepcopy(base)
            bad_failed["rtl_mutation"]["yosys_self_equiv_modules"][req_mod]["proved_equiv"] = False
            with self.assertRaises(MetalFuzzGuardError, msg=f"expected failure when {req_mod} not proved"):
                assert_rtl_mutation_floor(bad_failed)

            bad_flagged = copy.deepcopy(base)
            bad_flagged["rtl_mutation"]["yosys_self_equiv_modules"][req_mod]["equiv_not_proven"] = True
            with self.assertRaises(MetalFuzzGuardError, msg=f"expected failure when {req_mod} flagged"):
                assert_rtl_mutation_floor(bad_flagged)

        bad_no_dict = copy.deepcopy(base)
        del bad_no_dict["rtl_mutation"]["yosys_self_equiv_modules"]
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_no_dict)

    def test_self_check_includes_pp_mac61_unit_and_pp_pmp_entry_in_rendered_runner(self) -> None:
        self.assertIn("pp_mac61_unit", REQUIRED_YOSYS_SELF_CHECK_MODULES)
        self.assertIn("pp_pmp_entry", REQUIRED_YOSYS_SELF_CHECK_MODULES)
        self.assertIn("pp_pmp_entry", REQUIRED_YOSYS_SYNTH_EQUIV_MODULES)
        py_src = render_rtl_fault_runner_py()
        self.assertIn('"-I"', py_src)
        self.assertIn("run_sat_witness_checks", py_src)
        self.assertIn('"pp_mac61_seq"', py_src)

        runner: dict[str, object] = {"__name__": "rendered_runner_self_check"}
        exec(compile(py_src, "rendered_runner_self_check", "exec"), runner)
        self.assertIn("pp_mac61_unit", runner["SELF_CHECK_MODULES"])
        self.assertIn("pp_pmp_entry", runner["SELF_CHECK_MODULES"])
        self.assertIn("pp_pmp_entry", runner["SYNTH_EQUIV_MODULES"])

        def fake_run_cmd(cmd: list[str], timeout: int = 60) -> tuple[int, str, float]:
            if len(cmd) >= 2 and cmd[0] == "yosys" and "stat -json" in cmd[-1]:
                # Write minimal stat JSON to the tee target path
                m_out = cmd[-1].split("-o ", 1)[1].split(" stat", 1)[0]
                Path(m_out).write_text(json.dumps({"design": {"num_cells": 10, "num_wires": 10}}), encoding="utf-8")
                return 0, "", 1.0
            return 0, "Equivalence successfully proven!", 1.0

        runner["run_cmd"] = fake_run_cmd
        base_res = runner["run_yosys_baseline"](Path("physproof_soc.v"))
        self.assertTrue(base_res["ok"])
        self.assertTrue(base_res["self_equiv_ok"])
        self.assertTrue(base_res["synth_equiv_ok"])
        self.assertTrue(base_res["self_equiv_modules"]["pp_mac61_unit"]["proved_equiv"])
        self.assertTrue(base_res["self_equiv_modules"]["pp_pmp_entry"]["proved_equiv"])
        self.assertTrue(base_res["synth_equiv_modules"]["pp_pmp_entry"]["proved_equiv"])

        # Negative control: if unchanged pp_mac61_unit fails Yosys self-check, baseline must fail closed
        def fake_fail_mac61(cmd: list[str], timeout: int = 60) -> tuple[int, str, float]:
            if len(cmd) >= 2 and cmd[0] == "yosys" and "stat -json" in cmd[-1]:
                m_out = cmd[-1].split("-o ", 1)[1].split(" stat", 1)[0]
                Path(m_out).write_text(json.dumps({"design": {"num_cells": 10, "num_wires": 10}}), encoding="utf-8")
                return 0, "", 1.0
            if "pp_mac61_unit" in cmd[-1] and "equiv_make" in cmd[-1]:
                return 1, "Found 1 unproven", 1.0
            return 0, "Equivalence successfully proven!", 1.0

        runner["run_cmd"] = fake_fail_mac61
        fail_res = runner["run_yosys_baseline"](Path("physproof_soc.v"))
        self.assertFalse(fail_res["ok"])
        self.assertFalse(fail_res["self_equiv_ok"])
        self.assertFalse(fail_res["self_equiv_modules"]["pp_mac61_unit"]["proved_equiv"])

    def test_pple_v1_encoding_and_full_receipt_validation_pass(self) -> None:
        receipt, pple_raw = assemble_verified_receipt(
            run_result=_sample_valid_run_result(),
            provenance=_sample_provenance(),
        )
        self.assertEqual(receipt["schema"], SCHEMA_METAL_FUZZ_RECEIPT)
        self.assertEqual(receipt["trust_tier"], REQUIRED_CLASS_C_TRUST_TIER)
        pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_raw)
        self.assertTrue(pple_ok, msg=str(pple_errs))
        ok, errs = validate_metal_fuzz_receipt(receipt)
        self.assertTrue(ok, msg=str(errs))

        # Direct helper round-trip matches digest
        raw2, sha2, _tip2 = build_pple_v1_artifact_for_receipt(receipt)
        ok2, errs2 = validate_pple_v1_index_bytes(raw2)
        self.assertTrue(ok2, msg=str(errs2))
        self.assertEqual(len(sha2), 64)

    def test_full_receipt_validation_blocks_pii_orphan_vms_and_kernel_authority(self) -> None:
        base = _sample_valid_receipt()

        # PII / local home path leak (assembled dynamically so test source itself stays zero-PII)
        pii_rec = copy.deepcopy(base)
        pii_rec["compute"]["cpu_model"] = "build from " + "/" + "home" + "/alice/secret"
        ok, errs = validate_metal_fuzz_receipt(pii_rec)
        self.assertFalse(ok)
        self.assertTrue(any("zero-PII" in e for e in errs))

        # Orphan VM left running
        orphan_rec = copy.deepcopy(base)
        orphan_rec["teardown"]["running_vms_post_teardown"] = 1
        orphan_rec["teardown"]["verified_zero_orphan_vms"] = False
        ok2, errs2 = validate_metal_fuzz_receipt(orphan_rec)
        self.assertFalse(ok2)
        self.assertTrue(any("orphan" in e or "running_vms" in e for e in errs2))

        # Non-zero kernel authority
        kern_rec = copy.deepcopy(base)
        kern_rec["kernel_authority"] = 1
        ok3, errs3 = validate_metal_fuzz_receipt(kern_rec)
        self.assertFalse(ok3)
        self.assertTrue(any("kernel_authority" in e for e in errs3))

        # Blank first_unjustified_step
        fus_rec = copy.deepcopy(base)
        fus_rec["first_unjustified_step"] = "none"
        ok4, errs4 = validate_metal_fuzz_receipt(fus_rec)
        self.assertFalse(ok4)
        self.assertTrue(any("first_unjustified_step" in e for e in errs4))

    def test_rtl_mutant_catalog_and_rendered_drivers_zero_pii(self) -> None:
        self.assertGreaterEqual(len(RTL_MUTATION_SPECS), MIN_RTL_MUTANTS)
        self.assertGreaterEqual(MIN_FORGED_LRAT_CONTROLS, 4)
        ids = [m.mutant_id for m in RTL_MUTATION_SPECS]
        self.assertEqual(len(ids), len(set(ids)), "RTL mutant IDs must be unique")
        subsystems = {m.subsystem for m in RTL_MUTATION_SPECS}
        for req_sub in (
            "vault_gate",
            "pmp_lock",
            "ct_mul_ctrl",
            "custom0_dec",
            "mac61_alu",
            "landauer_csr",
            "pmp_firewall",
            "tt_wrapper",
        ):
            self.assertIn(req_sub, subsystems)

        rust_src = render_metal_smt_fuzz_driver_rs()
        py_src = render_rtl_fault_runner_py()
        self.assertEqual(find_pii_or_local_paths(rust_src), [])
        self.assertEqual(find_pii_or_local_paths(py_src), [])
        self.assertIn("verify_lrat_with_scratch", rust_src)
        self.assertIn("verify_lrat_binary_with_scratch", rust_src)
        self.assertIn("equiv_status -assert", py_src)

        # Synthetic anchor verification catches missing anchor fail-closed
        errs = verify_rtl_anchors_against_source("module empty; endmodule\n")
        self.assertEqual(len(errs), len(RTL_MUTATION_SPECS))

    def test_cli_verified_credits_default_fails_closed_at_zero(self) -> None:
        import os
        from unittest import mock
        from campaigns.metal_smt_silicon_fuzz import main as fuzz_main

        env_clean = {k: v for k, v in os.environ.items() if k != "PHYSPROOF_GCP_U3_CREDITS_USD"}
        with mock.patch.dict(os.environ, env_clean, clear=True):
            with self.assertRaises(MetalFuzzGuardError):
                fuzz_main(["--execute"])

    def test_yosys_check_non_equiv_rejects_timeout_and_crash_in_rendered_runner(self) -> None:
        py_src = render_rtl_fault_runner_py()
        self.assertNotIn('or (killed and spec["module_name"] == "pp_mac61_unit")', py_src)

        runner: dict[str, object] = {"__name__": "rendered_runner"}
        exec(compile(py_src, "rendered_runner", "exec"), runner)
        unproven = "Found 3 $equiv cells in equiv:\n  Of those cells 2 are proven and 1 are unproven."
        for case, rc, out, counted in (
            ("unproven cell", 1, unproven, True),
            ("assert failed", 1, "ERROR: Equivalence check failed!", True),
            ("timeout", 124, "TIMEOUT: " + unproven, False),
            ("crash", -11, "Segmentation fault", False),
            ("syntax error", 1, "ERROR: syntax error, unexpected TOK_ID", False),
            ("proved equal", 0, "Equivalence successfully proven!", False),
        ):
            with self.subTest(case):
                runner["run_cmd"] = lambda cmd, timeout=60: (rc, out, 1.0)
                res = runner["yosys_check_equiv_not_proven"](Path("gold.v"), Path("mutant.v"), "pp_popcount8")
                self.assertIs(res["equiv_not_proven"], counted, res)

    def test_colab_u3_fallback_uses_valid_cli_and_keeps_siblings(self) -> None:
        import tempfile
        from pathlib import Path
        from campaigns import metal_smt_silicon_fuzz as m
        from tests.fake_colab import FakeColab

        cloud = FakeColab()
        cloud.named["u3"]["exp-lane2-crypto-u3"] = "m-s-sibling"
        cloud.unavailable = lambda slot, args: True
        with tempfile.TemporaryDirectory() as td, cloud.installed():
            tar_p = Path(td) / "dummy.tar.gz"
            tar_p.write_bytes(b"tar")
            with self.assertRaises(RuntimeError):
                m.run_colab_u3_fallback_campaign(tarball_path=tar_p, queries=1_000_000)

        self.assertEqual([a[:2] for _, a in cloud.started()], [["new", "-s"]])
        self.assertEqual(cloud.running(), ["u3:exp-lane2-crypto-u3"])

    def test_colab_only_accepts_u2_zero_gcp(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock
        from campaigns import metal_smt_silicon_fuzz as m
        from tests.fake_colab import FakeColab

        # --colab-only dry-run requires zero GCP credits and never invokes gcloud
        with mock.patch.object(m, "run_gcp_spot_campaign", side_effect=AssertionError("gcp called")):
            rc = m.main(["--colab-only", "--colab-slot", "u2", "--system-repo", "/nonexistent_for_dry"])
            self.assertEqual(rc, 2)

        # --colab-only --colab-slot u2 --execute runs strictly on u2 and tears down cleanly
        cloud = FakeColab()
        cloud.on_exec = lambda slot, args, stdin: (0, "LANE3_REMOTE_ALL_DONE")
        cloud.on_transfer = lambda slot, args: (Path(args[-1]).write_text("{}"), None) and (0, "") if args[0] == "download" else (0, "")
        with tempfile.TemporaryDirectory() as td, cloud.installed():
            tar_p = Path(td) / "dummy.tar.gz"
            tar_p.write_bytes(b"tar")
            res = m.run_colab_campaign(tarball_path=tar_p, slot="u2", session_name="exp-eng-c3a-u2", queries=1_000_000)
        self.assertEqual(res["compute_pool"], "U2")
        self.assertEqual(res["teardown"]["session_name"], "exp-eng-c3a-u2")
        self.assertEqual(res["platform"], "colab_u2_cpu_highram")
        self.assertEqual(res["estimated_credit_usd"], 0.0)
        self.assertEqual(cloud.running(), [])
        self.assertEqual(cloud.started()[0][0], "u2")

    def test_colab_only_rejects_invalid_slot(self) -> None:
        import tempfile
        from pathlib import Path
        from campaigns import metal_smt_silicon_fuzz as m

        with tempfile.TemporaryDirectory() as td:
            tar_p = Path(td) / "dummy.tar.gz"
            tar_p.write_bytes(b"tar")
            with self.assertRaises(MetalFuzzGuardError):
                m.run_colab_campaign(tarball_path=tar_p, slot="u9", queries=1_000_000)


if __name__ == "__main__":
    unittest.main()
