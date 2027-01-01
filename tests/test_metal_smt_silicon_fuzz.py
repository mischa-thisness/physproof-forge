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
    YOSYS_BLACKBOXES,
    YOSYS_VERDICT_ERROR,
    YOSYS_VERDICT_PROVED_EQUIV,
    YOSYS_VERDICT_UNDECIDED,
    YOSYS_VERDICT_UNPROVEN,
    MetalFuzzGuardError,
    assert_execute_flag_gate,
    assert_forged_lrat_mutants_killed,
    assert_gcp_credit_and_spot_guard,
    assert_rtl_mutation_floor,
    assert_yosys_verdicts_honest,
    assert_zero_soundness_disagreements,
    assemble_verified_receipt,
    build_pple_v1_artifact_for_receipt,
    build_yosys_equiv_script,
    classify_rtl_fault_outcome,
    classify_yosys_equiv_result,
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

    def test_tt_um_physproof_guard_uses_no_blackbox_async2sync_recipe(self) -> None:
        self.assertEqual(YOSYS_BLACKBOXES["tt_um_physproof_guard"], ())
        self.assertEqual(YOSYS_BLACKBOXES["pp_landauer_counter"], ("pp_popcount8",))
        self.assertEqual(YOSYS_BLACKBOXES["pp_pmp_firewall"], ("pp_pmp_entry",))
        self.assertEqual(YOSYS_BLACKBOXES["pp_pmp_firewall8"], ("pp_pmp_entry",))

        script = build_yosys_equiv_script(Path("gold.v"), Path("gate.v"), "tt_um_physproof_guard")
        self.assertNotIn("blackbox ", script)
        self.assertEqual(script.count("proc; flatten; opt; async2sync; opt; "), 2)
        self.assertIn(
            "equiv_make gold gate equiv; prep -top equiv; equiv_struct; "
            "equiv_simple -undef; equiv_induct -undef -seq 4; equiv_status -assert",
            script,
        )

        # Other 10 modules must keep their existing recipes untouched (no async2sync / equiv_induct)
        for mod in REQUIRED_YOSYS_SELF_CHECK_MODULES:
            if mod == "tt_um_physproof_guard":
                continue
            other = build_yosys_equiv_script(Path("gold.v"), Path("gate.v"), mod)
            self.assertNotIn("async2sync", other, msg=mod)
            self.assertNotIn("equiv_induct", other, msg=mod)
            self.assertIn("equiv_struct; equiv_simple -undef; equiv_status -assert", other, msg=mod)

        # Rendered runner executes the exact same recipe for tt_um_physproof_guard
        py_src = render_rtl_fault_runner_py()
        runner: dict[str, object] = {"__name__": "rendered_runner_tt_recipe"}
        exec(compile(py_src, "rendered_runner_tt_recipe", "exec"), runner)
        self.assertEqual(runner["BLACKBOXES"]["tt_um_physproof_guard"], [])
        captured: list[list[str]] = []

        def fake_run(cmd: list[str], timeout: int = 60) -> tuple[int, str, float]:
            captured.append(cmd)
            return 0, "Found 145 $equiv cells in equiv:\n  Of those cells 145 are proven and 0 are unproven.\nEquivalence successfully proven!", 10.0

        runner["run_cmd"] = fake_run
        res = runner["yosys_check_equiv_not_proven"](Path("gold.v"), Path("gate.v"), "tt_um_physproof_guard")
        self.assertTrue(res["proved_equiv"])
        self.assertFalse(res["equiv_not_proven"])
        self.assertEqual(res["yosys_verdict"], YOSYS_VERDICT_PROVED_EQUIV)
        self.assertEqual(res["proven_cells"], 145)
        self.assertEqual(res["unproven_cells"], 0)
        self.assertEqual(len(captured), 1)
        rendered_ys = captured[0][-1]
        self.assertEqual(rendered_ys, script)

    def test_self_check_skip_fails_closed(self) -> None:
        base = _sample_valid_receipt()

        # Explicit top-level self-check skip flag must fail closed
        bad_skip_top = copy.deepcopy(base)
        bad_skip_top["rtl_mutation"]["yosys_self_equiv_skipped"] = True
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_skip_top)

        # Explicit top-level yosys_self_equiv_ok=False must fail closed
        bad_ok_false = copy.deepcopy(base)
        bad_ok_false["rtl_mutation"]["yosys_self_equiv_ok"] = False
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_ok_false)

        # Skipping or failing tt_um_physproof_guard self-check must fail closed
        bad_skip_mod = copy.deepcopy(base)
        bad_skip_mod["rtl_mutation"]["yosys_self_equiv_modules"]["tt_um_physproof_guard"]["skipped"] = True
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_skip_mod)

        bad_verdict_mod = copy.deepcopy(base)
        bad_verdict_mod["rtl_mutation"]["yosys_self_equiv_modules"]["tt_um_physproof_guard"]["yosys_verdict"] = YOSYS_VERDICT_UNPROVEN
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_verdict_mod)

        bad_omit_mod = copy.deepcopy(base)
        del bad_omit_mod["rtl_mutation"]["yosys_self_equiv_modules"]["tt_um_physproof_guard"]
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_omit_mod)

    def _sample_receipt_with_per_mutant_rows(self, *, timeout_count: int = 0) -> dict:
        base = _sample_valid_receipt()
        tested = base["rtl_mutation"]["mutants_tested"]
        killed = base["rtl_mutation"]["killed"]
        rows = []
        for idx in range(tested):
            is_sim_killed = idx < killed
            is_timeout = idx < timeout_count
            rows.append(
                {
                    "mutant_id": f"m_{idx:02d}",
                    "killed": is_sim_killed,
                    "sim_killed": is_sim_killed,
                    "solver_counterexample": False,
                    "caught_source": "iverilog_tb" if is_sim_killed else "none",
                    "yosys_verdict": YOSYS_VERDICT_UNDECIDED if is_timeout else YOSYS_VERDICT_UNPROVEN,
                    "yosys_equiv_not_proven": not is_timeout,
                    "yosys_rc": 124 if is_timeout else 1,
                }
            )
        base["rtl_mutation"]["yosys_equiv_not_proven"] = tested - timeout_count
        base["rtl_mutation"]["yosys_undecided"] = timeout_count
        base["rtl_mutation"]["yosys_unproven_counted_as_caught"] = False
        base["rtl_mutation"]["yosys_self_equiv_skipped"] = False
        base["rtl_mutation"]["results"] = rows
        return base

    def test_yosys_verdicts_honest_passes_valid_rows(self) -> None:
        # All faults unproven: passes both row honesty validator and strict campaign floor
        clean = self._sample_receipt_with_per_mutant_rows(timeout_count=0)
        assert_yosys_verdicts_honest(clean["rtl_mutation"])
        assert_rtl_mutation_floor(clean, min_kill_rate=0.90)

        # Honest timeout row ('undecided'): accepted by honesty validator, REFUSED by strict floor
        with_timeout = self._sample_receipt_with_per_mutant_rows(timeout_count=1)
        assert_yosys_verdicts_honest(with_timeout["rtl_mutation"])
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(with_timeout, min_kill_rate=0.90)

        # All rows timed out ('undecided'): accepted by honesty validator, REFUSED by strict floor
        all_timeouts = self._sample_receipt_with_per_mutant_rows(
            timeout_count=clean["rtl_mutation"]["mutants_tested"]
        )
        assert_yosys_verdicts_honest(all_timeouts["rtl_mutation"])
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(all_timeouts, min_kill_rate=0.90)

        # Pure classifier unit checks (positive contract)
        unp = classify_yosys_equiv_result(
            1, "Found 145 $equiv cells in equiv:\n  Of those cells 2 are proven and 143 are unproven.\nERROR: Found 143 unproven"
        )
        self.assertEqual(unp["yosys_verdict"], YOSYS_VERDICT_UNPROVEN)
        self.assertTrue(unp["equiv_not_proven"])
        self.assertFalse(unp["caught_by_yosys_alone"])
        self.assertEqual(unp["proven_cells"], 2)
        self.assertEqual(unp["unproven_cells"], 143)

        to = classify_yosys_equiv_result(124, "TIMEOUT: exceeded 120s")
        self.assertEqual(to["yosys_verdict"], YOSYS_VERDICT_UNDECIDED)
        self.assertTrue(to["undecided"])
        self.assertFalse(to["equiv_not_proven"])
        self.assertFalse(to["caught_by_yosys_alone"])

        out_unp_no_ce = classify_rtl_fault_outcome(yosys_verdict=YOSYS_VERDICT_UNPROVEN, sim_counterexample=False)
        self.assertFalse(out_unp_no_ce["caught"])
        self.assertEqual(out_unp_no_ce["outcome"], "unproven_no_counterexample")

        out_to_no_ce = classify_rtl_fault_outcome(yosys_verdict=YOSYS_VERDICT_UNDECIDED, sim_counterexample=False)
        self.assertFalse(out_to_no_ce["caught"])
        self.assertEqual(out_to_no_ce["outcome"], "undecided")

        out_sim = classify_rtl_fault_outcome(yosys_verdict=YOSYS_VERDICT_UNDECIDED, sim_counterexample=True)
        self.assertTrue(out_sim["caught"])
        self.assertEqual(out_sim["outcome"], "caught_counterexample")

        out_solver = classify_rtl_fault_outcome(
            yosys_verdict=YOSYS_VERDICT_UNPROVEN, sim_counterexample=False, solver_counterexample=True
        )
        self.assertTrue(out_solver["caught"])
        self.assertEqual(out_solver["outcome"], "caught_counterexample")

    def test_yosys_undecided_rejected_by_rtl_mutation_floor(self) -> None:
        # Single timeout row must not count toward strict unproven floor
        one_to = self._sample_receipt_with_per_mutant_rows(timeout_count=1)
        assert_yosys_verdicts_honest(one_to["rtl_mutation"])
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(one_to, min_kill_rate=0.90)

        # Every equivalence check timed out must be refused by strict floor
        tested = one_to["rtl_mutation"]["mutants_tested"]
        all_to = self._sample_receipt_with_per_mutant_rows(timeout_count=tested)
        assert_yosys_verdicts_honest(all_to["rtl_mutation"])
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(all_to, min_kill_rate=0.90)

        # Summary-only receipts (without per-mutant rows) with undecided timeouts must also be refused
        summary_one = _sample_valid_receipt()
        summary_one["rtl_mutation"]["yosys_equiv_not_proven"] = tested - 1
        summary_one["rtl_mutation"]["yosys_undecided"] = 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(summary_one, min_kill_rate=0.90)

        summary_all = _sample_valid_receipt()
        summary_all["rtl_mutation"]["yosys_equiv_not_proven"] = 0
        summary_all["rtl_mutation"]["yosys_undecided"] = tested
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(summary_all, min_kill_rate=0.90)

        # Inconsistent negative or over-counted yosys_undecided must be refused
        bad_neg = _sample_valid_receipt()
        bad_neg["rtl_mutation"]["yosys_undecided"] = -1
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_neg, min_kill_rate=0.90)

        bad_over = _sample_valid_receipt()
        bad_over["rtl_mutation"]["yosys_undecided"] = 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_over, min_kill_rate=0.90)

    def test_yosys_unproven_as_caught_fails_closed(self) -> None:
        base = self._sample_receipt_with_per_mutant_rows(timeout_count=0)

        # Marking a mutant killed with sim_killed=False and no solver counterexample must fail closed
        bad_no_ce = copy.deepcopy(base)
        bad_no_ce["rtl_mutation"]["results"][1]["killed"] = True
        bad_no_ce["rtl_mutation"]["results"][1]["sim_killed"] = False
        bad_no_ce["rtl_mutation"]["results"][1]["solver_counterexample"] = False
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_no_ce)

        # Explicitly attributing a catch to yosys_unproven must fail closed
        bad_src = copy.deepcopy(base)
        bad_src["rtl_mutation"]["results"][1]["caught_source"] = "yosys_unproven"
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_src)

        # Top-level yosys_unproven_counted_as_caught flag must fail closed
        bad_flag = copy.deepcopy(base)
        bad_flag["rtl_mutation"]["yosys_unproven_counted_as_caught"] = True
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_flag)

        # Dropped mutant row must fail closed
        bad_drop = copy.deepcopy(base)
        bad_drop["rtl_mutation"]["results"].pop()
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_drop)

    def test_yosys_timeout_classified_undecided_fails_closed(self) -> None:
        base_to = self._sample_receipt_with_per_mutant_rows(timeout_count=1)
        base_clean = self._sample_receipt_with_per_mutant_rows(timeout_count=0)

        # Timeout row mislabeled as yosys_equiv_not_proven=True must fail closed in row-level validator
        bad_to_unp = copy.deepcopy(base_to)
        bad_to_unp["rtl_mutation"]["results"][0]["yosys_equiv_not_proven"] = True
        bad_to_unp["rtl_mutation"]["yosys_equiv_not_proven"] += 1
        bad_to_unp["rtl_mutation"]["yosys_undecided"] -= 1
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_to_unp)

        # Timeout (rc=124) disguised as unproven to sneak past strict floor must fail closed
        bad_to_sneak = copy.deepcopy(base_to)
        bad_to_sneak["rtl_mutation"]["results"][0]["yosys_verdict"] = YOSYS_VERDICT_UNPROVEN
        bad_to_sneak["rtl_mutation"]["results"][0]["yosys_equiv_not_proven"] = True
        bad_to_sneak["rtl_mutation"]["yosys_equiv_not_proven"] = bad_to_sneak["rtl_mutation"]["mutants_tested"]
        del bad_to_sneak["rtl_mutation"]["yosys_undecided"]
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_to_sneak)

        # Timeout row mislabeled with yosys_verdict='unproven' must fail closed in honesty validator
        bad_to_verdict = copy.deepcopy(base_to)
        bad_to_verdict["rtl_mutation"]["results"][0]["yosys_verdict"] = YOSYS_VERDICT_UNPROVEN
        with self.assertRaises(MetalFuzzGuardError):
            assert_yosys_verdicts_honest(bad_to_verdict["rtl_mutation"])

        # Error row mislabeled as yosys_equiv_not_proven=True must fail closed
        bad_err_unp = copy.deepcopy(base_clean)
        bad_err_unp["rtl_mutation"]["results"][1]["yosys_verdict"] = YOSYS_VERDICT_ERROR
        bad_err_unp["rtl_mutation"]["results"][1]["yosys_equiv_not_proven"] = True
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_err_unp)

        # Planted fault classified proved_equiv must fail closed
        bad_pe = copy.deepcopy(base_clean)
        bad_pe["rtl_mutation"]["results"][2]["yosys_verdict"] = YOSYS_VERDICT_PROVED_EQUIV
        with self.assertRaises(MetalFuzzGuardError):
            assert_rtl_mutation_floor(bad_pe)

        # Rendered runner classifies rc=124 as 'undecided', NOT 'unproven'
        py_src = render_rtl_fault_runner_py()
        runner: dict[str, object] = {"__name__": "rendered_runner_timeout"}
        exec(compile(py_src, "rendered_runner_timeout", "exec"), runner)
        runner["run_cmd"] = lambda cmd, timeout=60: (124, "TIMEOUT: 120s", 120000.0)
        res = runner["yosys_check_equiv_not_proven"](Path("g.v"), Path("m.v"), "pp_mac61_unit")
        self.assertEqual(res["yosys_verdict"], YOSYS_VERDICT_UNDECIDED)
        self.assertTrue(res["undecided"])
        self.assertFalse(res["equiv_not_proven"])
        self.assertFalse(res["caught_by_yosys_alone"])
        self.assertEqual(classify_yosys_equiv_result(1, "ERROR: syntax error")["yosys_verdict"], YOSYS_VERDICT_ERROR)


if __name__ == "__main__":
    unittest.main()
