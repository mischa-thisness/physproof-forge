"""Unit tests, positive controls, and negative guard tests for campaigns/extra_assumptions.py."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import tempfile
import unittest

from campaigns.extra_assumptions import (
    CASSINI_PPN_GAMMA_UNC,
    EPISTEMIC_STATUS,
    PREREG_COMMIT_SHA,
    PREREG_PLAN_PATH,
    CandidateRecord,
    CitationRef,
    DualFormulaCheck,
    ExtraAssumptionsGuardError,
    build_master_table_payload,
    compute_independent_recomputations,
    run_synthetic_controls,
    validate_candidate_record,
    validate_dual_formula_check,
    validate_master_payload,
    write_master_table_json,
)
from guards.pple_receipt import assert_zero_pii


def _make_valid_passing_record() -> CandidateRecord:
    return CandidateRecord(
        candidate_id="CTRL-PASS",
        tier="scout",
        name="Synthetic valid passing control",
        assumption_short="One synthetic parameter-free information assumption",
        information_reading="Control entry checking acceptance of a fully compliant record.",
        extra_assumptions=("Single synthetic information assumption",),
        has_free_constant=False,
        changed_equation_and_lean="Synthetic control equation",
        predicted_number_summary="1.0 synthetic unit",
        measured_data_summary="Synthetic sensitivity 0.1 unit; unexcluded",
        exclusion_status="not_excluded",
        measured_bound_value=None,
        measured_bound_unit=None,
        q1_follows=True,
        q2_differs=True,
        q3_has_number=True,
        q4_can_fail=True,
        q5_has_not_failed=True,
        verdict="passes",
        citations=(CitationRef("arXiv:2404.07524", "Sec. II.B, Eq. (3), p. 2"),),
        caveats="Pure synthetic positive control.",
        stage_note="Positive control.",
    )


class TestExtraAssumptionsPositiveControls(unittest.TestCase):
    """Pure positive controls (no embedded negative assertions) for guard mutation testing."""

    def test_valid_master_table_and_recomputations_pass(self) -> None:
        payload = build_master_table_payload(include_negative_controls=False)
        validate_master_payload(payload)
        self.assertEqual(payload["epistemic_status"], EPISTEMIC_STATUS)
        self.assertEqual(payload["kernel_authority"], 0)
        self.assertEqual(payload["preregistration_plan_path"], PREREG_PLAN_PATH)
        self.assertEqual(payload["preregistration_commit_sha"], PREREG_COMMIT_SHA)
        counts = payload["summary_counts"]
        self.assertEqual(counts["core_candidates"], 5)
        self.assertEqual(counts["scout_candidates"], 3)
        self.assertEqual(counts["dead_or_out_of_reach_rows"], 5)
        self.assertEqual(counts["scout_one_line_drops"], 12)
        self.assertEqual(counts["passing_all_five_count"], 0)
        self.assertEqual(counts["dual_formula_checks_passed"], 24)
        self.assertLess(counts["max_dual_formula_rel_diff"], 1.0e-12)
        self.assertEqual(payload["stage"], "stage_2_final_round7_with_assume4b_hold")
        self.assertIn("PENDING CLAUDE RECOMPUTATION", payload["pending_upstream_recomputations"]["ASSUME-4b"])
        self.assertNotIn("ASSUME-4b", payload["integrated_upstream_artifacts"])
        for upstream in ("ASSUME-1", "ASSUME-2a", "ASSUME-3a", "ASSUME-4a", "ASSUME-5", "ASSUME-7"):
            self.assertIn(upstream, payload["integrated_upstream_artifacts"])

    def test_valid_passing_and_excluded_records_accepted(self) -> None:
        passing = _make_valid_passing_record()
        validate_candidate_record(passing)

        excluded = replace(
            passing,
            candidate_id="CTRL-EXCL",
            exclusion_status="excluded",
            measured_bound_value=2.5,
            measured_bound_unit="exceedance_factor",
            q5_has_not_failed=False,
            verdict="fails at question 5 because synthetic measured bound 2.5 excludes it.",
        )
        validate_candidate_record(excluded)

    def test_recomputations_match_published_benchmarks_and_lean_intervals(self) -> None:
        checks, sens = compute_independent_recomputations()
        by_id = {c.check_id: c for c in checks}

        # Candidate A: GQuEST 5 m peak ASD matches GeontropicInterferometry.lean [2.85e-22, 2.95e-22]
        gquest_asd = by_id["cand_a_gquest_5m_peak_asd_printed_lp"].value_a
        self.assertGreater(gquest_asd, 2.85e-22)
        self.assertLess(gquest_asd, 2.95e-22)

        # Candidate A: QUEST 2025 PSD ratio inside proved band (75000, 82000)
        quest_ratio = by_id["cand_a_quest_2025_psd_ratio"].value_a
        self.assertGreater(quest_ratio, 75_000.0)
        self.assertLess(quest_ratio, 82_000.0)

        # Candidate B: Majorana 95% CL & XENONnT SR0 95% CL wrong-sign shares
        cb = sens["cand_b_csl_shares_and_sensitivity"]
        self.assertLess(cb["majorana_95cl_share_vs_assume3b_signed"], 0.0)
        self.assertAlmostEqual(abs(cb["majorana_95cl_share_vs_assume3b_signed"]), 0.0394039, places=5)
        self.assertLess(cb["xenonnt_95cl_share_vs_assume3b_signed"], 0.0)
        self.assertLess(abs(cb["xenonnt_95cl_share_vs_assume3b_signed"]), 3.5e-4)

        # Candidate C: Eot-Wash 2020 at |alpha|=1/3 -> |a_2| < 9.72e-10 m^2, m_0 > 3.65 meV,
        # plus ASSUME-7 Lee 2020 Supp. Mat. p. 7 discrete grid rows (56 um & 63 um) & separator alpha=1e-9 m^2
        self.assertAlmostEqual(by_id["cand_c_eotwash_a2_at_one_third"].value_a, 9.72e-10, delta=1.0e-12)
        self.assertAlmostEqual(by_id["cand_c_eotwash_scalaron_mass_mev"].value_a, 3.6542, places=3)
        self.assertAlmostEqual(
            by_id["cand_c_lee2020_supp_56um_twosided_alpha"].value_a, 3136.0 / 3.0e12, delta=1.0e-18
        )
        self.assertAlmostEqual(by_id["cand_c_lee2020_supp_63um_pos_alpha"].value_a, 1.323e-9, delta=1.0e-18)
        sep_lam = by_id["cand_c_assume7_separator_alpha_1e9_range"].value_a
        self.assertGreater(sep_lam, 38.6e-6)
        self.assertLess(sep_lam, 56.0e-6)

        # Candidate E: Single-point smearing floor ~58.4 m (Planck 2018) & 58.27 m inside ASSUME-5 (58, 59) m,
        # old 2/3 scale inside (671000, 672000) m, non-analytic transfer quarantined
        self.assertGreater(by_id["cand_e_single_point_smearing_alpha_3_5"].value_a, 55.0)
        self.assertLess(by_id["cand_e_single_point_smearing_alpha_3_5"].value_a, 62.0)
        self.assertGreater(by_id["cand_e_assume5_hardcoded_smearing_3_5"].value_a, 58.0)
        self.assertLess(by_id["cand_e_assume5_hardcoded_smearing_3_5"].value_a, 59.0)
        self.assertGreater(by_id["cand_e_assume5_hardcoded_smearing_2_3"].value_a, 671_000.0)
        self.assertLess(by_id["cand_e_assume5_hardcoded_smearing_2_3"].value_a, 672_000.0)
        self.assertFalse(sens["cand_e_smearing_sensitivity"]["non_analytic_transfer_valid"])

        # Candidate F3: Osmium heating floor ~0.63 mHz and required Q ~ 2.08e10
        self.assertAlmostEqual(by_id["cand_f3_osmium_heating_floor_hz"].value_a * 1.0e3, 0.6285, places=3)
        self.assertGreater(by_id["cand_f3_osmium_required_q_factor"].value_a, 2.0e10)
        self.assertLess(by_id["cand_f3_osmium_required_q_factor"].value_a, 2.2e10)

        # Dead D2: 1 M_sun BH log-area shift ~9.53e-78 (< 1e-70 < Cassini 2.3e-5)
        log_shift = by_id["dead_d2_log_area_1msun_shift"].value_a
        self.assertLess(log_shift, 1.0e-76)
        self.assertGreater(log_shift, 1.0e-78)
        self.assertLess(log_shift, CASSINI_PPN_GAMMA_UNC)

    def test_deterministic_json_write_and_zero_pii(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "out1.json"
            p2 = Path(td) / "out2.json"
            _, h1 = write_master_table_json(p1)
            _, h2 = write_master_table_json(p2)
            self.assertEqual(h1, h2)
            raw_text = p1.read_text(encoding="utf-8")
            assert_zero_pii(raw_text)
            parsed = json.loads(raw_text)
            validate_master_payload(parsed)


class TestExtraAssumptionsFailClosedGuards(unittest.TestCase):
    """Negative unit tests targeting each fail-closed guard and GuardMutant."""

    def test_rejects_passes_when_any_q_flag_false(self) -> None:
        base = _make_valid_passing_record()
        for field_name in ("q1_follows", "q2_differs", "q3_has_number", "q4_can_fail", "q5_has_not_failed"):
            bad = replace(base, **{field_name: False}, verdict="passes")
            with self.subTest(field=field_name):
                with self.assertRaises(ExtraAssumptionsGuardError):
                    validate_candidate_record(bad)

        bad_mismatch = replace(
            base,
            q4_can_fail=True,
            verdict="fails at question 4 because mismatched question number.",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_mismatch)

    def test_rejects_q1_true_with_more_than_one_extra_assumption(self) -> None:
        bad = replace(
            _make_valid_passing_record(),
            extra_assumptions=("Assumption 1", "Assumption 2"),
            q1_follows=True,
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad)

    def test_rejects_free_constant_with_q3_true_or_passes(self) -> None:
        bad_q3 = replace(
            _make_valid_passing_record(),
            has_free_constant=True,
            q3_has_number=True,
            q4_can_fail=False,
            verdict="fails at question 4 because unreachable.",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_q3)

        bad_pass = replace(
            _make_valid_passing_record(),
            has_free_constant=True,
            q3_has_number=True,
            verdict="passes",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_pass)

    def test_rejects_missing_or_malformed_citations(self) -> None:
        bad_empty = replace(_make_valid_passing_record(), citations=())
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_empty)

        bad_no_page = replace(
            _make_valid_passing_record(),
            citations=(CitationRef("arXiv:2404.07524", ""),),
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_no_page)

        bad_id = replace(
            _make_valid_passing_record(),
            citations=(CitationRef("unverified-memory-ref", "p. 1"),),
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_id)

    def test_rejects_missing_preregistration_plan_link(self) -> None:
        payload = build_master_table_payload(include_negative_controls=False)
        bad_path = dict(payload)
        bad_path["preregistration_plan_path"] = ""
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_path)

        bad_sha = dict(payload)
        bad_sha["preregistration_commit_sha"] = "abc"
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_sha)

    def test_rejects_non_computed_epistemic_status_or_nonzero_kernel_authority(self) -> None:
        payload = build_master_table_payload(include_negative_controls=False)
        bad_status = dict(payload)
        bad_status["epistemic_status"] = "proved"
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_status)

        bad_auth = dict(payload)
        bad_auth["kernel_authority"] = 1
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_auth)

    def test_rejects_proved_word_in_computed_verdict(self) -> None:
        bad = replace(
            _make_valid_passing_record(),
            q4_can_fail=False,
            verdict="fails at question 4 because proved impossible by computation.",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad)

    def test_rejects_excluded_without_numeric_measured_bound(self) -> None:
        bad_none = replace(
            _make_valid_passing_record(),
            exclusion_status="excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q5_has_not_failed=False,
            verdict="fails at question 5 because excluded qualitatively.",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_none)

        bad_unit = replace(
            bad_none,
            measured_bound_value=1.0,
            measured_bound_unit="",
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_candidate_record(bad_unit)

    def test_rejects_dual_formula_parity_violation(self) -> None:
        bad_check = DualFormulaCheck(
            check_id="bad_parity",
            candidate_id="C",
            quantity="Synthetic mismatch",
            unit="m^2",
            formula_a_desc="a",
            formula_b_desc="b",
            value_a=1.0,
            value_b=1.001,
            rel_diff=1.0e-3,
        )
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_dual_formula_check(bad_check)

    def test_rejects_missing_assume4b_pending_hold_or_premature_integration(self) -> None:
        payload = build_master_table_payload(include_negative_controls=False)
        bad_cleared = dict(payload)
        bad_cleared["pending_upstream_recomputations"] = {}
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_cleared)

        bad_integrated = dict(payload)
        bad_integrated["integrated_upstream_artifacts"] = {
            **payload["integrated_upstream_artifacts"],
            "ASSUME-4b": "prematurely integrated unapproved numbers",
        }
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_integrated)

    def test_rejects_cand_e_collider_transfer_or_exclusion(self) -> None:
        payload = build_master_table_payload(include_negative_controls=False)
        bad_transfer = json.loads(json.dumps(payload))
        bad_transfer["sensitivities"]["cand_e_smearing_sensitivity"]["non_analytic_transfer_valid"] = True
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_transfer)

        bad_excluded = json.loads(json.dumps(payload))
        for row in bad_excluded["core_candidates"]:
            if row["candidate_id"] == "E":
                row["exclusion_status"] = "excluded"
                row["measured_bound_value"] = 2.0e-15
                row["measured_bound_unit"] = "m"
        with self.assertRaises(ExtraAssumptionsGuardError):
            validate_master_payload(bad_excluded)

    def test_synthetic_controls_and_forbidden_phrase_scan(self) -> None:
        ctrl = run_synthetic_controls()
        self.assertTrue(ctrl["synthetic_all_five_pass_accepted"])
        self.assertTrue(ctrl["synthetic_planted_free_constant_caught"])

        payload = build_master_table_payload()
        raw = json.dumps(payload, sort_keys=True)
        for forbidden in (
            r"gravity from information",
            r"spacetime emerges",
            r"S = A/4G derived",
            r"explains three dimensions",
            r"refutes causal sets",
            r"revolutionary",
            r"Saravani.{0,20}1512\.08485",
            r"/home/",
        ):
            self.assertIsNone(
                re.search(forbidden, raw, re.IGNORECASE),
                f"Forbidden phrase matched in master table JSON: {forbidden}",
            )


if __name__ == "__main__":
    unittest.main()
