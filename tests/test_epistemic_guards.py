"""Zero-dependency unit tests & fail-closed negative controls for saturation, blind review & receipts."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from guards.blind_review import (
    REQUIRED_WAVE2_AUDIT_MODES,
    build_blind_review_packet,
    classify_non_null_discovery_claim,
    evaluate_wave2_promotion_gate,
    main as blind_review_cli,
    validate_blind_review_gate,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    build_wave2_class_c_receipt,
    validate_wave2_class_c_receipt,
    write_receipt,
)
from guards.saturation import CegisSaturationMonitor, evaluate_wave2_saturation
from wave2.emit_theory_cert import render_human_verdict_card


def _passing_audits(claimant_id: str = "proposer-alpha") -> list[dict]:
    return [
        {
            "failure_mode": "look_elsewhere_and_prior",
            "reviewer_id": "auditor-stat-01",
            "claimant_id": claimant_id,
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "passed": True,
            "finding": "Trial-adjusted log B_10 remains >= 2.5 across +/-1 decade sweep; no holdout leak.",
            "first_unjustified_step": "Uniform prior bounds on Wilson coefficients remain conventional.",
        },
        {
            "failure_mode": "physics_approximation",
            "reviewer_id": "auditor-phys-02",
            "claimant_id": claimant_id,
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "passed": True,
            "finding": "Post-hoc exact smelli drift 0.42 dChi2 <= 2.0; tree-level matching boundary disclosed.",
            "first_unjustified_step": "1-loop UV-to-SMEFT matching not formally checked.",
        },
        {
            "failure_mode": "contract_vacuity",
            "reviewer_id": "auditor-lean-03",
            "claimant_id": claimant_id,
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "passed": True,
            "finding": "Pure-Init Cert.lean passes with 3 failing mutants and standard axioms only.",
            "first_unjustified_step": "Class A certifies algebraic contract only, not empirical likelihood.",
        },
    ]


def _passing_repro(claimant_id: str = "proposer-alpha") -> dict:
    return {
        "reproducer_id": "cleanroom-repro-04",
        "claimant_id": claimant_id,
        "from_spec_only": True,
        "spec_sha256": "d" * 64,
        "independent_sampler": "dynesty==3.2.0",
        "claimant_log_b10": 3.4,
        "reproduced_log_b10": 3.25,
        "max_drift_nats": 1.5,
        "mode_l2_distance": 0.04,
        "max_mode_l2_distance": 0.25,
        "passed": True,
    }


class TestSaturationMonitors(unittest.TestCase):
    def test_wave2_information_plateau_halts_early(self) -> None:
        entries = [
            {"log_b10_trial_adjusted": -1.0, "delta_mdl_bsm_minus_sm": 4.0, "first_unjustified_step": "gap A"},
            {"log_b10_trial_adjusted": -0.95, "delta_mdl_bsm_minus_sm": 3.9, "first_unjustified_step": "gap B"},
            {"log_b10_trial_adjusted": -1.10, "delta_mdl_bsm_minus_sm": 4.2, "first_unjustified_step": "gap C"},
            {"log_b10_trial_adjusted": -1.05, "delta_mdl_bsm_minus_sm": 4.1, "first_unjustified_step": "gap D"},
        ]
        dec = evaluate_wave2_saturation(entries, patience=3, max_cumulative_trials=32)
        self.assertTrue(dec.saturated)
        self.assertEqual(dec.status, "saturated_information_plateau")
        self.assertTrue(dec.should_handoff_to_human)

    def test_wave2_trial_budget_ceiling_halts(self) -> None:
        entries = [{"log_b10_trial_adjusted": float(i), "delta_mdl_bsm_minus_sm": -float(i)} for i in range(5)]
        dec = evaluate_wave2_saturation(entries, patience=3, max_cumulative_trials=5)
        self.assertTrue(dec.saturated)
        self.assertEqual(dec.status, "saturated_trial_budget")
        self.assertTrue(dec.should_handoff_to_human)

    def test_wave2_repeated_irreducible_obstruction_halts(self) -> None:
        entries = [
            {"log_b10_trial_adjusted": 0.1, "first_unjustified_step": "1-loop UV matching unavailable"},
            {"log_b10_trial_adjusted": 0.15, "first_unjustified_step": "1-loop UV matching unavailable"},
            {"log_b10_trial_adjusted": 0.12, "first_unjustified_step": "1-loop UV matching unavailable"},
        ]
        dec = evaluate_wave2_saturation(entries, patience=5, max_consecutive_same_obstruction=3)
        self.assertTrue(dec.saturated)
        self.assertEqual(dec.status, "saturated_irreducible_gap")

    def test_wave2_batch_id_sweep_is_order_invariant(self) -> None:
        templates = [
            {"batch_id": "b1", "log_b10_1x": 2.8016, "delta_mdl_bsm_minus_sm": -2.829, "first_unjustified_step": "u1_lmu_ltau"},
            {"batch_id": "b1", "log_b10_1x": -0.0063, "delta_mdl_bsm_minus_sm": 3.837, "first_unjustified_step": "u1_b_minus_l"},
            {"batch_id": "b1", "log_b10_1x": 0.4416, "delta_mdl_bsm_minus_sm": 1.586, "first_unjustified_step": "scalar_lq_s3"},
            {"batch_id": "b1", "log_b10_1x": 0.4168, "delta_mdl_bsm_minus_sm": 2.294, "first_unjustified_step": "vector_lq_u1"},
        ]
        d_fwd = evaluate_wave2_saturation(templates, patience=3)
        d_rev = evaluate_wave2_saturation(list(reversed(templates)), patience=3)
        self.assertFalse(d_fwd.saturated)
        self.assertEqual(d_fwd.status, "active")
        self.assertEqual(d_fwd.status, d_rev.status)
        self.assertEqual(d_fwd.metrics["best_trial_adjusted_log_b10"], d_rev.metrics["best_trial_adjusted_log_b10"])

    def test_cegis_unverified_plateau_halts_with_worst_box(self) -> None:
        mon = CegisSaturationMonitor(patience=2, min_dv_improvement=1e-4, min_open_box_drop_frac=0.05)
        d1 = mon.observe(round_idx=1, verified=False, leaves=1200, open_boxes=40, worst_dv=0.012, worst_box_desc="box-1")
        self.assertFalse(d1.saturated)
        d2 = mon.observe(round_idx=2, verified=False, leaves=1300, open_boxes=39, worst_dv=0.01195, worst_box_desc="box-2")
        self.assertFalse(d2.saturated)
        d3 = mon.observe(round_idx=3, verified=False, leaves=1350, open_boxes=39, worst_dv=0.01201, worst_box_desc="box-3")
        self.assertTrue(d3.saturated)
        self.assertEqual(d3.status, "saturated_information_plateau")
        self.assertIn("box-3", d3.reason)
        self.assertEqual(d3.metrics["first_unjustified_step"], "box-3")

    def test_cegis_verified_leaf_plateau_converges(self) -> None:
        mon = CegisSaturationMonitor(patience=2, min_leaf_drop_frac=0.05)
        d1 = mon.observe(round_idx=1, verified=True, leaves=950, open_boxes=0, worst_dv=-0.0002)
        self.assertFalse(d1.saturated)
        d2 = mon.observe(round_idx=2, verified=True, leaves=940, open_boxes=0, worst_dv=-0.0002)
        self.assertFalse(d2.saturated)
        d3 = mon.observe(round_idx=3, verified=True, leaves=935, open_boxes=0, worst_dv=-0.0002)
        self.assertTrue(d3.saturated)
        self.assertEqual(d3.status, "converged")
        self.assertFalse(d3.should_handoff_to_human)


class TestBlindReviewAndReceiptFirewall(unittest.TestCase):
    def test_null_regime_does_not_require_bsm_promotion_gate(self) -> None:
        claims, _ = classify_non_null_discovery_claim(
            real_log_b10_trial_adjusted=1.2,
            mdl_prefers="SM_NULL",
            prior_sign_flip=True,
        )
        self.assertFalse(claims)
        gate = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=1.2,
            mdl_prefers="SM_NULL",
            prior_sign_flip=True,
        )
        self.assertEqual(gate["gate_status"], "not_required_null_or_refutation")
        self.assertFalse(gate["promotion_allowed"])
        ok, errs = validate_blind_review_gate(gate)
        self.assertTrue(ok, errs)

    def test_non_null_claim_blocks_until_all_three_blind_audits_and_repro_pass(self) -> None:
        # Missing audits -> fail closed (blocked)
        blocked = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
        )
        self.assertTrue(blocked["claims_non_null_discovery"])
        self.assertFalse(blocked["promotion_allowed"])
        self.assertEqual(blocked["gate_status"], "blocked_awaiting_blind_review_and_clean_room_repro")

        # Complete independent blind review + clean-room repro -> approved
        approved = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=_passing_audits("proposer-alpha"),
            clean_room_reproduction=_passing_repro("proposer-alpha"),
        )
        self.assertTrue(approved["promotion_allowed"], approved["validation_errors"])
        self.assertEqual(approved["gate_status"], "approved_blind_review_and_clean_room_repro")

    def test_anti_collusion_self_review_and_shared_reviewer_rejected(self) -> None:
        # Claimant self-approving must fail closed
        self_audits = _passing_audits("proposer-alpha")
        self_audits[0]["reviewer_id"] = "proposer-alpha"
        gate_self = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=self_audits,
            clean_room_reproduction=_passing_repro("proposer-alpha"),
        )
        self.assertFalse(gate_self["promotion_allowed"])
        self.assertTrue(any("reviewer_id == claimant_id" in e for e in gate_self["validation_errors"]))

        # Same reviewer covering two failure modes must fail closed
        shared_audits = _passing_audits("proposer-alpha")
        shared_audits[1]["reviewer_id"] = shared_audits[0]["reviewer_id"]
        gate_shared = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=shared_audits,
            clean_room_reproduction=_passing_repro("proposer-alpha"),
        )
        self.assertFalse(gate_shared["promotion_allowed"])
        self.assertTrue(any("distinct reviewer_id" in e for e in gate_shared["validation_errors"]))

        # Non-spec-only or drifting clean-room repro must fail closed
        bad_repro = _passing_repro("proposer-alpha")
        bad_repro["reproduced_log_b10"] = 0.2
        gate_drift = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=_passing_audits("proposer-alpha"),
            clean_room_reproduction=bad_repro,
        )
        self.assertFalse(gate_drift["promotion_allowed"])
        self.assertTrue(any("log_b10 drift" in e for e in gate_drift["validation_errors"]))

        # NaN drift, excessive max_drift_nats ceiling, or reproducer overlapping blind reviewer must fail closed
        nan_repro = _passing_repro("proposer-alpha")
        nan_repro["reproduced_log_b10"] = float("nan")
        gate_nan = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=_passing_audits("proposer-alpha"),
            clean_room_reproduction=nan_repro,
        )
        self.assertFalse(gate_nan["promotion_allowed"])

        cap_repro = _passing_repro("proposer-alpha")
        cap_repro["max_drift_nats"] = 999.0
        gate_cap = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=_passing_audits("proposer-alpha"),
            clean_room_reproduction=cap_repro,
        )
        self.assertFalse(gate_cap["promotion_allowed"])

        overlap_audits = _passing_audits("proposer-alpha")
        overlap_repro = _passing_repro("proposer-alpha")
        overlap_repro["reproducer_id"] = overlap_audits[0]["reviewer_id"]
        gate_overlap = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=overlap_audits,
            clean_room_reproduction=overlap_repro,
        )
        self.assertFalse(gate_overlap["promotion_allowed"])

    def test_reproducer_overlap_and_nan_drift_rejected(self) -> None:
        overlap_audits = _passing_audits("proposer-alpha")
        overlap_repro = _passing_repro("proposer-alpha")
        overlap_repro["reproducer_id"] = overlap_audits[1]["reviewer_id"]
        gate_overlap = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=overlap_audits,
            clean_room_reproduction=overlap_repro,
        )
        self.assertFalse(gate_overlap["promotion_allowed"])
        self.assertTrue(any("overlaps blind reviewer" in e for e in gate_overlap["validation_errors"]))

    def test_receipt_rejects_empty_first_unjustified_step_and_unverified_promotion(self) -> None:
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
        ok, errs = validate_wave2_class_c_receipt(receipt)
        self.assertTrue(ok, errs)

        # Claiming 'none' for first_unjustified_step on Class-C receipt must fail closed
        bad_fus = dict(receipt)
        bad_fus["first_unjustified_step"] = "none"
        ok_fus, errs_fus = validate_wave2_class_c_receipt(bad_fus)
        self.assertFalse(ok_fus)
        self.assertTrue(any("first_unjustified_step" in e for e in errs_fus))

        # Claiming candidate_verified_clean_room without promotion_allowed=True must fail closed
        bad_out = dict(receipt)
        bad_out["episode_outcome"] = "candidate_verified_clean_room"
        ok_out, errs_out = validate_wave2_class_c_receipt(bad_out)
        self.assertFalse(ok_out)
        self.assertTrue(any("promotion_allowed" in e for e in errs_out))

    def test_blind_review_packet_and_cli_roundtrip(self) -> None:
        packet = build_blind_review_packet(
            theory_id="DemoBsm",
            claimant_id="proposer-alpha",
            lean_module="PhysProof.Targets.TheoryCerts.DemoBsm.Cert",
            lean_cert_sha256="e" * 64,
            spec_payload={"c_hh": 1, "best_theta": [0.1, 0.0, 0.0, 0.0]},
            empirical_metrics={"log_b10": 3.4},
            negative_controls={"passed": 4, "total": 4},
            trial_ledger_summary={"cumulative_trials": 2},
            first_unjustified_step="Tree-level UV matching only.",
        )
        self.assertTrue(packet["narrative_stripped"])
        self.assertEqual(tuple(packet["required_blind_audit_modes"]), REQUIRED_WAVE2_AUDIT_MODES)

        approved_gate = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.4,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
            blind_audits=_passing_audits("proposer-alpha"),
            clean_room_reproduction=_passing_repro("proposer-alpha"),
        )
        receipt = build_wave2_class_c_receipt(
            theory_id="DemoBsm",
            lean_module="PhysProof.Targets.TheoryCerts.DemoBsm.Cert",
            lean_cert_sha256="e" * 64,
            nanoda_wasm_report={"ok": True, "axioms": []},
            empirical_summary={"log_b10": 3.4},
            negative_controls={"passed": 4, "total": 4},
            pple_bin_sha256="f" * 64,
            pple_chain_tip_sha256="1" * 64,
            trial_count_cumulative=2,
            episode_outcome="candidate_verified_clean_room",
            first_unjustified_step="Tree-level UV matching only.",
            blind_review_gate=approved_gate,
        )
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "receipt.json"
            write_receipt(rp, receipt)
            rc = blind_review_cli(["verify", "--receipt", str(rp), "--require-promoted"])
            self.assertEqual(rc, 0)

    def test_verdict_card_surfaces_hold_first_unjustified_step_and_saturation(self) -> None:
        blocked = evaluate_wave2_promotion_gate(
            claimant_id="proposer-alpha",
            real_log_b10_trial_adjusted=3.5,
            mdl_prefers="BSM_4D_WET",
            prior_sign_flip=False,
        )
        card = render_human_verdict_card(
            theory_id="DemoHold",
            grammar_summary={"operator_class_count": 88, "elapsed_ms": 400.0},
            null_occam={
                "nautilus_1x": {"log_b10": -2.0},
                "prior_decade_sweep": {"prior_0_1x_log_b10": -0.2, "prior_10_0x_log_b10": -8.0},
                "two_sampler_drift_nats": 0.1,
                "two_sampler_gate_pass": True,
                "clean_room_mdl": {"mdl_prefers": "SM_NULL"},
            },
            real_occam={
                "nautilus_1x": {"log_b10": 3.5, "d_g_anesthetic": 3.1},
                "profile_dchi2": 14.0,
                "two_sampler_drift_nats": 0.12,
                "two_sampler_gate_pass": True,
                "prior_decade_sweep": {"sign_flip_detected": False},
            },
            smelli_audit={"max_abs_dchi2_drift": 0.8, "modes_audited": 3, "elapsed_s": 12.0, "gate_k2_pass": True},
            planted_controls={"passed": 4, "total": 4},
            nanoda_report={
                "nanoda_verify_ms": 200.0,
                "ndjson_raw_mib": 4.5,
                "node_rss_mb": 55.0,
                "axioms": [],
                "gate_g1_wasm_pass": True,
            },
            pple_edge_report={"validate_pple_rc": 0, "bytes": 247},
            trial_info={"cumulative_trials": 4, "look_elsewhere_penalty_nats": 1.386},
            receipt_trust_tier=REQUIRED_CLASS_C_TRUST_TIER,
            episode_outcome="candidate_survived_pending_blind_review",
            first_unjustified_step="Tree-level SMEFT matching only.",
            saturation_state={"status": "saturated_information_plateau", "saturated": True, "reason": "Plateau hit."},
            blind_review_gate=blocked,
        )
        self.assertIn("HOLD — AWAITING BLIND REVIEW & CLEAN-ROOM REPRO", card)
        self.assertIn("Tree-level SMEFT matching only.", card)
        self.assertIn("saturated_information_plateau", card)


class TestSpdxNoCompilerFirewall(unittest.TestCase):
    def test_denylist_blocks_nocompiler_specfloat_rustc_private_and_copyleft(self) -> None:
        from guards.spdx_audit import audit_pyproject, audit_source_tree

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n',
                encoding="utf-8",
            )
            ok, errs, _ = audit_pyproject(root)
            self.assertTrue(ok, errs)
            ok_s, errs_s, _ = audit_source_tree(root)
            self.assertTrue(ok_s, errs_s)

            # Seed forbidden references across Python source and .gitmodules manifest
            (root / "bad_mod.py").write_text(
                'SRC = "h5i-dev/NoCompiler"\n'
                'FILE = "SpecFloat.lean"\n'
                'FEAT = "rustc_private"\n'
                'LIC1 = "LGPL-2.1"\n'
                'LIC2 = "GPL-3.0"\n',
                encoding="utf-8",
            )
            (root / ".gitmodules").write_text(
                '[submodule "nocompiler"]\n'
                '  url = https://github.com/mischa-thisness/nullg-NoCompiler.git\n',
                encoding="utf-8",
            )
            ok_bad, errs_bad, _ = audit_source_tree(root)
            self.assertFalse(ok_bad)
            joined = "\n".join(errs_bad)
            for marker in (
                "banned_nocompiler_ref",
                "banned_specfloat_lgpl",
                "banned_rustc_private",
                "banned_copyleft_spdx_code",
                "banned_nocompiler_manifest",
            ):
                self.assertIn(marker, joined, f"Missing expected firewall hit {marker}: {errs_bad}")


if __name__ == "__main__":
    unittest.main()
