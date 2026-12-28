"""Unit & triple-kernel integration tests for `ForgeFalsifier` Wave 2.

Hermetic guard tests in `TestConjectureFalsifierWave2Guards` have zero external binary
dependencies and provide non-skipped positive/negative controls for `guards.guard_mutation`.
Full 6-stage triple-kernel (`Lean v4.37.0` + `nanoda_lib 0.4.33` `kernel.wasm` +
`noetheron.wasm` + `MM0`/`CakeML` + `RatFalsifier.lean`), 7-mutant constructive tamper
battery, and Pre-Proving Immune Screen tests live in `TestConjectureFalsifierWave2Kernels`.
"""
from __future__ import annotations

import ast
from dataclasses import asdict
import json
import math
import tempfile
import unittest
from pathlib import Path

from campaigns import conjecture_falsifier as cf
from campaigns.colab_runner import CircuitBreakerTrippedError, SiblingSessionProtectionError
from forge import falsifier_sim_hook as fsh
from forge.sim_ledger import HeldOutLeakageError, SimLedger
from guards.pple_receipt import find_pii_or_local_paths


def _clean_wave2_receipt() -> dict[str, object]:
    return {
        "conjecture_id": "kcbs_5cycle_contextuality_breach",
        "domain": "Quantum Nonlocality / Contextuality",
        "epistemic_class": "CLASS_A_KERNEL_VERIFIED",
        "kernel_authority": 0,
        "decl": "ForgeFalsifier.Wave2KCBS.disproved",
        "ndjson_pin_zero_axiom_ok": True,
        "kernel_primitives_ok": True,
        "zero_nat_shortcuts_ok": True,
        "kernel_primitives_law_checked": [],
        "nonzero_nat_literals": [],
        "axioms": [],
        "quots_used": [],
        "opaques_used": [],
        "raw_bytes": 809_870,
        "gz_bytes": 96_000,
        "gz_sha256": "a" * 64,
        "kernel_statement_and_type_cone_sha256": "b" * 64,
        "decls_checked": 280,
        "nanoda_wasm_elapsed_ms": 66.2,
        "nanoda_kernel_wasm_sha256": "c" * 64,
        "nanoda_proves_target": True,
        "nanoda_changed_builtins": [],
        "noetheron_bdag_bytes": 180_000,
        "noetheron_bdag_flags": 0,
        "noetheron_h_sig_blake3": "d" * 64,
        "noetheron_wasm_elapsed_ms": 2.0,
        "noetheron_wasm_sha256": "e" * 64,
        "mm0_claim_name": "falsifier_wave2_kcbs_gt_2",
        "mmb_bytes": 4096,
        "mmb_sha256": "f" * 64,
        "lpr_lines": 1,
        "lean_v437_checked": True,
        "lean_v437_version": "4.37.0",
        "lean_v437_axioms": [],
        "lean_v437_kernel_ms": 17.0,
        "lean_rat_bridge_verified": True,
        "lean_rat_axioms": ["Classical.choice", "Quot.sound", "propext"],
        "allocated_sku": "h100",
    }


def _sample_d21_i3322_witness() -> cf.I3322Witness:
    return cf.snap_i3322_tightened_from_gpu(
        {"dim": 21, "c_angles": list(cf.DEFAULT_I3322_D21_C_ANGLES)}
    )


class TestConjectureFalsifierWave2Guards(unittest.TestCase):
    """Hermetic, zero-external-binary positive & negative controls for Wave 2 guards."""

    def test_wave2_triple_kernel_receipt_accepts_clean_receipt(self) -> None:
        cf.assert_wave2_triple_kernel_receipt(_clean_wave2_receipt())

    def test_wave2_triple_kernel_receipt_rejects_missing_proves_target_changed_builtins_or_lean(self) -> None:
        for key, bad_val in (
            ("kernel_authority", False),
            ("kernel_authority", 1),
            ("raw_bytes", True),
            ("raw_bytes", 0),
            ("nanoda_wasm_elapsed_ms", False),
            ("nanoda_wasm_elapsed_ms", -1.0),
            ("noetheron_wasm_elapsed_ms", -0.5),
            ("nanoda_proves_target", False),
            ("nanoda_proves_target", None),
            ("nanoda_changed_builtins", ["Nat.add"]),
            ("nanoda_changed_builtins", ""),
            ("zero_nat_shortcuts_ok", False),
            ("kernel_primitives_law_checked", ["Nat.add"]),
            ("nonzero_nat_literals", [42]),
            ("lean_v437_checked", False),
            ("lean_v437_version", "4.36.0"),
            ("lean_v437_axioms", ["sorryAx"]),
            ("lean_v437_axioms", None),
            ("lean_rat_bridge_verified", False),
            ("lean_rat_axioms", ["sorryAx"]),
            ("noetheron_bdag_flags", 0x02),
            ("noetheron_bdag_flags", False),
        ):
            rec = _clean_wave2_receipt()
            rec[key] = bad_val
            with self.assertRaises(cf.FalsifierError, msg=f"Should reject {key}={bad_val!r}"):
                cf.assert_wave2_triple_kernel_receipt(rec)

    def test_wave2_validators_accept_all_five_canonical_witnesses(self) -> None:
        m_kcbs = cf.validate_kcbs_witness(cf.DEFAULT_KCBS_WITNESS)
        self.assertGreater(m_kcbs["kcbs_float"], 2.2)

        m_magic = cf.validate_magic_submult_witness(cf.DEFAULT_MAGIC_SUBMULT_WITNESS)
        self.assertLess(m_magic["r2_upper_bound_float"], m_magic["r1_sq_lower_bound_float"])

        m_word6 = cf.validate_matrix_word6_witness(cf.DEFAULT_WORD6_WITNESS)
        self.assertLess(m_word6["tr_a2b2ab_int"], 0)

        m_qca = cf.validate_bcc_qca_liv_witness(cf.DEFAULT_BCC_QCA_LIV_WITNESS)
        self.assertLessEqual(m_qca["k2_float"], 0.25)
        self.assertGreater(m_qca["vg_sq_float"], m_qca["bound_1_plus_k2_float"])

        w21 = _sample_d21_i3322_witness()
        m_i3322 = cf.validate_i3322_tightened_witness(w21)
        self.assertGreaterEqual(w21.dim, 16)
        self.assertGreater(m_i3322["i3322_float"], 1001 / 4000)

    def test_kcbs_validator_rejects_non_orthogonal_and_classical_witnesses(self) -> None:
        bad_us = list(cf.DEFAULT_KCBS_WITNESS.us)
        bad_us[0] = (bad_us[0][0] + 1, bad_us[0][1], bad_us[0][2])
        with self.assertRaises(cf.FalsifierError):
            cf.validate_kcbs_witness(cf.KCBSWitness(v_den=1, v=(0, 0, 1), us=tuple(bad_us)))  # type: ignore[arg-type]

        classical = cf.KCBSWitness(
            v_den=1,
            v=(0, 0, 1),
            us=((1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_kcbs_witness(classical)

        # Reject bool-as-int coordinate bypass
        with self.assertRaises(cf.FalsifierError):
            cf.validate_kcbs_witness(
                cf.KCBSWitness(v_den=True, v=(0, 0, 1), us=cf.DEFAULT_KCBS_WITNESS.us)  # type: ignore[arg-type]
            )

    def test_magic_validator_rejects_non_commuting_mismatch_and_non_breach(self) -> None:
        w = cf.DEFAULT_MAGIC_SUBMULT_WITNESS
        # Non-commuting Paulis (pXI, pZI) with cancelled matrix sum (+1 and -1) so ONLY commutation catches it
        bad_comm = cf.MagicSubMultWitness(
            rho_den=w.rho_den,
            rho=w.rho,
            coeff_den=w.coeff_den,
            terms=w.terms + (
                cf.MagicStab2Term(1, "pXI", True, "pZI", True),
                cf.MagicStab2Term(-1, "pXI", True, "pZI", True),
            ),
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_magic_submult_witness(bad_comm)

        # Kronecker mismatch (perturb one coefficient)
        bad_match = cf.MagicSubMultWitness(
            rho_den=w.rho_den,
            rho=w.rho,
            coeff_den=w.coeff_den,
            terms=(cf.MagicStab2Term(36, "pZI", True, "pIZ", True),) + w.terms[1:],
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_magic_submult_witness(bad_match)

        # Pure stabilizer state |0><0| has R1 = R2 = 1 (exact match, no strict sub-multiplicativity)
        stab_only = cf.MagicSubMultWitness(
            rho_den=1,
            rho=(1, 0, 0),
            coeff_den=1,
            terms=(cf.MagicStab2Term(1, "pZI", True, "pIZ", True),),
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_magic_submult_witness(stab_only)

        # Reject bool-as-int denominator/coeff bypass
        with self.assertRaises(cf.FalsifierError):
            cf.validate_magic_submult_witness(
                cf.MagicSubMultWitness(
                    rho_den=True,  # type: ignore[arg-type]
                    rho=w.rho,
                    coeff_den=w.coeff_den,
                    terms=w.terms,
                )
            )

    def test_word6_validator_rejects_commuting_psd_pair(self) -> None:
        commuting = cf.MatrixWord6Witness(
            la=((1, 0, 0), (0, 2, 0), (0, 0, 3)),
            lb=((2, 0, 0), (0, 1, 0), (0, 0, 4)),
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_matrix_word6_witness(commuting)

        # Reject bool-as-int matrix entry bypass
        with self.assertRaises(cf.FalsifierError):
            cf.validate_matrix_word6_witness(
                cf.MatrixWord6Witness(
                    la=((False, 0, 0), (0, 1, 0), (0, 0, 6)),  # type: ignore[arg-type]
                    lb=cf.DEFAULT_WORD6_WITNESS.lb,
                )
            )

    def test_bcc_qca_validator_rejects_non_circle_out_of_ir_and_coordinate_axis(self) -> None:
        # Non-Pythagorean point
        with self.assertRaises(cf.FalsifierError):
            cf.validate_bcc_qca_liv_witness(cf.BCCQCALIVWitness(den=41, cx=40, sx=8, cy=40, sy=9, cz=40, sz=9))
        # Outside IR ball K^2 <= 1/4 where v_g^2 > 1+K^2 STILL holds: (35/37, 12/37)^3 gives K^2=432/1369>1/4, v_g^2=1.3396>1.3156
        with self.assertRaises(cf.FalsifierError):
            cf.validate_bcc_qca_liv_witness(cf.BCCQCALIVWitness(den=37, cx=35, sx=12, cy=35, sy=12, cz=35, sz=12))
        # Coordinate axis (ky=kz=0, kx = arcsin(3/5) -> K^2 = 9/25 > 1/4; use 9/41 on x only -> K^2 = 81/1681 <= 1/4, v_g^2 = 1 <= 1+K^2)
        with self.assertRaises(cf.FalsifierError):
            cf.validate_bcc_qca_liv_witness(cf.BCCQCALIVWitness(den=41, cx=40, sx=9, cy=41, sy=0, cz=41, sz=0))

        # Reject bool-as-int coordinate bypass
        with self.assertRaises(cf.FalsifierError):
            cf.validate_bcc_qca_liv_witness(
                cf.BCCQCALIVWitness(den=True, cx=1, sx=0, cy=1, sy=0, cz=1, sz=0)  # type: ignore[arg-type]
            )

    def test_i3322_tightened_validator_rejects_wave1_d15_and_below_ceiling_d17(self) -> None:
        w15 = cf.snap_i3322_from_gpu(
            {
                "dim": 15,
                "c_angles": [
                    0.928, 0.909, 0.899, 0.894, 0.890, 0.887, 0.885,
                    0.883, 0.882, 0.881, 0.879, 0.871, 0.832, 0.633,
                ],
            }
        )
        with self.assertRaises(cf.FalsifierError):
            cf.validate_i3322_tightened_witness(w15)
        # dim=17 passes dim >= 16 and I3322 > 1/4, but remains <= 1001/4000 = 0.25025
        w17 = cf.snap_i3322_from_gpu(
            {
                "dim": 17,
                "c_angles": [
                    0.928, 0.909, 0.900, 0.894, 0.890, 0.888, 0.886, 0.884,
                    0.883, 0.882, 0.881, 0.880, 0.879, 0.871, 0.832, 0.633,
                ],
            }
        )
        self.assertGreaterEqual(w17.dim, cf.I3322_WAVE2_MIN_DIM)
        self.assertGreater(cf.validate_i3322_witness(w17)["i3322_float"], 0.25)
        with self.assertRaises(cf.FalsifierError):
            cf.validate_i3322_tightened_witness(w17)

    def test_wave2_gpu_snappers_recover_exact_witnesses_from_noisy_floats(self) -> None:
        # 1. KCBS snapper from perturbed float 5-cycle
        kcbs_raw = {
            "v": [0.002, -0.001, 0.999997],
            "u0": [-0.7071, 0.002, 0.7071],
            "u2": [-5.0 / math.sqrt(338), 13.0 / math.sqrt(338), 12.0 / math.sqrt(338)],
            "u3": [-5.0 / math.sqrt(338), -13.0 / math.sqrt(338), 12.0 / math.sqrt(338)],
        }
        w_kcbs = cf.snap_kcbs_from_gpu(kcbs_raw)
        self.assertGreater(cf.validate_kcbs_witness(w_kcbs)["kcbs_float"], 2.0)

        # 2. Magic snapper from slightly noisy 24-state weights
        weights_24 = [0.0] * len(cf.MAGIC_CANONICAL_24_STAB_SPECS)
        spec_to_idx = {s: i for i, s in enumerate(cf.MAGIC_CANONICAL_24_STAB_SPECS)}
        for t in cf.DEFAULT_MAGIC_SUBMULT_WITNESS.terms:
            weights_24[spec_to_idx[(t.p1, t.s1, t.p2, t.s2)]] = t.coeff / 100.0 + 0.0007
        w_magic = cf.snap_magic_submult_from_gpu(
            {"bloch_x": 0.7003, "bloch_z": 0.6998, "weights_24": weights_24}
        )
        self.assertLess(
            cf.validate_magic_submult_witness(w_magic)["r2_upper_bound_float"],
            cf.validate_magic_submult_witness(w_magic)["r1_sq_lower_bound_float"],
        )

        # 3. Matrix Word-6 snapper from scaled float Cholesky factors
        w_word6 = cf.snap_matrix_word6_from_gpu(
            {
                "LA": [[0.0, 0.0, 0.0], [0.0, 0.1667, 0.0], [0.0, 0.0, 1.0]],
                "LB": [[1.0, 0.0, 0.0], [0.1501, 0.2166, 0.0], [-0.0083, 0.0250, 0.0]],
            }
        )
        self.assertLess(cf.validate_matrix_word6_witness(w_word6)["tr_a2b2ab_int"], 0)

        # 4. BCC QCA LIV snapper from float momentum in IR ball
        k_val = math.asin(9.0 / 41.0) + 0.001
        w_qca = cf.snap_bcc_qca_liv_from_gpu({"kx": k_val, "ky": k_val, "kz": k_val})
        self.assertGreater(
            cf.validate_bcc_qca_liv_witness(w_qca)["vg_sq_float"],
            cf.validate_bcc_qca_liv_witness(w_qca)["bound_1_plus_k2_float"],
        )

    def test_wave2_colab_plan_accepts_valid_u2_phase2(self) -> None:
        plan = cf.validate_wave2_colab_plan(
            slot="u2",
            session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
            sku="h100",
            max_cu=240.0,
            ttl_minutes=45,
            requires_fp64=True,
            slot_balance_cu=2400.0,
            total_fleet_balance_cu=8500.0,
            pre_existing_sessions=("pp-swarm-schw",),
            fallback_skus=("a100",),
        )
        self.assertTrue(plan["ok"])
        cf.assert_wave2_session_safe_to_stop(
            cf.FALSIFIER_WAVE2_SESSION_NAME,
            pre_existing_sessions=("pp-swarm-schw",),
            owned_sessions=(cf.FALSIFIER_WAVE2_SESSION_NAME,),
        )

    def test_wave2_colab_plan_blocks_violations(self) -> None:

        # Reject wrong slot (U1/U3)
        with self.assertRaises(CircuitBreakerTrippedError):
            cf.validate_wave2_colab_plan(
                slot="u1",
                session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
                sku="h100",
                max_cu=20.0,
                ttl_minutes=30,
                requires_fp64=True,
                slot_balance_cu=4000.0,
                total_fleet_balance_cu=8500.0,
                pre_existing_sessions=(),
            )

        # Reject protected foreign session names (`pp-swarm-schw`, `exp-sys-irq`, `exp-eng-c3a-u2`)
        for bad_sess in ("pp-swarm-schw", "exp-sys-irq", "exp-eng-c3a-u2"):
            with self.assertRaises(CircuitBreakerTrippedError):
                cf.validate_wave2_colab_plan(
                    slot="u2",
                    session_name=bad_sess,
                    sku="h100",
                    max_cu=20.0,
                    ttl_minutes=30,
                    requires_fp64=True,
                    slot_balance_cu=2400.0,
                    total_fleet_balance_cu=8500.0,
                    pre_existing_sessions=(),
                )
            with self.assertRaises(SiblingSessionProtectionError):
                cf.assert_wave2_session_safe_to_stop(
                    bad_sess,
                    pre_existing_sessions=(),
                    owned_sessions=(bad_sess,),
                )

        # Reject FP64 on T4/L4/G4
        with self.assertRaises(CircuitBreakerTrippedError):
            cf.validate_wave2_colab_plan(
                slot="u2",
                session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
                sku="g4",
                max_cu=20.0,
                ttl_minutes=30,
                requires_fp64=True,
                slot_balance_cu=2400.0,
                total_fleet_balance_cu=8500.0,
                pre_existing_sessions=(),
            )

        # Reject CU cap > 240 or treasury floor < 3500
        with self.assertRaises(CircuitBreakerTrippedError):
            cf.validate_wave2_colab_plan(
                slot="u2",
                session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
                sku="h100",
                max_cu=241.0,
                ttl_minutes=30,
                requires_fp64=True,
                slot_balance_cu=2400.0,
                total_fleet_balance_cu=8500.0,
                pre_existing_sessions=(),
            )
        with self.assertRaises(CircuitBreakerTrippedError):
            cf.validate_wave2_colab_plan(
                slot="u2",
                session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
                sku="h100",
                max_cu=50.0,
                ttl_minutes=30,
                requires_fp64=True,
                slot_balance_cu=2400.0,
                total_fleet_balance_cu=3520.0,
                pre_existing_sessions=(),
            )

        with self.assertRaises(CircuitBreakerTrippedError):
            cf.validate_wave2_colab_plan(
                slot="u2",
                session_name=cf.FALSIFIER_WAVE2_SESSION_NAME,
                sku="h100",
                max_cu=True,  # type: ignore[arg-type]
                ttl_minutes=30,
                requires_fp64=True,
                slot_balance_cu=2400.0,
                total_fleet_balance_cu=8500.0,
                pre_existing_sessions=(),
            )

    def test_wave2_gpu_worker_script_parses_cleanly_and_has_zero_pii(self) -> None:
        script_fp64 = cf.build_colab_wave2_falsifier_gpu_script(use_fp64=True, ttl_minutes=45)
        ast.parse(script_fp64)
        self.assertIn('os.environ["JAX_ENABLE_X64"] = "1"', script_fp64)
        self.assertIn("runtime.unassign()", script_fp64)
        self.assertEqual(find_pii_or_local_paths(script_fp64), [])

        script_fp32 = cf.build_colab_wave2_falsifier_gpu_script(use_fp64=False, ttl_minutes=45)
        ast.parse(script_fp32)
        self.assertIn('os.environ["JAX_ENABLE_X64"] = "0"', script_fp32)

    def test_immune_screen_never_suppresses_prover_for_class_c_or_safe_controls(self) -> None:
        obligations = [
            fsh.SpeculativeObligation(
                obligation_id="PP_SUBLEMMA_WORD6_UNVERIFIED",
                family="matrix_word6_trace",
                candidate_params=asdict(cf.DEFAULT_WORD6_WITNESS),
                description="Speculative 3x3 PSD word-6 positivity (Class-C probe only)",
            ),
            fsh.SpeculativeObligation(
                obligation_id="PP_SUBLEMMA_QCA_SAFE_AXIS",
                family="bcc_qca_quadratic_liv",
                candidate_params={"den": 41, "cx": 40, "sx": 9, "cy": 41, "sy": 0, "cz": 41, "sz": 0},
                description="Coordinate-axis QCA dispersion control (no breach expected)",
            ),
        ]
        report = fsh.screen_physproof_sublemmas(obligations, verify_kernels=False)
        self.assertEqual(report["total_screened"], 2)
        self.assertEqual(report["falsified_class_a_count"], 0)
        self.assertEqual(report["passed_to_prover_count"], 2)
        self.assertEqual(report["saved_prover_budget_count"], 0)
        self.assertEqual(report["results"][0]["status"], fsh.STATUS_CLASS_C_UNVERIFIED)
        self.assertTrue(report["results"][0]["should_invoke_prover"])
        self.assertEqual(report["results"][1]["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(report["results"][1]["should_invoke_prover"])


@unittest.skipUnless(
    cf.resolve_default_kernel_wasm() is not None and cf.resolve_default_noetheron_wasm() is not None,
    "Requires unmodified nanoda_lib kernel.wasm and noetheron.wasm in sibling physproof-live checkout",
)
class TestConjectureFalsifierWave2Kernels(unittest.TestCase):
    """End-to-end 6-stage triple-kernel verification, tamper battery, and immune screen."""

    def test_all_five_wave2_closures_pass_triple_kernel_and_tamper_battery(self) -> None:
        w21 = _sample_d21_i3322_witness()
        cases = [
            cf.compile_kcbs_disproof(cf.DEFAULT_KCBS_WITNESS),
            cf.compile_magic_submult_disproof(cf.DEFAULT_MAGIC_SUBMULT_WITNESS),
            cf.compile_matrix_word6_disproof(cf.DEFAULT_WORD6_WITNESS),
            cf.compile_bcc_qca_liv_disproof(cf.DEFAULT_BCC_QCA_LIV_WITNESS),
            cf.compile_i3322_tightened_disproof(w21),
        ]
        word6_ndjson = ""
        word6_decl = ""
        with tempfile.TemporaryDirectory(prefix="pp-w2-test-") as td:
            out_dir = Path(td)
            for decl_name, ndjson_text, meta in cases:
                cid = meta["conjecture_id"]
                if cid == "matrix_word6_trace_negativity_breach":
                    word6_ndjson = ndjson_text
                    word6_decl = decl_name
                rec = cf.verify_falsification_certificate(
                    conjecture_id=cid,
                    domain=meta["domain"],
                    decl_name=decl_name,
                    ndjson_text=ndjson_text,
                    mm0_claim=meta["mm0_claim"],
                    out_dir=out_dir,
                    check_lean=True,
                    check_rat=True,
                    require_lean=True,
                )
                cf.assert_wave2_triple_kernel_receipt(rec)
                self.assertEqual(rec["axioms"], [])
                self.assertEqual(rec["quots_used"], [])
                self.assertEqual(rec["opaques_used"], [])
                self.assertEqual(rec["kernel_primitives_law_checked"], [])
                self.assertEqual(rec["nonzero_nat_literals"], [])
                self.assertTrue(rec["nanoda_proves_target"])
                self.assertEqual(rec["nanoda_changed_builtins"], [])
                self.assertEqual(rec["noetheron_bdag_flags"], 0)
                self.assertTrue(rec["lean_v437_checked"])
                self.assertEqual(rec["lean_v437_axioms"], [])
                self.assertTrue(rec["lean_rat_bridge_verified"])
                self.assertLess(rec["raw_bytes"], cf.FALSIFIER_MAX_RAW_BYTES)
                self.assertLess(rec["nanoda_wasm_elapsed_ms"], cf.FALSIFIER_MAX_WASM_MS)
                self.assertEqual(find_pii_or_local_paths(json.dumps(rec, sort_keys=True)), [])

        # All 7 constructive tamper mutants MUST be killed 100% (including dual kernel refusal)
        mutants = cf.run_wave2_tamper_mutant_battery(
            valid_word6_ndjson=word6_ndjson,
            valid_word6_decl=word6_decl,
            check_lean=True,
        )
        self.assertEqual(len(mutants), 7)
        self.assertTrue(all(m["killed"] for m in mutants), msg=f"Mutants: {mutants}")

    def test_immune_screen_class_a_falsifies_and_commits_p8_in_sim_ledger(self) -> None:
        ledger = SimLedger(
            evolve_ids=["PP_SUBLEMMA_WORD6_FALSE", "PP_SUBLEMMA_QCA_LIV_FALSE", "PP_SUBLEMMA_WORD6_SAFE"],
            held_out_ids=["PP_HELDOUT_FORBIDDEN"],
        )
        obligations = [
            fsh.SpeculativeObligation(
                obligation_id="PP_SUBLEMMA_WORD6_FALSE",
                family="matrix_word6_trace",
                candidate_params=asdict(cf.DEFAULT_WORD6_WITNESS),
                description="Speculative non-commuting 3x3 PSD word-6 positivity sub-lemma",
            ),
            fsh.SpeculativeObligation(
                obligation_id="PP_SUBLEMMA_QCA_LIV_FALSE",
                family="bcc_qca_quadratic_liv",
                candidate_params=asdict(cf.DEFAULT_BCC_QCA_LIV_WITNESS),
                description="Speculative 3D BCC Weyl QCA isotropic quadratic LIV sub-lemma",
            ),
            fsh.SpeculativeObligation(
                obligation_id="PP_SUBLEMMA_WORD6_SAFE",
                family="matrix_word6_trace",
                candidate_params={
                    "la": [[1, 0, 0], [0, 2, 0], [0, 0, 3]],
                    "lb": [[2, 0, 0], [0, 1, 0], [0, 0, 4]],
                },
                description="Commuting PSD diagonal sector control (should pass to Lean prover)",
            ),
        ]
        report = fsh.screen_physproof_sublemmas(
            obligations,
            sim_ledger=ledger,
            verify_kernels=True,
            require_wave2_triple_kernel=True,
        )
        self.assertEqual(report["total_screened"], 3)
        self.assertEqual(report["falsified_class_a_count"], 2)
        self.assertEqual(report["passed_to_prover_count"], 1)
        self.assertEqual(report["saved_prover_budget_count"], 2)
        self.assertEqual(report["prover_queue"], ["PP_SUBLEMMA_WORD6_SAFE"])
        self.assertEqual(len(report["falsified_obligations"]), 2)
        self.assertTrue(all(h["sim_recorded"] for h in report["falsified_obligations"]))
        self.assertEqual(find_pii_or_local_paths(json.dumps(report, sort_keys=True)), [])

        # Held-out leakage must still be blocked fail-closed
        ho_ob = fsh.SpeculativeObligation(
            obligation_id="PP_HELDOUT_FORBIDDEN",
            family="matrix_word6_trace",
            candidate_params=asdict(cf.DEFAULT_WORD6_WITNESS),
            description="Attempt to leak held-out target into ForgeSIM",
        )
        with self.assertRaises(HeldOutLeakageError):
            fsh.screen_physproof_sublemmas([ho_ob], sim_ledger=ledger, verify_kernels=True)


if __name__ == "__main__":
    unittest.main()
