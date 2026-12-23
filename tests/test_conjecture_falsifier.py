"""Unit & multi-kernel integration tests for `campaigns.conjecture_falsifier` (ForgeFalsifier).

Hermetic guard tests in `TestConjectureFalsifierGuards` have zero external binary
dependencies and serve as non-skipped positive/negative controls for `guards.guard_mutation`.
Full 5-stage `CIC_0` kernel + constructive tamper-mutant verification lives in
`TestConjectureFalsifierKernels`.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from campaigns import conjecture_falsifier as cf
from campaigns.colab_runner import CircuitBreakerTrippedError
from guards.pple_receipt import find_pii_or_local_paths


# Exact Pal-Vertesi d = 15 near-optimal cosine sequence (`I_{3322} = 0.25044316 > 1/4`)
_PAL_VERTESI_D15_C_ANGLES: tuple[float, ...] = (
    0.928, 0.909, 0.899, 0.894, 0.890, 0.887, 0.885,
    0.883, 0.882, 0.881, 0.879, 0.871, 0.832, 0.633,
)


def _sample_loewner_witness() -> cf.LoewnerWitness:
    return cf.LoewnerWitness(
        den=8, a00=461, a01=-331, a11=239, b00=462, b01=-310, b11=774, vx=-4, vy=-1
    )


def _sample_kd_witness() -> cf.KirkwoodDiracWitness:
    return cf.KirkwoodDiracWitness(
        rho_den=7, rho=(4, -3, 3), e_den=8, e_mat=(1, 1, 7), f_den=7, f_mat=(6, 2, 1)
    )


def _sample_yoshida_witness() -> cf.Yoshida4Witness:
    return cf.Yoshida4Witness(h_num=31, h_den=16)


def _sample_i3322_witness() -> cf.I3322Witness:
    return cf.snap_i3322_from_gpu({"dim": 15, "c_angles": list(_PAL_VERTESI_D15_C_ANGLES)})


def _clean_class_a_receipt() -> dict[str, object]:
    return {
        "conjecture_id": "loewner_square_nonmonotone",
        "domain": "Matrix Analysis",
        "epistemic_class": "CLASS_A_KERNEL_VERIFIED",
        "kernel_authority": 0,
        "decl": "ForgeFalsifier.LoewnerSquare.disproved",
        "ndjson_pin_zero_axiom_ok": True,
        "kernel_primitives_ok": True,
        "zero_nat_shortcuts_ok": True,
        "kernel_primitives_law_checked": [],
        "nonzero_nat_literals": [],
        "axioms": [],
        "quots_used": [],
        "opaques_used": [],
        "raw_bytes": 563_832,
        "gz_bytes": 82_000,
        "gz_sha256": "a" * 64,
        "kernel_statement_and_type_cone_sha256": "b" * 64,
        "decls_checked": 195,
        "nanoda_wasm_elapsed_ms": 70.7,
        "nanoda_kernel_wasm_sha256": "c" * 64,
        "noetheron_bdag_bytes": 120_000,
        "noetheron_bdag_flags": 0,
        "noetheron_h_sig_blake3": "d" * 64,
        "noetheron_wasm_elapsed_ms": 1.8,
        "noetheron_wasm_sha256": "e" * 64,
        "mm0_claim_name": "falsifier_loewner_b2_lt_a2",
        "mmb_bytes": 2653,
        "mmb_sha256": "f" * 64,
        "lpr_lines": 1,
        "lean_v437_checked": True,
        "lean_v437_version": "4.37.0",
        "lean_v437_axioms": [],
        "lean_v437_kernel_ms": 20.0,
        "lean_rat_bridge_verified": True,
        "lean_rat_axioms": ["Classical.choice", "Quot.sound", "propext"],
        "allocated_sku": "a100",
    }


class TestConjectureFalsifierGuards(unittest.TestCase):
    """Hermetic, non-skipped positive & negative guard controls for `guards.guard_mutation`."""

    def test_class_a_promotion_accepts_clean_zero_axiom_receipt(self) -> None:
        rec = _clean_class_a_receipt()
        cf.assert_class_a_promotion_eligible(rec)

    def test_class_a_promotion_rejects_axioms_quots_opaques_and_class_c(self) -> None:
        # Non-empty axioms must fail closed
        rec_ax = _clean_class_a_receipt()
        rec_ax["axioms"] = ["Classical.choice"]
        with self.assertRaises(cf.FalsifierError):
            cf.assert_class_a_promotion_eligible(rec_ax)

        # Non-empty quots_used must fail closed
        rec_q = _clean_class_a_receipt()
        rec_q["quots_used"] = ["Quot.sound"]
        with self.assertRaises(cf.FalsifierError):
            cf.assert_class_a_promotion_eligible(rec_q)

        # Non-empty opaques_used must fail closed
        rec_op = _clean_class_a_receipt()
        rec_op["opaques_used"] = ["OpaqueLeak"]
        with self.assertRaises(cf.FalsifierError):
            cf.assert_class_a_promotion_eligible(rec_op)

        # Unverified Class-C diagnostic must fail closed
        rec_c = _clean_class_a_receipt()
        rec_c["epistemic_class"] = "CLASS_C_EMPIRICAL_DIAGNOSTIC"
        with self.assertRaises(cf.FalsifierError):
            cf.assert_class_a_promotion_eligible(rec_c)

        # Raw size >= 1 MiB, nanoda >= 500 ms, noetheron >= 500 ms, forbidden flags, missing digests
        for mut_key, mut_val in (
            ("ndjson_pin_zero_axiom_ok", False),
            ("kernel_primitives_ok", False),
            ("zero_nat_shortcuts_ok", False),
            ("lean_v437_axioms", ["sorryAx"]),
            ("raw_bytes", cf.FALSIFIER_MAX_RAW_BYTES),
            ("nanoda_wasm_elapsed_ms", 500.0),
            ("noetheron_wasm_elapsed_ms", 500.0),
            ("noetheron_bdag_flags", 0x04),
            ("noetheron_h_sig_blake3", ""),
            ("mmb_sha256", ""),
        ):
            rec_bad = _clean_class_a_receipt()
            rec_bad[mut_key] = mut_val
            with self.assertRaises(cf.FalsifierError, msg=f"Should reject {mut_key}={mut_val!r}"):
                cf.assert_class_a_promotion_eligible(rec_bad)

    def test_exact_witness_validators_accept_valid_counterexamples(self) -> None:
        m_loewner = cf.validate_loewner_witness(_sample_loewner_witness())
        self.assertEqual(m_loewner["domain"], "Matrix Analysis")
        self.assertLess(m_loewner["quad_b2_minus_a2_num"], 0)

        i3322_w = _sample_i3322_witness()
        m_i3322 = cf.validate_i3322_witness(i3322_w)
        self.assertEqual(m_i3322["domain"], "Quantum Information")
        self.assertEqual(i3322_w.dim, 15)
        self.assertGreater(m_i3322["i3322_float"], 0.25)
        self.assertGreater(4 * m_i3322["i3322_exact_num"], m_i3322["i3322_exact_den"])

        m_kd = cf.validate_kirkwood_dirac_witness(_sample_kd_witness())
        self.assertEqual(m_kd["domain"], "Quantum Information")
        self.assertLess(m_kd["kd_exact_num"], 0)

        m_yosh = cf.validate_yoshida4_witness(_sample_yoshida_witness())
        self.assertEqual(m_yosh["domain"], "Symplectic Dynamics")
        self.assertGreater(m_yosh["trace_m4_float"], 2.0)
        self.assertGreaterEqual(m_yosh["certified_poly_gap"], 0)

    def test_i3322_validator_rejects_non_idempotent_projector(self) -> None:
        valid = _sample_i3322_witness()
        bad_a1 = valid.a_specs[0]
        bad_blocks = (
            (bad_a1.blocks[0][0] + 1, bad_a1.blocks[0][1], bad_a1.blocks[0][2]),
        ) + bad_a1.blocks[1:]
        tampered = cf.I3322Witness(
            dim=valid.dim,
            psi_den=valid.psi_den,
            psi_diag=valid.psi_diag,
            a_den=valid.a_den,
            a_specs=(
                cf.BlockProjectorSpec(mode=bad_a1.mode, corner=bad_a1.corner, blocks=bad_blocks),
                valid.a_specs[1],
                valid.a_specs[2],
            ),
            b_den=valid.b_den,
            b_specs=valid.b_specs,
        )
        with self.assertRaises(cf.FalsifierError) as ctx:
            cf.validate_i3322_witness(tampered)
        self.assertIn("idempotent", str(ctx.exception))

    def test_colab_u2_plan_accepts_valid_a100_run(self) -> None:
        plan = cf.validate_falsifier_colab_plan(
            slot="u2",
            session_name="exp-falsifier-u2",
            sku="a100",
            max_cu=12.0,
            ttl_minutes=35,
            requires_fp64=True,
            slot_balance_cu=2400.0,
            pre_existing_sessions=("exp-holo-u2", "exp-debt-purity-u2"),
        )
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["slot"], "u2")
        self.assertEqual(plan["sku"], "a100")

    def test_colab_u2_plan_rejects_fp64_banned_skus_and_cap_breaches(self) -> None:
        # Banned FP64 SKUs (g4, l4, t4) MUST fail closed when requires_fp64=True
        for banned_sku in ("g4", "l4", "t4"):
            with self.assertRaises(CircuitBreakerTrippedError, msg=f"Should reject FP64 on {banned_sku}"):
                cf.validate_falsifier_colab_plan(
                    slot="u2",
                    session_name="exp-falsifier-u2",
                    sku=banned_sku,
                    max_cu=12.0,
                    ttl_minutes=30,
                    requires_fp64=True,
                    slot_balance_cu=2400.0,
                    pre_existing_sessions=("exp-holo-u2",),
                )

        # Wrong slot (u1/u3), protected sibling name, active collision, cap > 12 CU, reserve floor breach
        bad_cases = [
            dict(slot="u1", session_name="exp-falsifier-u2", sku="a100", max_cu=12.0, ttl_minutes=30, requires_fp64=True, slot_balance_cu=2400.0, pre_existing_sessions=()),
            dict(slot="u2", session_name="physproof-ym", sku="a100", max_cu=12.0, ttl_minutes=30, requires_fp64=True, slot_balance_cu=2400.0, pre_existing_sessions=()),
            dict(slot="u2", session_name="exp-falsifier-u2", sku="a100", max_cu=12.0, ttl_minutes=30, requires_fp64=True, slot_balance_cu=2400.0, pre_existing_sessions=("exp-falsifier-u2",)),
            dict(slot="u2", session_name="exp-falsifier-u2", sku="a100", max_cu=15.0, ttl_minutes=30, requires_fp64=True, slot_balance_cu=2400.0, pre_existing_sessions=()),
            dict(slot="u2", session_name="exp-falsifier-u2", sku="a100", max_cu=12.0, ttl_minutes=30, requires_fp64=True, slot_balance_cu=1005.0, pre_existing_sessions=()),
        ]
        for kwargs in bad_cases:
            with self.assertRaises(CircuitBreakerTrippedError):
                cf.validate_falsifier_colab_plan(**kwargs)


class TestExactSnappingAndWitnessNegativeControls(unittest.TestCase):
    """Exact continued-fraction / LLL / stereographic snapping and witness negative controls."""

    def test_continued_fraction_lll_and_stereographic_snapping(self) -> None:
        pi_snap = cf.snap_rational_cf(math.pi, max_denominator=120)
        self.assertEqual(pi_snap, Fraction(355, 113))

        # LLL simultaneous Diophantine approximation
        nums, den = cf.snap_vector_lll([1.0 / 7.0, 3.0 / 7.0, -2.0 / 7.0], max_denominator=16)
        self.assertEqual(den, 7)
        self.assertEqual(nums, [1, 3, -2])

        # Stereographic rational sphere snapping guarantees EXACT sum(p_i^2) == D^2
        vec = [0.6, 0.5, 0.4, 0.3, math.sqrt(1.0 - (0.36 + 0.25 + 0.16 + 0.09))]
        p_int, d_int = cf.snap_unit_vector_stereographic(vec, max_param_den=32)
        self.assertGreater(d_int, 0)
        self.assertEqual(sum(x * x for x in p_int), d_int * d_int)

        # Gaussian-prime Pythagorean pool guarantees EXACT c^2 + s^2 == H^2
        h_val, triples = cf._gaussian_pythagorean_pool(((2, 1), (3, 2), (4, 1)))
        self.assertEqual(h_val, 1105)
        self.assertGreater(len(triples), 30)
        for c_v, s_v in triples:
            self.assertEqual(c_v * c_v + s_v * s_v, h_val * h_val)

    def test_witness_negative_controls_fail_closed(self) -> None:
        # Loewner: commuting PSD pair has no breach
        with self.assertRaises(cf.FalsifierError):
            cf.validate_loewner_witness(
                cf.LoewnerWitness(den=1, a00=1, a01=0, a11=2, b00=2, b01=0, b11=3, vx=1, vy=1)
            )
        # Loewner: non-PSD A rejected
        with self.assertRaises(cf.FalsifierError):
            cf.validate_loewner_witness(
                cf.LoewnerWitness(den=1, a00=1, a01=5, a11=1, b00=3, b01=5, b11=3, vx=1, vy=0)
            )

        # Kirkwood-Dirac: E > I fails POVM check
        valid_kd = _sample_kd_witness()
        with self.assertRaises(cf.FalsifierError):
            cf.validate_kirkwood_dirac_witness(
                cf.KirkwoodDiracWitness(
                    rho_den=valid_kd.rho_den,
                    rho=valid_kd.rho,
                    e_den=valid_kd.e_den,
                    e_mat=(valid_kd.e_den + 2, valid_kd.e_mat[1], valid_kd.e_mat[2]),
                    f_den=valid_kd.f_den,
                    f_mat=valid_kd.f_mat,
                )
            )
        # Kirkwood-Dirac: Tr(rho) != 1 rejected
        with self.assertRaises(cf.FalsifierError):
            cf.validate_kirkwood_dirac_witness(
                cf.KirkwoodDiracWitness(
                    rho_den=7, rho=(5, -3, 3), e_den=8, e_mat=(1, 1, 7), f_den=7, f_mat=(6, 2, 1)
                )
            )

        # Yoshida-4: stable step h = 1 and out-of-window step h = 5/2 rejected
        with self.assertRaises(cf.FalsifierError):
            cf.validate_yoshida4_witness(cf.Yoshida4Witness(h_num=1, h_den=1))
        with self.assertRaises(cf.FalsifierError):
            cf.validate_yoshida4_witness(cf.Yoshida4Witness(h_num=5, h_den=2))

    def test_colab_gpu_script_compiles_and_dispatch_dry_run_is_zero_pii(self) -> None:
        script_fp64 = cf.build_colab_falsifier_gpu_script(use_fp64=True)
        compile(script_fp64, "<u2-gpu-fp64>", "exec")
        self.assertIn('JAX_ENABLE_X64"] = "1"', script_fp64)
        self.assertIn("jnp.float64", script_fp64)

        script_fp32 = cf.build_colab_falsifier_gpu_script(use_fp64=False)
        compile(script_fp32, "<u2-gpu-fp32>", "exec")
        self.assertIn('JAX_ENABLE_X64"] = "0"', script_fp32)
        self.assertIn("jnp.float32", script_fp32)

        # Dry-run breakthrough dispatch succeeds for Class A and is zero-PII
        rec = _clean_class_a_receipt()
        disp = cf.emit_counterexample_breakthrough_dispatch(
            cert_receipt=rec,
            summary="Falsified Loewner square monotonicity with 0-axiom CIC_0 certificate.",
            physics_note="Non-commuting PSD operator order breach.",
            dry_run=True,
        )
        self.assertTrue(disp.get("ok"))
        self.assertEqual(find_pii_or_local_paths(json.dumps(disp, sort_keys=True)), [])

        # Dry-run dispatch refuses unverified Class-C candidate
        rec_c = _clean_class_a_receipt()
        rec_c["epistemic_class"] = "CLASS_C_UNVERIFIED"
        with self.assertRaises(cf.FalsifierError):
            cf.emit_counterexample_breakthrough_dispatch(
                cert_receipt=rec_c,
                summary="Unverified candidate",
                physics_note="Should not dispatch",
                dry_run=True,
            )


@unittest.skipUnless(
    cf.resolve_default_kernel_wasm() is not None and cf.resolve_default_noetheron_wasm() is not None,
    "Requires unmodified nanoda_lib kernel.wasm and noetheron.wasm in sibling physproof-live checkout",
)
class TestConjectureFalsifierKernels(unittest.TestCase):
    """End-to-end 6-stage kernel verification of all 5 zero-shortcut CIC_0 disproofs + 7/7 tamper mutants."""

    def test_all_five_disproofs_and_tamper_battery_six_stages(self) -> None:
        loewner_w = _sample_loewner_witness()
        i3322_w = _sample_i3322_witness()
        kd_w = _sample_kd_witness()
        yoshida_w = _sample_yoshida_witness()
        wh_w = cf.DEFAULT_BELL_WITNESS

        compiled = [
            cf.compile_loewner_disproof(loewner_w),
            cf.compile_i3322_disproof(i3322_w),
            cf.compile_kirkwood_dirac_disproof(kd_w),
            cf.compile_yoshida4_disproof(yoshida_w),
            cf.compile_werner_holevo_disproof(wh_w),
        ]

        domains: set[str] = set()
        loewner_ndjson = ""
        loewner_decl = ""
        with tempfile.TemporaryDirectory(prefix="pp-test-falsifier-") as td:
            out_dir = Path(td)
            for decl, ndjson_text, meta in compiled:
                if meta["conjecture_id"] == "loewner_square_nonmonotone":
                    loewner_ndjson = ndjson_text
                    loewner_decl = decl
                rec = cf.verify_falsification_certificate(
                    conjecture_id=meta["conjecture_id"],
                    domain=meta["domain"],
                    decl_name=decl,
                    ndjson_text=ndjson_text,
                    mm0_claim=meta["mm0_claim"],
                    out_dir=out_dir,
                )
                cf.assert_class_a_promotion_eligible(rec)
                self.assertTrue(rec["zero_nat_shortcuts_ok"])
                self.assertEqual(rec["kernel_primitives_law_checked"], [])
                self.assertEqual(rec["nonzero_nat_literals"], [])
                self.assertEqual(rec["axioms"], [])
                self.assertEqual(rec["quots_used"], [])
                self.assertEqual(rec["opaques_used"], [])
                self.assertEqual(rec["noetheron_bdag_flags"] & cf.NOETHERON_FORBIDDEN_CIC0_FLAGS, 0)
                self.assertLess(rec["raw_bytes"], cf.FALSIFIER_MAX_RAW_BYTES)
                self.assertLess(rec["nanoda_wasm_elapsed_ms"], cf.FALSIFIER_MAX_WASM_MS)
                self.assertLess(rec["noetheron_wasm_elapsed_ms"], cf.FALSIFIER_MAX_WASM_MS)
                if rec["lean_v437_checked"]:
                    self.assertEqual(rec["lean_v437_axioms"], [])
                    expect_rat = meta["conjecture_id"] != "yoshida4_symplectic_stability_breach"
                    self.assertEqual(rec["lean_rat_bridge_verified"], expect_rat)
                domains.add(rec["domain"])

            self.assertEqual(
                domains,
                {"Matrix Analysis", "Quantum Information", "Symplectic Dynamics"},
            )

            mutants = cf.run_tamper_mutant_battery(
                valid_loewner_ndjson=loewner_ndjson,
                valid_loewner_decl=loewner_decl,
                valid_i3322_witness=i3322_w,
                valid_kd_witness=kd_w,
            )
            self.assertEqual(len(mutants), 7)
            self.assertTrue(all(m["killed"] for m in mutants))


if __name__ == "__main__":
    unittest.main()
