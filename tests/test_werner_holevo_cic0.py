"""Hermetic guard & 6-stage multi-kernel tests for Werner-Holevo d=3 Renyi-5 pure-CIC_0 disproof."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge import werner_holevo_cic0
from forge.lean_check import LeanCheckError
from forge.nanoda_fastpath import resolve_default_kernel_wasm
from forge.werner_holevo_cic0 import (
    CONJECTURE_ID,
    DEFAULT_BELL_WITNESS,
    KERNEL_AUTHORITY,
    THEORY_DIR,
    WERNER_HOLEVO_DECL,
    WERNER_HOLEVO_MAX_RAW_BYTES,
    WERNER_HOLEVO_MAX_WASM_MS,
    WernerHolevoError,
    WernerHolevoWitness,
    assert_zero_nat_shortcuts,
    compile_werner_holevo_disproof,
    resolve_default_noetheron_wasm,
    run_werner_holevo_tamper_mutants,
    snap_werner_holevo_from_gpu,
    validate_werner_holevo_witness,
    verify_werner_holevo_certificate,
)
from guards.pple_receipt import find_pii_or_local_paths


_KERNEL_WASM = resolve_default_kernel_wasm()
_NOETHERON_WASM = resolve_default_noetheron_wasm()
_HAS_WASM_KERNELS = bool(
    _KERNEL_WASM is not None
    and _KERNEL_WASM.is_file()
    and _NOETHERON_WASM is not None
    and _NOETHERON_WASM.is_file()
    and shutil.which("node")
)


def _export_nat_add_fixture() -> str:
    """Compile a tiny valid NDJSON closure that uses native `Nat.add` (from `base.cic0`)."""
    el = Elaborator()
    el.load((THEORY_DIR / "base.cic0").read_text(encoding="utf-8"))
    el.load((THEORY_DIR / "algebra.cic0").read_text(encoding="utf-8"))
    return export_closure(el.env, ["Lifted.natSemi"])


def _synthetic_deaccelerated_ndjson() -> str:
    """Synthesize a minimal valid NDJSON closure declaring an unverified `Nat.gcd` primitive."""
    lines = [
        {"meta": {"format": {"version": "3.1.0"}}},
        {"in": 1, "str": {"pre": 0, "str": "Nat"}},
        {"in": 2, "str": {"pre": 1, "str": "zero"}},
        {"in": 3, "str": {"pre": 1, "str": "succ"}},
        {"in": 4, "str": {"pre": 1, "str": "gcd"}},
        {"in": 5, "str": {"pre": 0, "str": "n"}},
        {"il": 1, "succ": 0},
        {"ie": 0, "sort": 1},
        {"ie": 1, "const": {"name": 1, "us": []}},
        {"ie": 2, "forallE": {"name": 5, "type": 1, "body": 1, "binderInfo": "default"}},
        {"ie": 3, "bvar": 0},
        {"ie": 4, "lam": {"name": 5, "type": 1, "body": 3, "binderInfo": "default"}},
        {
            "inductive": {
                "types": [
                    {
                        "name": 1,
                        "levelParams": [],
                        "type": 0,
                        "numParams": 0,
                        "numIndices": 0,
                        "all": [1],
                        "ctors": [2, 3],
                        "numNested": 0,
                        "isRec": True,
                        "isUnsafe": False,
                        "isReflexive": False,
                    }
                ],
                "ctors": [
                    {
                        "name": 2,
                        "levelParams": [],
                        "type": 1,
                        "induct": 1,
                        "cidx": 0,
                        "numParams": 0,
                        "numFields": 0,
                        "isUnsafe": False,
                    },
                    {
                        "name": 3,
                        "levelParams": [],
                        "type": 2,
                        "induct": 1,
                        "cidx": 1,
                        "numParams": 0,
                        "numFields": 1,
                        "isUnsafe": False,
                    },
                ],
                "recs": [],
            }
        },
        {"def": {"name": 4, "levelParams": [], "type": 2, "value": 4, "hints": "opaque", "safety": "safe"}},
    ]
    return "\n".join(json.dumps(r, separators=(",", ":")) for r in lines) + "\n"


def _synthetic_nonzero_natval_ndjson() -> str:
    """Synthesize a minimal NDJSON closure containing a non-zero `natVal` literal (`42`)."""
    lines = [
        {"meta": {"format": {"version": "3.1.0"}}},
        {"in": 1, "str": {"pre": 0, "str": "Nat"}},
        {"in": 2, "str": {"pre": 1, "str": "zero"}},
        {"in": 3, "str": {"pre": 1, "str": "succ"}},
        {"in": 4, "str": {"pre": 0, "str": "fortyTwo"}},
        {"in": 5, "str": {"pre": 0, "str": "n"}},
        {"il": 1, "succ": 0},
        {"ie": 0, "sort": 1},
        {"ie": 1, "const": {"name": 1, "us": []}},
        {"ie": 2, "forallE": {"name": 5, "type": 1, "body": 1, "binderInfo": "default"}},
        {"ie": 3, "natVal": "42"},
        {
            "inductive": {
                "types": [
                    {
                        "name": 1,
                        "levelParams": [],
                        "type": 0,
                        "numParams": 0,
                        "numIndices": 0,
                        "all": [1],
                        "ctors": [2, 3],
                        "numNested": 0,
                        "isRec": True,
                        "isUnsafe": False,
                        "isReflexive": False,
                    }
                ],
                "ctors": [
                    {
                        "name": 2,
                        "levelParams": [],
                        "type": 1,
                        "induct": 1,
                        "cidx": 0,
                        "numParams": 0,
                        "numFields": 0,
                        "isUnsafe": False,
                    },
                    {
                        "name": 3,
                        "levelParams": [],
                        "type": 2,
                        "induct": 1,
                        "cidx": 1,
                        "numParams": 0,
                        "numFields": 1,
                        "isUnsafe": False,
                    },
                ],
                "recs": [],
            }
        },
        {"def": {"name": 4, "levelParams": [], "type": 1, "value": 3, "hints": "opaque", "safety": "safe"}},
    ]
    return "\n".join(json.dumps(r, separators=(",", ":")) for r in lines) + "\n"


class TestWernerHolevoGuards(unittest.TestCase):
    """100% hermetic fail-closed guard tests (never skipped; mutation-test anchors)."""

    def test_validator_accepts_entangled_bell_breach_and_snaps_gpu(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)

        meta = validate_werner_holevo_witness(DEFAULT_BELL_WITNESS, p=5)
        self.assertEqual(meta["conjecture_id"], CONJECTURE_ID)
        self.assertEqual(meta["norm_sq"], 3)
        self.assertEqual(Fraction(meta["tr_yp_num"], meta["tr_yp_den"]), Fraction(43, 10368))
        self.assertEqual(Fraction(meta["single_copy_sq_num"], meta["single_copy_sq_den"]), Fraction(1, 256))
        self.assertEqual(Fraction(meta["excess_num"], meta["excess_den"]), Fraction(5, 20736))
        self.assertEqual(meta["scaled_threshold"], 972)
        self.assertEqual(meta["scaled_tr_m5"], 1032)
        self.assertGreater(meta["scaled_tr_m5"], meta["scaled_threshold"])

        # GPU noisy Bell candidate snaps cleanly to exact sign-flipped Bell witness
        snapped = snap_werner_holevo_from_gpu(
            {"w": [0.5772, 0.008, -0.011, 0.003, -0.5768, 0.009, -0.004, 0.002, 0.5775]}
        )
        self.assertEqual(snapped.w, (1, 0, 0, 0, -1, 0, 0, 0, 1))
        meta_snap = validate_werner_holevo_witness(snapped, p=5)
        self.assertEqual(Fraction(meta_snap["tr_yp_num"], meta_snap["tr_yp_den"]), Fraction(43, 10368))

        # Non-Bell tilted entangled witness also strictly breaches 1/256
        tilted = WernerHolevoWitness(w=(4, 0, 0, 0, 4, 0, 0, 0, 3))
        meta_tilt = validate_werner_holevo_witness(tilted, p=5)
        self.assertEqual(meta_tilt["norm_sq"], 41)
        self.assertGreater(
            Fraction(meta_tilt["tr_yp_num"], meta_tilt["tr_yp_den"]),
            Fraction(1, 256),
        )

    def test_validator_rejects_product_state_and_p2_multiplicative(self) -> None:
        # Separable product state |00> achieves exactly 1/256 (no breach)
        with self.assertRaises(WernerHolevoError):
            validate_werner_holevo_witness(WernerHolevoWitness(w=(1, 0, 0, 0, 0, 0, 0, 0, 0)), p=5)

        # Renyi-2 regime is multiplicative: Tr(Y^2) = 1/6 <= (1/2)^2 = 1/4
        with self.assertRaises(WernerHolevoError):
            validate_werner_holevo_witness(DEFAULT_BELL_WITNESS, p=2)

        # Renyi-6 breaches (1/32)^2 numerically, so it specifically tests the `p != 5` gate
        with self.assertRaises(WernerHolevoError):
            validate_werner_holevo_witness(DEFAULT_BELL_WITNESS, p=6)

        # Zero vector, wrong arity, bool entries, and bad GPU payloads fail closed
        with self.assertRaises(WernerHolevoError):
            validate_werner_holevo_witness(WernerHolevoWitness(w=(0,) * 9), p=5)
        with self.assertRaises(WernerHolevoError):
            validate_werner_holevo_witness(WernerHolevoWitness(w=(1, 0, 0)), p=5)
        with self.assertRaises(WernerHolevoError):
            snap_werner_holevo_from_gpu({"w": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
        with self.assertRaises(WernerHolevoError):
            snap_werner_holevo_from_gpu({"w": [float("nan")] * 9})

    def test_zero_nat_shortcut_guard_accepts_binary_closure(self) -> None:
        decl, ndjson_text, _ = compile_werner_holevo_disproof(DEFAULT_BELL_WITNESS)
        self.assertEqual(decl, WERNER_HOLEVO_DECL)
        self.assertLess(len(ndjson_text.encode("utf-8")), WERNER_HOLEVO_MAX_RAW_BYTES)

        # Compiled zero-shortcut binary Pos/BNat/ZInt closure MUST pass with zero law_checked/deaccelerated
        prim_report = assert_zero_nat_shortcuts(ndjson_text)
        self.assertEqual(prim_report["law_checked"], [])
        self.assertEqual(prim_report["deaccelerated"], [])
        self.assertEqual(prim_report["nonzero_nat_literals"], [])
        self.assertFalse(prim_report["string_literals"])

    def test_zero_nat_shortcut_guard_rejects_nat_shortcuts_and_literals(self) -> None:
        # Closure referencing native `Nat.add`/`Nat.mul` (`Lifted.natSemi`) MUST be rejected
        nat_add_ndjson = _export_nat_add_fixture()
        with self.assertRaises(WernerHolevoError) as ctx_law:
            assert_zero_nat_shortcuts(nat_add_ndjson)
        self.assertIn("native Nat shortcuts", str(ctx_law.exception))

        # Closure declaring unverified `Nat.gcd` primitive MUST be rejected
        with self.assertRaises(WernerHolevoError) as ctx_deacc:
            assert_zero_nat_shortcuts(_synthetic_deaccelerated_ndjson())
        self.assertIn("unverified Nat primitives", str(ctx_deacc.exception))

        # Closure containing non-zero `natVal` literal ("42") MUST be rejected
        with self.assertRaises(WernerHolevoError) as ctx_lit:
            assert_zero_nat_shortcuts(_synthetic_nonzero_natval_ndjson())
        self.assertIn("non-zero natVal literals", str(ctx_lit.exception))


class TestWernerHolevoKernels(unittest.TestCase):
    """End-to-end 6-stage kernel verification (nanoda_lib + noetheron + mm0/LPR + Lean v4.37.0)."""

    @unittest.skipUnless(_HAS_WASM_KERNELS, "kernel.wasm / noetheron.wasm / node required")
    def test_werner_holevo_renyi5_full_six_stage_kernel_verification(self) -> None:
        decl, ndjson_text, meta = compile_werner_holevo_disproof(DEFAULT_BELL_WITNESS)
        self.assertEqual(decl, WERNER_HOLEVO_DECL)

        with tempfile.TemporaryDirectory(prefix="pp-wh-test-") as td:
            out_dir = Path(td)
            receipt = verify_werner_holevo_certificate(
                decl_name=decl,
                ndjson_text=ndjson_text,
                mm0_claim=meta["mm0_claim"],
                out_dir=out_dir,
                kernel_wasm_path=_KERNEL_WASM,
                noetheron_wasm_path=_NOETHERON_WASM,
                check_lean=True,
                require_lean=False,
            )
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.ndjson.gz").is_file())
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.bdag").is_file())
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.mm0").is_file())
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.mmb").is_file())
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.cnf").is_file())
            self.assertTrue((out_dir / f"{CONJECTURE_ID}.lpr").is_file())

        self.assertEqual(receipt["epistemic_class"], "CLASS_A_KERNEL_VERIFIED")
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertTrue(receipt["ndjson_pin_zero_axiom_ok"])
        self.assertTrue(receipt["kernel_primitives_ok"])
        self.assertTrue(receipt["zero_nat_shortcuts_ok"])
        self.assertEqual(receipt["kernel_primitives_law_checked"], [])
        self.assertEqual(receipt["kernel_primitives_deaccelerated"], [])
        self.assertEqual(receipt["axioms"], [])
        self.assertEqual(receipt["quots_used"], [])
        self.assertEqual(receipt["opaques_used"], [])
        self.assertLess(receipt["raw_bytes"], WERNER_HOLEVO_MAX_RAW_BYTES)
        self.assertLess(receipt["nanoda_wasm_elapsed_ms"], WERNER_HOLEVO_MAX_WASM_MS)
        self.assertEqual(receipt["noetheron_bdag_flags"], 0)
        self.assertLess(receipt["noetheron_wasm_elapsed_ms"], WERNER_HOLEVO_MAX_WASM_MS)
        self.assertEqual(len(receipt["noetheron_h_sig_blake3"]), 64)
        self.assertGreater(receipt["mmb_bytes"], 0)
        self.assertGreaterEqual(receipt["lpr_lines"], 1)
        self.assertTrue(receipt["lean_checked"])
        self.assertEqual(receipt["lean_axioms"], [])
        self.assertEqual(find_pii_or_local_paths(json.dumps(receipt, sort_keys=True)), [])

    @unittest.skipUnless(_HAS_WASM_KERNELS, "kernel.wasm / noetheron.wasm / node required")
    def test_rejection_by_lean_is_an_error_and_missing_lean_is_stated(self) -> None:
        decl, ndjson_text, meta = compile_werner_holevo_disproof(DEFAULT_BELL_WITNESS)
        certificate = {"decl_name": decl, "ndjson_text": ndjson_text, "mm0_claim": meta["mm0_claim"]}
        lean = mock.Mock(return_value=Path("lean"))
        refuse = mock.Mock(side_effect=LeanCheckError("Lean's kernel REJECTED it"))
        with mock.patch.multiple(werner_holevo_cic0, locate_lean=lean, verify_closure_with_lean=refuse):
            with self.assertRaisesRegex(WernerHolevoError, "REJECTED"):
                verify_werner_holevo_certificate(**certificate)
        lean.side_effect = LeanCheckError("no Lean found")
        with mock.patch.multiple(werner_holevo_cic0, locate_lean=lean, verify_closure_with_lean=refuse):
            receipt = verify_werner_holevo_certificate(**certificate)
        self.assertEqual((receipt["lean_checked"], receipt["lean_skip_reason"]), (False, "Lean v4.37.0 not installed"))

    @unittest.skipUnless(_HAS_WASM_KERNELS, "kernel.wasm / noetheron.wasm / node required")
    def test_werner_holevo_tamper_mutants_killed_and_tilted_witness_verifies(self) -> None:
        decl, ndjson_text, _ = compile_werner_holevo_disproof(DEFAULT_BELL_WITNESS)
        mutants = run_werner_holevo_tamper_mutants(
            valid_ndjson=ndjson_text,
            valid_decl=decl,
            kernel_wasm_path=_KERNEL_WASM,
            noetheron_wasm_path=_NOETHERON_WASM,
        )
        self.assertEqual(len(mutants), 3)
        for m in mutants:
            self.assertTrue(m["killed"], f"Mutant survived: {m}")
        # Confirm tamper mutant #3 genuinely reached nanoda_lib kernel.wasm
        m3 = next(m for m in mutants if m["mutant_id"] == "tamper_wh_ndjson_and_spoof_axiom")
        self.assertIn("nanoda_lib kernel.wasm REJECTED", m3["reason"])

        # Non-Bell tilted entangled witness also passes full Wasm verification under caps
        tilted = WernerHolevoWitness(w=(4, 0, 0, 0, 4, 0, 0, 0, 3))
        t_decl, t_ndjson, t_meta = compile_werner_holevo_disproof(tilted)
        t_receipt = verify_werner_holevo_certificate(
            decl_name=t_decl,
            ndjson_text=t_ndjson,
            mm0_claim=t_meta["mm0_claim"],
            kernel_wasm_path=_KERNEL_WASM,
            noetheron_wasm_path=_NOETHERON_WASM,
            check_lean=False,
        )
        self.assertEqual(t_receipt["axioms"], [])
        self.assertEqual(t_receipt["noetheron_bdag_flags"], 0)
        self.assertEqual(t_receipt["kernel_primitives_law_checked"], [])
        self.assertLess(t_receipt["raw_bytes"], WERNER_HOLEVO_MAX_RAW_BYTES)
        self.assertLess(t_receipt["nanoda_wasm_elapsed_ms"], WERNER_HOLEVO_MAX_WASM_MS)


if __name__ == "__main__":
    unittest.main()
