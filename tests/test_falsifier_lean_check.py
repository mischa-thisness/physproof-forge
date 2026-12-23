"""Unit & live stock Lean v4.37.0 kernel tests for `forge.falsifier_lean_check`.

`TestFalsifierLeanCheckGuards` is 100% hermetic and NEVER skipped (positive & negative controls
for `guards.guard_mutation`). `TestFalsifierLeanCheckLive` compiles all 4 `ForgeFalsifier`
conjecture disproofs and verifies them end-to-end through stock Lean v4.37.0's C++ kernel
(`CheckClosure.lean`) plus zero-Mathlib `RatFalsifier.lean` (`ℚ` bridge) and a tampered-`natVal`
negative control.
"""
from __future__ import annotations

import json
import re
import unittest
from typing import Any

from campaigns import conjecture_falsifier as cf
from forge.cic0.elab import Elaborator
from forge.falsifier_lean_check import (
    FalsifierLeanCheckError,
    assert_lean_v437_verdict_clean,
    verify_falsifier_closure_with_lean,
)
from forge.lean_check import LEAN_DIR, LEAN_VERSION, STANDARD_AXIOMS, LeanCheckError, locate_lean
from forge.lifted_theory import THEORY_DIR, compiled_theory
from forge.cic0.core import show
from forge.werner_holevo_cic0 import DEFAULT_BELL_WITNESS, compile_werner_holevo_disproof
from guards.pple_receipt import find_pii_or_local_paths
from tests.test_conjecture_falsifier import (
    _sample_i3322_witness,
    _sample_kd_witness,
    _sample_loewner_witness,
    _sample_yoshida_witness,
)

try:
    _LEAN_BIN = locate_lean()
except LeanCheckError:
    _LEAN_BIN = None


def _clean_v437_verdict(decl: str = "ForgeFalsifier.LoewnerSquare.disproved") -> dict[str, Any]:
    return {
        "accepted": True,
        "lean": LEAN_VERSION,
        "lean_version": LEAN_VERSION,
        "axioms": [],
        "bool_universe_parameters": 0,
        "theorem": decl,
        "constants": 186,
        "records": 154,
        "theorems": 62,
        "kernel_ms": 140,
        "statement": "ForgeFalsifier.LoewnerRefutationClaim",
        "rat_bridge_verified": True,
        "rat_axioms": ["Classical.choice", "Quot.sound", "propext"],
    }


def _without_lean_comments(text: str) -> str:
    return re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", text, flags=re.S))


class TestFalsifierLeanCheckGuards(unittest.TestCase):
    """100% hermetic, never-skipped guard controls (for `guards.guard_mutation`)."""

    def test_lean_verdict_guard_accepts_clean_v437_verdict(self) -> None:
        decl = "ForgeFalsifier.LoewnerSquare.disproved"
        verdict = _clean_v437_verdict(decl)
        assert_lean_v437_verdict_clean(verdict, decl)

        # Also accept a closure without Bool (`bool_universe_parameters = None`) and without Rat bridge
        verdict_no_bool = {
            "accepted": True,
            "lean": LEAN_VERSION,
            "axioms": [],
            "bool_universe_parameters": None,
            "theorem": decl,
            "constants": 42,
        }
        assert_lean_v437_verdict_clean(verdict_no_bool, decl)

        # Verify RatFalsifier.lean's CSemi / OrdRing structures match algebra.cic0 field-for-field
        rat_src = _without_lean_comments((LEAN_DIR / "RatFalsifier.lean").read_text(encoding="utf-8"))
        struct_block = rat_src[rat_src.index("structure CSemi") : rat_src.index("private def ratHalf")]
        el = Elaborator()
        el.load((THEORY_DIR / "base.cic0").read_text(encoding="utf-8"))
        before = set(el.env.decls)
        el.load(f"namespace Lifted\n{struct_block}\nend Lifted\n")
        theory = compiled_theory().env.decls
        new_names = [n for n in el.env.decls if n not in before]
        self.assertGreater(len(new_names), 25)
        mismatches = [n for n in new_names if n not in theory or show(el.env.decls[n].type) != show(theory[n].type)]
        self.assertEqual(mismatches, [])

        # Verify zero escape hatches in RatFalsifier.lean and RealFalsifier.lean
        forbidden = (
            r"\bsorry\b",
            r"\badmit\b",
            r"^\s*axiom\b",
            r"\bnative_decide\b",
            r"WithoutChecking",
            r"\bskipKernelTC\b",
            r"\bdoCheck\b",
            r"\bunsafe\s+(def|theorem)\b",
            r"^\s*prelude\b",
            r"\b(implemented_by|extern)\b",
            r"\bset_option\b",
        )
        for fname in ("RatFalsifier.lean", "RealFalsifier.lean"):
            cleaned = _without_lean_comments((LEAN_DIR / fname).read_text(encoding="utf-8"))
            for pat in forbidden:
                self.assertIsNone(re.search(pat, cleaned, re.M), f"{fname} matched forbidden {pat}")

    def test_lean_verdict_guard_rejects_axioms_sorry_wrong_version_and_bool_u(self) -> None:
        decl = "ForgeFalsifier.LoewnerSquare.disproved"

        # 1. accepted != True
        v_rej = _clean_v437_verdict(decl)
        v_rej["accepted"] = False
        with self.assertRaises(FalsifierLeanCheckError):
            assert_lean_v437_verdict_clean(v_rej, decl)

        # 2. Wrong Lean version
        for key in ("lean", "lean_version"):
            v_ver = _clean_v437_verdict(decl)
            v_ver[key] = "4.36.0"
            with self.assertRaises(FalsifierLeanCheckError):
                assert_lean_v437_verdict_clean(v_ver, decl)

        # 3. Non-empty empty-env axioms (including sorryAx / propext)
        for bad_ax in (["sorryAx"], ["propext"], ["Classical.choice"]):
            v_ax = _clean_v437_verdict(decl)
            v_ax["axioms"] = bad_ax
            with self.assertRaises(FalsifierLeanCheckError):
                assert_lean_v437_verdict_clean(v_ax, decl)

        # 4. lean4#17202 universe-polymorphic Bool
        for bad_u in (1, 2, True, False):
            v_u = _clean_v437_verdict(decl)
            v_u["bool_universe_parameters"] = bad_u
            with self.assertRaises(FalsifierLeanCheckError):
                assert_lean_v437_verdict_clean(v_u, decl)

        # 5. Wrong theorem name
        v_thm = _clean_v437_verdict(decl)
        v_thm["theorem"] = "ForgeFalsifier.Other.disproved"
        with self.assertRaises(FalsifierLeanCheckError):
            assert_lean_v437_verdict_clean(v_thm, decl)

        # 6. Zero / negative / bool constant count
        for bad_c in (0, -5, True):
            v_c = _clean_v437_verdict(decl)
            v_c["constants"] = bad_c
            with self.assertRaises(FalsifierLeanCheckError):
                assert_lean_v437_verdict_clean(v_c, decl)

        # 7. Non-standard Rat bridge axioms (sorryAx, Lean.ofReduceBool, custom axiom)
        for bad_rat_ax in (
            ["propext", "sorryAx"],
            ["propext", "Classical.choice", "Quot.sound", "Lean.ofReduceBool"],
            ["RatFalsifier.trust_me"],
        ):
            v_rat = _clean_v437_verdict(decl)
            v_rat["rat_axioms"] = bad_rat_ax
            with self.assertRaises(FalsifierLeanCheckError):
                assert_lean_v437_verdict_clean(v_rat, decl)


@unittest.skipUnless(_LEAN_BIN is not None, f"Requires pinned Lean v{LEAN_VERSION} executable")
class TestFalsifierLeanCheckLive(unittest.TestCase):
    """Live stock Lean v4.37.0 kernel verification of all 5 ForgeFalsifier closures + tamper kill."""

    def test_all_five_falsifier_closures_verified_by_lean_v437_and_rat_bridge(self) -> None:
        cases = (
            ("loewner", cf.compile_loewner_disproof(_sample_loewner_witness()), True),
            ("kirkwood_dirac", cf.compile_kirkwood_dirac_disproof(_sample_kd_witness()), True),
            ("yoshida4", cf.compile_yoshida4_disproof(_sample_yoshida_witness()), False),
            ("i3322", cf.compile_i3322_disproof(_sample_i3322_witness()), True),
            ("werner_holevo_renyi5", compile_werner_holevo_disproof(DEFAULT_BELL_WITNESS), True),
        )
        for label, (decl, ndjson_text, _meta), check_rat in cases:
            with self.subTest(case=label):
                receipt = verify_falsifier_closure_with_lean(
                    ndjson_text,
                    decl,
                    check_rat=check_rat,
                    lean_bin=_LEAN_BIN,
                )
                assert_lean_v437_verdict_clean(receipt, decl)
                self.assertTrue(receipt["accepted"])
                self.assertEqual(receipt["lean_version"], LEAN_VERSION)
                self.assertEqual(receipt["axioms"], [])
                self.assertEqual(receipt["arithmetic_equations"], 0)
                self.assertIn(receipt["bool_universe_parameters"], (0, None))
                self.assertEqual(receipt["theorem"], decl)
                self.assertGreater(receipt["constants"], 0)
                self.assertGreater(receipt["records"], 0)
                self.assertEqual(receipt["rat_bridge_verified"], check_rat)
                if check_rat:
                    self.assertIsNotNone(receipt["rat_axioms"])
                    self.assertTrue(set(receipt["rat_axioms"]) <= STANDARD_AXIOMS)
                else:
                    self.assertIsNone(receipt["rat_axioms"])
                self.assertEqual(find_pii_or_local_paths(json.dumps(receipt, sort_keys=True)), [])

    def test_tampered_witness_in_loewner_ndjson_rejected_fail_closed(self) -> None:
        decl, ndjson_text, _ = cf.compile_loewner_disproof(_sample_loewner_witness())
        tampered_ndjson = cf.tamper_loewner_witness_a_to_b_ndjson(ndjson_text)

        with self.assertRaises(FalsifierLeanCheckError):
            verify_falsifier_closure_with_lean(
                tampered_ndjson,
                decl,
                check_rat=False,
                lean_bin=_LEAN_BIN,
            )

    def test_zero_shortcut_closure_with_empty_audit_targets_accepted(self) -> None:
        el = Elaborator()
        el.load(
            """
            inductive Pos : Type
              | one : Pos
              | xO (p : Pos) : Pos
              | xI (p : Pos) : Pos
            inductive Eq.{u} {α : Sort u} (a : α) : α → Prop
              | refl : Eq a a
            theorem Pos.one_eq : Eq Pos.one Pos.one := Eq.refl
            """
        )
        from forge.cic0.export import export_closure

        ndjson_text = export_closure(el.env, ["Pos.one_eq"])
        receipt = verify_falsifier_closure_with_lean(
            ndjson_text,
            "Pos.one_eq",
            check_rat=False,
            lean_bin=_LEAN_BIN,
        )
        assert_lean_v437_verdict_clean(receipt, "Pos.one_eq")
        self.assertEqual(receipt["arithmetic_equations"], 0)
        self.assertEqual(receipt["axioms"], [])
        self.assertIsNone(receipt["bool_universe_parameters"])


if __name__ == "__main__":
    unittest.main()
