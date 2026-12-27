"""Checks of `tools/export_tauceti_pr.py`: hidden axioms, imports between stacked slices, and what the PR text claims."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import export_tauceti_pr as etp


def _write(root: Path, mod: str, body: str) -> None:
    path = root / etp.mod_to_relpath(mod)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _slice(prefix: str, seeds: list[str], drop: set[str]) -> dict:
    return {
        "target_repo": "TauCetiProject/TauCeti", "roadmap": "Test",
        "target_prefix": prefix, "seed_mods": seeds, "drop_imports": drop,
    }


class TestPurityFirewall(unittest.TestCase):
    def test_hidden_axioms_are_found(self) -> None:
        cases = {
            "attribute": "@[simp] axiom foo : False\n",
            "nested attribute": "@[simp, tag [a]] axiom foo : False\n",
            "open in": "open Nat in axiom foo : False\n",
            "opaque with attribute": "@[irreducible] opaque foo : Nat\n",
            "partial with attribute": "@[inline] partial def foo : Nat := foo\n",
            "line comment": "-- see /- here\naxiom foo : False\n/- end -/\n",
            "string": 'def s := "/-"\naxiom foo : False\ndef t := "-/"\n',
            "raw string": 'def s := r"\\"\naxiom foo : False\ndef t := r"\\"\n',
            "quote character": "def q := '\"'\naxiom foo : False\ndef r := '\"'\n",
            "comment as a space": "axiom/- -/foo : False\n",
            "comment that never ends": "/- open\naxiom foo : False\n",
        }
        for name, src in cases.items():
            with self.subTest(name):
                self.assertTrue(etp.check_source_purity("M", src))

    def test_words_in_comments_strings_and_names_are_no_axiom(self) -> None:
        src = (
            "/- axiom a : False /- nested -/ axiom b : False -/\n-- axiom c : False\n"
            'def s := "axiom d : False"\ntheorem axiom_free (h\' : True) : True := h\'\n#print axioms axiom_free\n'
        )
        self.assertEqual(etp.check_source_purity("M", src), [])


class TestStackedSlices(unittest.TestCase):
    def _export(self, root: Path, presets: dict, pid: str) -> dict:
        cfg = presets[pid]
        with mock.patch.object(etp, "PRESET_SLICES", presets):
            return etp.transpile_slice(slice_id=pid, physproof_dir=root, out_dir=root / "out", **cfg)

    def test_import_from_an_earlier_slice_gets_its_new_name(self) -> None:
        presets = {
            "a": _slice("TauCeti.Core", ["PhysProof.X.Small", "PhysProof.X.Big"], set()),
            "b": _slice("TauCeti.Top", ["PhysProof.Y.User"], {"PhysProof.X.Small", "PhysProof.X.Big"}),
        }
        big = "".join(f"theorem t{i} (n : Nat) : n + 0 = n := by\n" + "  skip\n" * 8 + "  rfl\n\n" for i in range(90))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root, "PhysProof.X.Small", "theorem s : True := trivial\n")
            _write(root, "PhysProof.X.Big", big)
            _write(root, "PhysProof.Y.User", "import PhysProof.X.Small\nimport PhysProof.X.Big\ntheorem u : True := s\n")
            first, second = self._export(root, presets, "a"), self._export(root, presets, "b")
            self.assertTrue(first["ok"] and second["ok"], (first, second))
            last = {f["source_module"]: f["target_module"] for f in first["files"]}  # the last part of each module
            self.assertTrue(last["PhysProof.X.Big"].endswith("Part2"), last)
            text = (root / "out" / "b" / second["files"][0]["relpath"]).read_text(encoding="utf-8")
            self.assertEqual(etp.extract_imports(text), [last["PhysProof.X.Small"], last["PhysProof.X.Big"]])

    def test_import_that_no_slice_exports_is_an_error(self) -> None:
        presets = {"b": _slice("TauCeti.Top", ["PhysProof.Y.User"], {"PhysProof.X.Small"})}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root, "PhysProof.X.Small", "theorem s : True := trivial\n")
            _write(root, "PhysProof.Y.User", "import PhysProof.X.Small\ntheorem u : True := s\n")
            rep = self._export(root, presets, "b")
            self.assertFalse(rep["ok"])
            self.assertIn("[UNMAPPED-IMPORT]", rep["errors"][0])


class TestPullRequestText(unittest.TestCase):
    def test_claims_only_what_was_checked(self) -> None:
        for steps, answer in ((40, "checked"), (77, "declined")):
            with self.subTest(steps), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _write(root, "PhysProof.X.M", "theorem t : True := by\n" + "  skip\n" * steps + "  trivial\n")
                rep = etp.transpile_slice(
                    slice_id="s", physproof_dir=root, out_dir=root / "out", **_slice("TauCeti.X", ["PhysProof.X.M"], set())
                )
                self.assertTrue(rep["ok"], rep)
                text = (root / "out" / "s" / "PR_DESCRIPTION.md").read_text(encoding="utf-8")
                self.assertIn(f"- Q5 Proofs of at most 50 lines: {answer}", text)
                self.assertIn("- Q1 Mathlib duplicates: declined — not checked", text)
                self.assertIn("in open PRs: declined — not checked", text)


if __name__ == "__main__":
    unittest.main()
