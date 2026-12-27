"""Checks of `tools/build_dossier_prepackets.py`: definitions behind indirect imports, cut signatures, too large cones."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import build_dossier_prepackets as bdp


def _tables(sources: dict[str, str]):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for mod, src in sources.items():
            path = root / (mod.replace(".", "/") + ".lean")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(src, encoding="utf-8")
        mods, _, imports, decls, ast, _ = bdp._build_all_module_tables(root, None)
    return mods, imports, decls, ast


def _cone(mods: list[str], depths: dict[str, int]) -> dict:
    return {
        "cone_id": "cone_001", "coverage_tier": "standard", "band": "B1", "modules": mods,
        "depth_min": min(depths[m] for m in mods), "depth_max": max(depths[m] for m in mods),
    }


CHAIN = {
    "PhysProof.A": "def fooBarBaz : Nat := 1\n",
    "PhysProof.B": "import PhysProof.A\n",
    "PhysProof.C": "import PhysProof.B\ndef quxDef : Nat := fooBarBaz + 1\n",
    "PhysProof.T": "import PhysProof.C\ntheorem top : quxDef = 2 := rfl\n",
}


class TestTransitiveDefs(unittest.TestCase):
    def test_definition_behind_an_indirect_import_is_included(self) -> None:
        _, imports, decls, _ = _tables(CHAIN)
        found = bdp.slice_transitive_defs(["PhysProof.T"], imports, decls)
        self.assertEqual([d["name"] for d in found["transitive_data_defs"]], ["quxDef", "fooBarBaz"])
        self.assertEqual(found["truncated_defs"], 0)

    def test_definition_left_out_by_the_hop_limit_is_counted(self) -> None:
        _, imports, decls, _ = _tables(CHAIN)
        found = bdp.slice_transitive_defs(["PhysProof.T"], imports, decls, max_hops=2)
        self.assertEqual([d["name"] for d in found["transitive_data_defs"]], ["quxDef"])
        self.assertEqual(found["truncated_defs"], 1)


class TestTables(unittest.TestCase):
    def test_imports_survive_the_compact_form_of_large_data(self) -> None:
        big = "".join(
            f"private def tree{i} : Tree := .bisect 1 (.bisect 2 " + ".accept 3 " * 60 + ")\n" for i in range(60)
        )
        proofs = "".join(f"theorem long{i} : {'True ∧ ' * 150}True := by simp\n" for i in range(70))
        src = "import PhysProof.A\n" + big + proofs
        _, imports, _, ast = _tables({"PhysProof.A": "", "PhysProof.Cert": src})
        self.assertTrue(ast["PhysProof.Cert"]["elision_receipts"])
        self.assertEqual(imports["PhysProof.Cert"], ["PhysProof.A"])


class TestPackets(unittest.TestCase):
    def test_long_signatures_are_whole_or_marked(self) -> None:
        claim = " ∧ ".join(["1 = 1"] * 60) + " ∧ 2 = 2"
        _, imports, decls, ast = _tables({
            "PhysProof.A": f"theorem long : {claim} := by simp\n",
            "PhysProof.T": "import PhysProof.A\ntheorem top : True := trivial\n",
        })
        cone = _cone(["PhysProof.T"], {"PhysProof.T": 1})
        whole, meta = bdp._render_cone_context_markdown(cone, ast, decls, imports)
        self.assertIn(claim, whole)
        cut, _ = bdp._render_cone_context_markdown(cone, ast, decls, imports, max_tokens=meta["estimated_tokens"] - 1)
        self.assertNotIn(claim, cut)
        self.assertIn("[cut: 260 of ", cut)

    def test_too_large_cone_is_split_without_cycles(self) -> None:
        sources = {"PhysProof.M0": "theorem t0 : True := trivial\n"}
        for i in range(1, 6):
            sources[f"PhysProof.M{i}"] = f"import PhysProof.M{i - 1}\n" + "".join(
                f"theorem t{i}_{j} : {j} + 0 = {j} := rfl\n" for j in range(40)
            )
        mods, imports, decls, ast = _tables(sources)
        depths = bdp.compute_import_depths(mods, imports)
        cone = _cone(mods, depths)
        _, meta = bdp._render_cone_context_markdown(cone, ast, decls, imports)
        cap = meta["estimated_tokens"] * 3 // 4
        parts = bdp._render_cone_or_halves(cone, depths, ast, decls, imports, max_tokens=cap)
        cones = [c for c, _, _ in parts]
        self.assertEqual([c["cone_id"] for c in cones], ["cone_001a", "cone_001b"])
        self.assertEqual(sorted(m for c in cones for m in c["modules"]), mods)
        self.assertTrue(all(m["estimated_tokens"] <= cap for _, _, m in parts))
        self.assertTrue(bdp.verify_quotient_dag_acyclic(cones, imports)[0])
        with self.assertRaises(bdp.PacketTooLargeError):
            bdp._render_cone_or_halves(cone, depths, ast, decls, imports, max_tokens=50)


    def test_single_module_over_the_cap_gets_marked_definitions(self) -> None:
        steps = "".join(f"    have h{i} : {i} = {i} := rfl\n" for i in range(200))
        _, imports, decls, ast = _tables({
            "PhysProof.A": f"def bigDef : Nat → Nat\n  | 0 => by\n{steps}    exact 0\n  | n => n + 77\n",
            "PhysProof.T": "import PhysProof.A\ntheorem top : bigDef 0 = 0 := rfl\n",
        })
        cone = _cone(["PhysProof.T"], {"PhysProof.T": 1})
        text, meta = bdp._render_cone_context_markdown(cone, ast, decls, imports, max_tokens=300)
        self.assertEqual((meta["defs_without_tactic_blocks"], meta["truncated_defs"]), (1, 0))
        self.assertIn("| 0 => by /* tactic block omitted */\n  | n => n + 77", text)
        self.assertIn("tactic blocks omitted and marked in 1", text)
        _, meta = bdp._render_cone_context_markdown(cone, ast, decls, imports)
        self.assertEqual(meta["defs_without_tactic_blocks"], 0)


class TestDossiers(unittest.TestCase):
    def test_broken_dossier_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pp" / "PhysProof").mkdir(parents=True)
            (root / "pp" / "PhysProof" / "A.lean").write_text("theorem t : True := trivial\n", encoding="utf-8")
            data = root / "live" / "public" / "data"
            data.mkdir(parents=True)
            for name in ("env-manifest.json", "tags.json"):
                (data / name).write_text("{}", encoding="utf-8")
            (root / "live" / "dossiers").mkdir()
            (root / "live" / "dossiers" / "a.json").write_text('{"module": "PhysProof.A', encoding="utf-8")
            argv = ["x", "--physproof-dir", str(root / "pp"), "--live-dir", str(root / "live"), "--out-dir", str(root / "out")]
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Unreadable dossier a.json"):
                    bdp.main()
                (root / "live" / "dossiers" / "a.json").write_text(json.dumps({"module": "PhysProof.A"}), encoding="utf-8")
                self.assertEqual(bdp.main(), 0)


if __name__ == "__main__":
    unittest.main()
