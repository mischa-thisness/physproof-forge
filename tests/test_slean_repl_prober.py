"""Unit and live-elan integration tests for `forge.slean_repl_prober`."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import tempfile
import unittest

from forge.slean_repl_prober import (
    SeedSpec,
    extract_first_decl_name,
    list_installed_elan_toolchains,
    parse_print_axioms_message,
    probe_seed_batch,
    read_framed_json_object,
    resolve_slean_toolchain,
    resolve_stock_lean_version,
)

MOCK_REPL_SCRIPT = r"""
import json, sys

env_counter = 0
buf = []
for line in sys.stdin:
    if not line.strip():
        if not buf:
            continue
        req = json.loads("".join(buf))
        buf = []
        cmd = req.get("cmd", "")
        if "bad_proof" in cmd:
            resp = {"messages": [{"severity": "error", "data": "type mismatch\n  {a : Nat}"}], "env": env_counter}
        elif "by sorry" in cmd:
            env_counter += 1
            resp = {
                "messages": [{"severity": "warning", "data": "declaration uses 'sorry'"}],
                "sorries": [{"goal": "⊢ True"}],
                "env": env_counter,
            }
        elif "#print axioms cic0_smuggle" in cmd:
            resp = {
                "messages": [{"severity": "info", "data": "'cic0_smuggle' depends on axioms: [Classical.choice, propext]"}],
                "env": req.get("env", 0),
            }
        elif "#print axioms custom_ax_thm" in cmd:
            resp = {
                "messages": [{"severity": "info", "data": "'custom_ax_thm' depends on axioms: [MyCustomAxiom, propext]"}],
                "env": req.get("env", 0),
            }
        elif "#print axioms " in cmd:
            d = cmd.split("#print axioms ", 1)[1].strip()
            resp = {
                "messages": [{"severity": "info", "data": f"'{d}' does not depend on any axioms"}],
                "env": req.get("env", 0),
            }
        else:
            env_counter += 1
            resp = {"messages": [], "env": env_counter}
        sys.stdout.write(json.dumps(resp, indent=2) + "\n\n")
        sys.stdout.flush()
    else:
        buf.append(line)
"""


class TestSleanReplProberHermetic(unittest.TestCase):
    def test_framed_json_handles_braces_inside_strings(self) -> None:
        stream = io.StringIO('\n{"messages": [{"severity": "error", "data": "unsolved { x : Nat } }{"}],\n "env": 3}\n\n')
        parsed = read_framed_json_object(stream)
        self.assertEqual(parsed["env"], 3)
        self.assertIn("{ x : Nat }", parsed["messages"][0]["data"])

    def test_decl_extraction_and_axiom_parsing(self) -> None:
        self.assertEqual(extract_first_decl_name("noncomputable theorem foo_bar (x : Nat) : x = x := rfl"), "foo_bar")
        self.assertEqual(parse_print_axioms_message("'t' does not depend on any axioms"), [])
        self.assertEqual(
            parse_print_axioms_message("'t' depends on axioms: [propext, Classical.choice, Quot.sound]"),
            ["propext", "Classical.choice", "Quot.sound"],
        )

    def test_toolchain_resolution_matches_lean_toolchain_without_mutating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            tc_path = root / "lean-toolchain"
            tc_path.write_text("leanprover/lean4:v4.37.0\n", encoding="utf-8")
            self.assertEqual(resolve_stock_lean_version(root), "4.37.0")
            resolved = resolve_slean_toolchain(
                root,
                installed_toolchains=["leanprover/lean4:v4.37.0", "vjeux/slean:v4.37.0-slean.1.7.0"],
            )
            self.assertEqual(resolved, "vjeux/slean:v4.37.0-slean.1.7.0")
            self.assertEqual(tc_path.read_text(encoding="utf-8"), "leanprover/lean4:v4.37.0\n")

    def test_mock_batch_ranks_and_enforces_zero_kernel_authority_and_cic0(self) -> None:
        mock_cmd = [sys.executable, "-u", "-c", MOCK_REPL_SCRIPT]
        seeds = [
            SeedSpec("s_err", "theorem bad_proof : 1 = 2 := rfl"),
            SeedSpec("s_sorry", "theorem s_thm : True := by sorry"),
            SeedSpec("s_custom_ax", "theorem custom_ax_thm : True := trivial"),
            SeedSpec("s_cic0_smuggle", "theorem cic0_smuggle : True := trivial"),
            SeedSpec("s_pure_ok", "theorem pure_thm : 1 + 1 = 2 := rfl"),
        ]
        rep_cic0 = probe_seed_batch(
            imports=["Init"],
            seeds=seeds,
            use_lake=False,
            tier="zero_axiom",
            repl_cmd=mock_cmd,
        )
        self.assertEqual(rep_cic0["kernel_authority"], 0)
        self.assertEqual(rep_cic0["trust_class"], "C_off_kernel_probe")
        self.assertTrue(rep_cic0["requires_stock_lean_verification"])
        self.assertEqual(rep_cic0["accepted_seed_ids"], ["s_pure_ok"])
        self.assertEqual(rep_cic0["ranked_seed_ids"][0], "s_pure_ok")

        # The report reads the same after a round trip through JSON, so no field is a tuple.
        self.assertEqual(json.loads(json.dumps(rep_cic0)), rep_cic0)

        by_id = {v["seed_id"]: v for v in rep_cic0["verdicts"]}
        self.assertFalse(by_id["s_err"]["accepted"])
        self.assertTrue(by_id["s_err"]["has_error"])
        self.assertFalse(by_id["s_sorry"]["accepted"])
        self.assertTrue(by_id["s_sorry"]["has_sorry"])
        self.assertFalse(by_id["s_custom_ax"]["accepted"])
        self.assertIn("MyCustomAxiom", by_id["s_custom_ax"]["disallowed_axioms"])
        self.assertFalse(by_id["s_cic0_smuggle"]["accepted"])
        self.assertIn("Classical.choice", by_id["s_cic0_smuggle"]["disallowed_axioms"])

        # Under standard logic tier, Classical.choice + propext are allowed, while MyCustomAxiom still fails
        rep_std = probe_seed_batch(
            imports=["Init"],
            seeds=[seeds[2], seeds[3]],
            use_lake=False,
            tier="standard",
            repl_cmd=mock_cmd,
        )
        self.assertEqual(rep_std["accepted_seed_ids"], ["s_cic0_smuggle"])


class TestSleanReplProberLiveElan(unittest.TestCase):
    def test_live_slean_repl_if_installed(self) -> None:
        installed = [tc for tc in list_installed_elan_toolchains() if tc.startswith("vjeux/slean:")]
        if not installed:
            self.skipTest("vjeux/slean not installed in local elan")
        slean_tc = sorted(installed)[-1]
        seeds = [
            SeedSpec("seed_bad", "theorem t_bad (n : Nat) : n + 1 = n := rfl"),
            SeedSpec("seed_sorry", "theorem t_sorry (n : Nat) : n = n := by sorry"),
            SeedSpec(
                "seed_classical",
                "theorem t_em (P : Prop) : P ∨ ¬ P := Classical.em P",
            ),
            SeedSpec("seed_cic0_ok", "theorem t_comm_zero (n : Nat) : n + 0 = n := Nat.add_zero n"),
        ]
        rep = probe_seed_batch(
            imports=[],
            seeds=seeds,
            use_lake=False,
            tier="zero_axiom",
            slean_toolchain=slean_tc,
        )
        self.assertEqual(rep["accepted_seed_ids"], ["seed_cic0_ok"])
        by_id = {v["seed_id"]: v for v in rep["verdicts"]}
        self.assertTrue(by_id["seed_bad"]["has_error"])
        self.assertTrue(by_id["seed_sorry"]["has_sorry"])
        self.assertIn("Classical.choice", by_id["seed_classical"]["disallowed_axioms"])
        self.assertEqual(by_id["seed_cic0_ok"]["axioms"], [])


if __name__ == "__main__":
    unittest.main()
