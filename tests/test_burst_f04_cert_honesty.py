"""Certificates and receipts of five campaigns must not claim more than their checks prove."""
from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from campaigns import crsi_sim_bakeoff as bakeoff
from campaigns import magic_polytope_cert as magic
from campaigns.lyapunov_swingup_discovery import (
    emit_lean4_frontier_cert,
    load_embedded_frontier_bundle,
    verify_acrobot_global_energy_pumping,
    verify_frontier_system_payload,
)
from forge.bdag_exporter import export_ndjson_to_bdag
from forge.nanoda_fastpath import locate_kernel, run_nanoda_kernel
from forge.prover_swarm import partition_benchmark_targets
from guards.magic_farkas_guard import MagicFarkasGuardError
from tests.test_crsi_sim_bakeoff import _mock_remote_eval


class TestBakeoffClaims(unittest.TestCase):
    def test_receipt_says_that_no_model_ran_and_the_prune_gain_is_built_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "sim.json"
            receipt = bakeoff.build_bakeoff_sim_and_receipt(
                remote_eval=_mock_remote_eval(bakeoff.build_remote_bakeoff_payload()), sim_ledger_out=ledger
            )
            attempts = [a for p in json.loads(ledger.read_text())["problems"] for a in p["attempts"]]
        progression = receipt["evolve_progression"]
        self.assertTrue(progression["rule9_gain_is_built_in"])
        self.assertIn("legacy_bloat_wrap", progression["rule9_unpruned_only_probes"])
        self.assertNotIn("cic0_decide", progression["rule9_unpruned_only_probes"])
        self.assertFalse([k for k in receipt["blind_heldout_one_shot"] if "neon" in k])
        self.assertEqual(len(attempts), 6)
        for attempt in attempts:
            self.assertIn("no model call", attempt["action"])

    def test_canary_rejects_a_hard_coded_variable_name(self) -> None:
        real = bakeoff.synthesize_target_agnostic_candidates

        def hard_coded(target, scaffold_id):
            return [(cid, "by exact foo a b h x y p") for cid, _ in real(target, scaffold_id)]

        self.assertTrue(bakeoff.run_alpha_blindness_canary()["parity_ok"])
        with mock.patch.object(bakeoff, "synthesize_target_agnostic_candidates", hard_coded):
            canary = bakeoff.run_alpha_blindness_canary()
        self.assertFalse(canary["parity_ok"])
        self.assertTrue(all(d["candidate_ids_match"] for d in canary["details"]))

    def test_unpruned_only_probes_come_from_the_rules(self) -> None:
        split = partition_benchmark_targets()
        with mock.patch.object(bakeoff, "synthesize_target_agnostic_candidates", lambda t, s: [("same", "rfl")]):
            self.assertEqual(bakeoff.unpruned_only_rule_ids(split), set())


class TestLyapunovCoverageAndHandoff(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = copy.deepcopy(load_embedded_frontier_bundle()["systems"]["acrobot_hybrid4d"])
        self.energy = self.payload["global_energy_pumping"]

    def test_hole_hidden_by_a_duplicate_tile_is_rejected(self) -> None:
        self.assertTrue(verify_acrobot_global_energy_pumping(self.energy)["ok"])
        self.energy["tiles"][0] = list(self.energy["tiles"][1])
        res = verify_acrobot_global_energy_pumping(self.energy)
        self.assertEqual(res["violations"], ["overlapping_tiles:1"])

    def test_energy_basin_must_be_the_verified_upright_sublevel(self) -> None:
        good = verify_frontier_system_payload(self.payload)
        self.assertTrue(good["ok"], good["violations"])
        self.assertFalse(good["global_energy_pumping"]["handoff_v_upper_recomputed"])
        self.energy.update(handoff_v_upper_q20=10**11, upright_sublevel_c_q20=10**12)
        bad = verify_frontier_system_payload(self.payload)
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["global_energy_pumping"]["handoff_inside_upright_basin"])

    def test_emitted_lean_names_what_it_does_not_prove(self) -> None:
        src = emit_lean4_frontier_cert(self.payload, include_full_tree_def=False)
        self.assertIn("The other leaves of the 981-leaf tree\nare not replayed in this file", src)
        self.assertIn("cover the energy domain is checked only in Python", src)


class TestMagicBoundsAndFlags(unittest.TestCase):
    def test_dual_bounds_are_computed(self) -> None:
        bounds = {s.cert_id: magic.full_rom_lower_bound(s) for s in magic.default_magic_certificate_specs()}
        self.assertEqual(
            bounds,
            {
                "magic_1q_t": Fraction(45, 26),
                "magic_1q_h": Fraction(24, 17),
                "magic_2q_cs": Fraction(11, 5),
                "magic_3q_ccz": Fraction(23, 9),
            },
        )

    def test_stated_value_below_the_bound_is_refused(self) -> None:
        spec = replace(magic.default_magic_certificate_specs()[0], full_rom_exact_value=1.5)
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(MagicFarkasGuardError, "below the dual bound"):
            magic.generate_magic_polytope_receipt(Path(td), specs=[spec])

    @unittest.skipUnless(shutil.which("node"), "node is needed to run the harness")
    def test_missing_flags_export_is_not_reported_as_no_flags(self) -> None:
        # (module (memory 1) + noetheron_input_ptr, noetheron_digest_ptr, noetheron_verify_bdag; all return 0)
        def section(sid: int, body: bytes) -> bytes:
            return bytes([sid, len(body)]) + body

        def export(name: str, kind: int, idx: int) -> bytes:
            return bytes([len(name)]) + name.encode() + bytes([kind, idx])

        exports = (
            export("memory", 2, 0)
            + export("noetheron_input_ptr", 0, 0)
            + export("noetheron_digest_ptr", 0, 0)
            + export("noetheron_verify_bdag", 0, 1)
        )
        body = bytes([4, 0, 0x41, 0, 0x0B])
        wasm = (
            b"\0asm\x01\0\0\0"
            + section(1, bytes([2, 0x60, 0, 1, 0x7F, 0x60, 2, 0x7F, 0x7F, 1, 0x7F]))
            + section(3, bytes([2, 0, 1]))
            + section(5, bytes([1, 0, 1]))
            + bytes([7, len(exports) + 1, 4]) + exports
            + section(10, bytes([2]) + body + body)
        )
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "x.wasm").write_bytes(wasm)
            (Path(td) / "x.bdag").write_bytes(b"data")
            res = magic.run_noetheron_wasm_check(Path(td) / "x.bdag", Path(td) / "x.wasm")
        self.assertEqual((res["rc"], res["flags"], res["ok"]), (0, -1, False), res)

    def test_noetheron_accepts_a_proof_that_the_kernel_rejects(self) -> None:
        """Why the receipts say `noetheron_checks_proof: False`."""
        try:
            _, kwasm = locate_kernel(None)
            nwasm = magic.locate_noetheron_wasm(None)
        except Exception:
            self.skipTest("Local kernel.wasm or noetheron.wasm unavailable in isolated stage")
        spec = magic.default_magic_certificate_specs()[0]
        with tempfile.TemporaryDirectory() as td:
            _, target, dual_y, vertices = magic._projected_spec_data(spec)
            cert = magic.compile_and_verify_cic0_certificate(
                cert_id="t", theorem_short_name="t", vertices=vertices, target_num=target,
                target_den=spec.target_den, dual_y=dual_y, bound_b=spec.cert_bound_b,
                bound_abs=spec.cert_bound_abs, out_dir=Path(td),
            )
            self.assertIs(cert["noetheron_checks_proof"], False)
            path = Path(td) / cert["ndjson_gz_filename"]
            lines = gzip.decompress(path.read_bytes()).decode().splitlines()
            idx = max(i for i, line in enumerate(lines) if "thm" in json.loads(line))
            row = json.loads(lines[idx])
            row["thm"]["value"] = row["thm"]["type"]  # the statement is not a proof of itself
            lines[idx] = json.dumps(row, sort_keys=True, separators=(",", ":"))
            text = "\n".join(lines) + "\n"
            path.write_bytes(gzip.compress(text.encode(), mtime=0))
            bdag = Path(td) / "false.bdag"
            bdag.write_bytes(export_ndjson_to_bdag(path, mode="full")[0])
            self.assertTrue(magic.run_noetheron_wasm_check(bdag, nwasm)["ok"])
            try:
                report = run_nanoda_kernel(text, cert["decl"], kernel_wasm_path=kwasm).get("report") or {}
            except Exception:
                report = {}
            self.assertIsNot(report.get("proves_target"), True)


if __name__ == "__main__":
    unittest.main()
