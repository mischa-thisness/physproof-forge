"""The silicon fuzz campaign: mutant anchors, and what happens to a run that finds a disagreement."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from campaigns import metal_smt_silicon_fuzz as fuzz

# The shared lines of `pp_ct_mul_ctrl` and the newer `pp_q411_mac_ctrl` in physproof_soc.v.
TWO_CONTROLLERS = """\
module pp_ct_mul_ctrl ();
    assign op_ct_mul = (op_is_mul | op_is_mac61);
    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);
    assign at_final_cycle = (cycle_cnt == 2'h3);
    assign early_exit_en = 1'h0;
    assign mul_done = (mul_busy & at_final_cycle);
    assign mul_stall = (mul_busy & (~mul_done));
    assign next_cycle_cnt = (mul_stall ? (cycle_cnt + 2'h1) : 2'h0);
endmodule
module pp_q411_mac_ctrl ();
    assign mac_busy = (rst_n & op_valid);
    assign at_final_cycle = (cycle_cnt == 2'h3);
    assign early_exit_en = 1'h0;
    assign mac_done = (mac_busy & at_final_cycle);
endmodule
"""


# The shared lines of `pp_mac61_unit` and the newer `pp_mac61_seq` in physproof_soc.v.
TWO_MAC61_MODULES = """\
module pp_mac61_unit ();
    assign k1_m = (k1 & 64'h1FFFFFFFFFFFFFFF);
    assign k2_m = (k2 & 64'h1FFFFFFFFFFFFFFF);
    assign msg_m = (msg & 64'h1FFFFFFFFFFFFFFF);
    assign k1_128 = {64'd0, k1_m};
    assign k2_128 = {64'd0, k2_m};
    assign msg_128 = {64'd0, msg_m};
    assign prod = ((k1_128 * msg_128) + k2_128);
    assign lo1 = {3'd0, prod[60:0]};
    assign hi1 = prod[124:61];
    assign s1 = (lo1 + hi1);
    assign lo2 = (s1 & 64'h1FFFFFFFFFFFFFFF);
    assign hi2 = (s1 >> 61);
    assign s2 = (lo2 + hi2);
    assign ge_p61 = (s2 >= 64'h1FFFFFFFFFFFFFFF);
    assign tag_out = (ge_p61 ? (s2 - 64'h1FFFFFFFFFFFFFFF) : s2);
    assign verify_ok = (tag_out == expected_tag);
endmodule
module pp_mac61_seq ();
    assign k1_m = (k1 & 64'h1FFFFFFFFFFFFFFF);
    assign k2_m = (k2 & 64'h1FFFFFFFFFFFFFFF);
    assign msg_m = (msg & 64'h1FFFFFFFFFFFFFFF);
    assign is_s1 = (step == 3'h1);
endmodule
"""


class TestAnchors(unittest.TestCase):
    def test_multiplier_mutants_hit_only_their_own_module(self) -> None:
        specs = [s for s in fuzz.RTL_MUTATION_SPECS if s.module_name == "pp_ct_mul_ctrl"]
        _, other = TWO_CONTROLLERS.split("module pp_q411_mac_ctrl", 1)
        for spec in specs:
            with self.subTest(spec.mutant_id):
                self.assertEqual(TWO_CONTROLLERS.count(spec.anchor), 1)
                mutated = TWO_CONTROLLERS.replace(spec.anchor, spec.replacement)
                self.assertNotEqual(mutated, TWO_CONTROLLERS)
                self.assertTrue(mutated.endswith(other))

    def test_mac61_unit_mutants_hit_only_pp_mac61_unit_not_seq(self) -> None:
        specs = [s for s in fuzz.RTL_MUTATION_SPECS if s.module_name == "pp_mac61_unit"]
        _, other = TWO_MAC61_MODULES.split("module pp_mac61_seq", 1)
        for spec in specs:
            with self.subTest(spec.mutant_id):
                self.assertEqual(TWO_MAC61_MODULES.count(spec.anchor), 1)
                mutated = TWO_MAC61_MODULES.replace(spec.anchor, spec.replacement)
                self.assertNotEqual(mutated, TWO_MAC61_MODULES)
                self.assertTrue(mutated.endswith(other))


class TestDisagreementIsKept(unittest.TestCase):
    def _run_fuzz_step(self, fuzzer_exit: int) -> subprocess.CompletedProcess[str]:
        """Run the real fuzz step of the remote script with a fuzzer that ends with `fuzzer_exit`."""
        script = fuzz._build_remote_execution_script(1_000_000, "0x1")
        step = script[script.index('echo "[4/5]') : script.index('echo "[5/5]')]
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "metal" / "target" / "release" / "examples" / "lane3_differential_fuzz"
            exe.parent.mkdir(parents=True)
            exe.write_text(f"#!/bin/sh\nexit {fuzzer_exit}\n", encoding="utf-8")
            exe.chmod(0o755)
            return subprocess.run(
                ["bash", "-c", f"set -euo pipefail\nCORES=1\n{step}\necho WENT_ON"],
                cwd=td,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_remote_script_goes_on_after_a_finding_but_not_after_a_crash(self) -> None:
        for code, goes_on in ((0, True), (2, True), (101, False)):
            with self.subTest(code):
                proc = self._run_fuzz_step(code)
                self.assertEqual("WENT_ON" in proc.stdout, goes_on, proc.stderr)
                self.assertEqual(proc.returncode, 0 if goes_on else code)

    def test_refused_run_is_written_next_to_the_receipt(self) -> None:
        smt = {"soundness_disagreements": 1, "disagreement_witnesses": [{"rng_state_hex": "0x5"}]}

        def refuse(**_kwargs: object) -> None:
            raise fuzz.MetalFuzzGuardError("Soundness disagreement detected")

        args = ["--execute", "--no-stream", "--gcp-config", "ultra-tertiary", "--verified-credits-usd", "50"]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "receipt.json"
            with (
                mock.patch.object(fuzz, "stage_clean_campaign_tarball", lambda *_a: {}),
                mock.patch.object(fuzz, "run_gcp_spot_campaign", lambda **_k: {"metal_smt": smt}),
                mock.patch.object(fuzz, "assemble_verified_receipt", refuse),
                mock.patch.object(fuzz, "exit_on_sigterm", lambda: None),
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(fuzz.MetalFuzzGuardError):
                    fuzz.main([*args, "--out-json", str(out)])
                with self.assertRaises(fuzz.MetalFuzzGuardError):
                    fuzz.main(args)
            self.assertFalse(out.exists())
            kept = json.loads((Path(td) / "receipt.refused.json").read_text(encoding="utf-8"))
        self.assertEqual(kept["run_result"]["metal_smt"], smt)
        self.assertIn("rng_state_hex", err.getvalue())


if __name__ == "__main__":
    unittest.main()
