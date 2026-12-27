"""The skeleton bridge records no false success, matches whole words, and finds held-out names by hash."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from forge.sim_bridge import (
    extract_forge_sim_cic0_skeletons,
    extract_system_sim_cic0_skeletons,
    import_skeletons_into_forge_sim,
)
from forge.sim_ledger import HeldOutLeakageError, SimLedger, render_sim_for_optimizer

MODEL = "Gemini Neon (High)"


def _system_sim(path: Path, root_cause: str, *, action: str = "", passed: int = 0) -> Path:
    attempts = [{"action": action, "outcome": {"passed": passed, "fixed": []}}] if action else []
    doc = {
        "schema": "physproof-system-sim/v1",
        "kernel_authority": 0,
        "problems": [{"id": "P1", "root_cause": root_cause, "attempts": attempts}],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class TestSimBridgeHonesty(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _count(self, *args: object, **kwargs: object) -> int:
        path = _system_sim(self.tmp / "s.json", *args, **kwargs)  # type: ignore[arg-type]
        return extract_system_sim_cic0_skeletons(path, policy_model=MODEL)["skeleton_count"]

    def test_only_solved_problems_and_whole_words_select_a_skeleton(self) -> None:
        self.assertEqual(self._count("interval bound for the modular fold"), 0)
        self.assertEqual(self._count("zzz", action="qqq", passed=1), 0)
        self.assertEqual(self._count("module failed to load", action="reload", passed=1), 0)
        self.assertEqual(self._count("p61_mod_reduce", action="reload", passed=1), 1)

    def test_import_is_not_a_solved_target(self) -> None:
        path = _system_sim(self.tmp / "s.json", "interval bound", action="mod fold", passed=1)
        bundle = extract_system_sim_cic0_skeletons(path, policy_model=MODEL)
        ledger = SimLedger(evolve_ids=["t1"])
        import_skeletons_into_forge_sim(bundle, ledger, policy_model=MODEL)
        out = ledger.problems[0]["attempts"][0]["outcome"]
        self.assertEqual((out["passed"], out["total"], out["fixed"]), (0, 0, []))
        self.assertNotIn("passed=1/1", render_sim_for_optimizer(ledger))

    def test_held_out_name_in_a_saved_ledger_is_found_by_its_hash(self) -> None:
        ledger = SimLedger(evolve_ids=["t1"], held_out_ids=["secret_target"])
        staged = ledger.stage_attempt(
            root_cause="interval bound",
            action_summary="same idea as OTHER",
            predicted_targets=["t1"],
            touched_components=["forge/prover_swarm.py"],
            table4_category="inherited_and_extended",
            provenance={"policy_model": MODEL, "lean_version": "4.37.0", "tier": "zero_axiom", "track_id": "x", "round": 1},
        )
        ledger.commit_attempt_outcome(
            attempt_id=staged.attempt_id, passed_targets=["t1"], total=1, observation_summary="solved"
        )
        path = self.tmp / "forge.json"
        ledger.save(path)
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("secret_target", text)  # the file keeps only the hash
        extract_forge_sim_cic0_skeletons(path, policy_model=MODEL)
        path.write_text(text.replace("OTHER", "secret_target"), encoding="utf-8")
        with self.assertRaises(HeldOutLeakageError):
            extract_forge_sim_cic0_skeletons(path, policy_model=MODEL)


if __name__ == "__main__":
    unittest.main()
