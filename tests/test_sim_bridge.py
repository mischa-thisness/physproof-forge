"""Unit tests for `forge.sim_bridge` (Bidirectional SystemSIM <-> ForgeSIM CIC_0 Skeleton Bridge)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from forge.sim_bridge import (
    SCHEMA_SIM_BRIDGE,
    extract_forge_sim_cic0_skeletons,
    extract_system_sim_cic0_skeletons,
    import_skeletons_into_forge_sim,
)
from forge.sim_ledger import (
    KERNEL_AUTHORITY,
    HeldOutLeakageError,
    SimFirewallError,
    SimLedger,
    partition_evolve_heldout,
)
from guards.model_policy import ModelPolicyViolationError


def _write_sample_system_sim(path: Path, *, touched: list[str] | None = None) -> None:
    doc = {
        "schema": "physproof-system-sim/v1",
        "kernel_authority": 0,
        "problems": [
            {
                "id": "P1",
                "root_cause": "P61 modular fold and BitVec constant-time ct_select64 synthesis",
                "attempts": [
                    {
                        "attempt_id": "P1-A1",
                        "action": "Add constructive BitVec mask/select and p61_mod_reduce fold skeleton",
                        "observation": "Verified 7/7 RV64IM constant-time kernels with bounded interval wcet",
                        "touched_components": touched if touched is not None else ["campaigns/pqc_superopt_swarm.py"],
                        "outcome": {"fixed": ["ct_select64", "p61_mod_reduce"], "passed": 7, "total": 7},
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


class TestSimBridge(unittest.TestCase):
    def test_bidirectional_system_and_forge_skeleton_bridge(self) -> None:
        split = partition_evolve_heldout([("T_EV_1", "zero_axiom"), ("T_HO_1", "zero_axiom")])
        ledger = SimLedger.from_split(split)

        with tempfile.TemporaryDirectory() as td:
            sys_path = Path(td) / "system_sim.json"
            forge_path = Path(td) / "forge_sim.json"
            _write_sample_system_sim(sys_path)

            bundle = extract_system_sim_cic0_skeletons(sys_path, policy_model="Gemini Neon (High)")
            self.assertEqual(bundle["schema"], SCHEMA_SIM_BRIDGE)
            self.assertEqual(bundle["kernel_authority"], KERNEL_AUTHORITY)
            self.assertGreaterEqual(bundle["skeleton_count"], 3)

            receipt = import_skeletons_into_forge_sim(bundle, ledger, policy_model="Gemini Neon (High)")
            self.assertEqual(receipt["kernel_authority"], 0)
            self.assertGreaterEqual(len(receipt["imported_skeleton_ids"]), 3)
            # The import itself solves nothing; the reverse bridge needs a target that was really solved.
            staged = ledger.stage_attempt(
                root_cause="Missing monotone interval bound lemma",
                action_summary="Chain Nat.mul_le_mul_left with Nat.add_le_add",
                predicted_targets=list(split.evolve_ids),
                touched_components=["forge/prover_swarm.py"],
                table4_category="inherited_and_extended",
                provenance={
                    "policy_model": "Gemini Neon (High)",
                    "lean_version": "4.37.0",
                    "tier": "zero_axiom",
                    "track_id": "T3_sim_bridge",
                    "round": 1,
                },
                stratum="zero_axiom",
            )
            ledger.commit_attempt_outcome(
                attempt_id=staged.attempt_id,
                passed_targets=list(split.evolve_ids),
                total=1,
                observation_summary="Solved",
            )
            ledger.save(forge_path)

            # Reverse bridge ForgeSIM -> SystemSIM must never leak held-out IDs
            rev_bundle = extract_forge_sim_cic0_skeletons(
                forge_path,
                held_out_ids=split.held_out_ids,
                policy_model="Gemini Neon (XHigh)",
            )
            self.assertEqual(rev_bundle["direction"], "forge_sim_to_system_sim")
            self.assertGreaterEqual(rev_bundle["skeleton_count"], 1)
            for ho in split.held_out_ids:
                self.assertNotIn(ho, json.dumps(rev_bundle))

            # An export that would contain a held-out ID is refused. Only fixed text and matched keywords get into it.
            exported_word = rev_bundle["skeletons"][0]["matched_keywords"][0]
            with self.assertRaisesRegex(HeldOutLeakageError, "bridge export"):
                extract_forge_sim_cic0_skeletons(forge_path, held_out_ids=[exported_word], policy_model="Gemini Neon (XHigh)")

    def test_rejects_tcb_paths_heldout_leak_and_sub_neon_models(self) -> None:
        split = partition_evolve_heldout([("T_EV_1", "zero_axiom"), ("T_HO_1", "zero_axiom")])
        ledger = SimLedger.from_split(split)

        with tempfile.TemporaryDirectory() as td:
            bad_sys = Path(td) / "bad_tcb_system_sim.json"
            _write_sample_system_sim(bad_sys, touched=["metal/tcb/stage0-lrat-check/src/lib.rs"])
            with self.assertRaises(SimFirewallError):
                extract_system_sim_cic0_skeletons(bad_sys, policy_model="Gemini Neon (High)")

            good_sys = Path(td) / "good_system_sim.json"
            _write_sample_system_sim(good_sys)
            with self.assertRaises(ModelPolicyViolationError):
                extract_system_sim_cic0_skeletons(good_sys, policy_model="flash")

            bundle = extract_system_sim_cic0_skeletons(good_sys, policy_model="Gemini Neon (High)")
            # Inject held-out ID into bundle -> must fail closed on import
            ho0 = split.held_out_ids[0]
            bundle["skeletons"][0]["description"] = f"Leaky reference to {ho0}"
            with self.assertRaises(HeldOutLeakageError):
                import_skeletons_into_forge_sim(bundle, ledger, policy_model="Gemini Neon (High)")


if __name__ == "__main__":
    unittest.main()
