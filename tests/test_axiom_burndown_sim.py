"""Unit tests for `campaigns.axiom_burndown_sim` (Real-Corpus Frontier Burndown & Permanent-Sorry Guard)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from campaigns.axiom_burndown_sim import (
    CLASSIFICATION_OPEN_FRONTIER,
    CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL,
    MIN_PROTECTED_PERMANENT_SORRY_MODULES,
    OPEN_MANUSCRIPT_SORRY_MODULES,
    SCHEMA_FRONTIER_BURNDOWN,
    FrontierObligation,
    ProtectedPermanentSorryError,
    assert_not_protected_permanent_sorry,
    build_frontier_burndown_plan,
    classify_frontier_obligation,
    parse_permanent_sorry_registry,
    record_frontier_discharge_outcome,
    scan_real_corpus_frontier,
)
from forge.sim_ledger import KERNEL_AUTHORITY, SimLedger
from guards.model_policy import ModelPolicyViolationError


def _resolve_physproof_checkout() -> Path | None:
    parent = Path(__file__).resolve().parent.parent.parent
    direct = parent / "PhysProof"
    if (direct / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean").is_file():
        return direct
    for cand in sorted(parent.glob("*-PhysProof")):
        if (cand / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean").is_file():
            return cand
    return None


PHYSPROOF_DIR = _resolve_physproof_checkout()

# Every module that keeps a gap on purpose, by name: one dropped, added or swapped fails the test.
REGISTERED_MODULES: frozenset[str] = frozenset(
    {
        "PhysProof.Foundations.Awareness.Sun",
        "PhysProof.Foundations.Cognition.AwarenessBridge",
        "PhysProof.Foundations.Metatheory.ChiangTest",
        "PhysProof.Foundations.Metatheory.CompressionIntelligence",
        "PhysProof.Foundations.Metatheory.GlobalWorkspace",
        "PhysProof.Foundations.Metatheory.HonestGaps",
        "PhysProof.Foundations.Metatheory.LanguageOfThought",
        "PhysProof.Foundations.Metatheory.PvsNPCompiled",
        "PhysProof.Foundations.Metatheory.TaoICM",
        "PhysProof.Foundations.Metatheory.TegmarkIPAM",
    }
)


def _make_synthetic_physproof(root: Path, *, num_perm: int = 12, include_grid_area_law: bool = False) -> None:
    reg = root / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean"
    reg.parent.mkdir(parents=True, exist_ok=True)
    mods = [f"`PhysProof.Foundations.Metatheory.Perm{i}" for i in range(1, num_perm + 1)]
    reg.write_text(
        "meta def permanentSorryModules : List Lean.Name := [\n  " + ",\n  ".join(mods) + "\n]\n",
        encoding="utf-8",
    )
    # Protected permanent sorry (MUST be excluded)
    p1 = root / "PhysProof" / "Foundations" / "Metatheory" / "Perm1.lean"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text("theorem perm_frontier : True := by\n  sorry\n", encoding="utf-8")

    # Non-permanent open sorrys + live axioms
    qft = root / "PhysProof" / "Physics" / "QFT" / "Demo.lean"
    qft.parent.mkdir(parents=True, exist_ok=True)
    qft.write_text(
        "axiom demo_ax_1 : True\n"
        "axiom demo_ax_2 : True\n"
        "theorem open_gap_1 : True := by\n  sorry\n"
        "theorem open_gap_2 : True := by\n  sorry\n"
        "-- sorry in comment must be ignored\n"
        "assert_no_sorry open_gap_1\n",
        encoding="utf-8",
    )
    if include_grid_area_law:
        gal = root / "PhysProof" / "Targets" / "Grid" / "GridAreaLaw.lean"
        gal.parent.mkdir(parents=True, exist_ok=True)
        gal.write_text(
            "theorem uniform_area_law_unconditional : True := by\n  sorry\n",
            encoding="utf-8",
        )


class TestAxiomBurndownSim(unittest.TestCase):
    def test_excludes_protected_permanent_sorrys_and_splits_frontier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _make_synthetic_physproof(repo)
            scan = scan_real_corpus_frontier(repo)
            self.assertEqual(scan["protected_permanent_count"], 12)
            self.assertEqual(scan["excluded_protected_sorry_hits"], 1)
            self.assertEqual(scan["open_sorry_count"], 2)
            self.assertEqual(scan["live_axiom_count"], 2)
            self.assertTrue(
                all("Perm1" not in o.module for o in scan["obligations"])
            )

            sim_p = repo / "frontier_sim.json"
            plan = build_frontier_burndown_plan(
                repo,
                policy_model="Gemini Neon (High)",
                sim_ledger_out=sim_p,
            )
            self.assertEqual(plan["schema"], SCHEMA_FRONTIER_BURNDOWN)
            self.assertEqual(plan["kernel_authority"], KERNEL_AUTHORITY)
            self.assertEqual(plan["stratified_split"]["evolve_count"], 2)
            self.assertEqual(plan["stratified_split"]["held_out_count"], 2)
            self.assertTrue(sim_p.is_file())

    def test_protected_permanent_sorry_guard_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _make_synthetic_physproof(repo)
            protected = parse_permanent_sorry_registry(repo)
            with self.assertRaises(ProtectedPermanentSorryError):
                assert_not_protected_permanent_sorry("PhysProof.Foundations.Metatheory.Perm1", protected)

            ob = FrontierObligation(
                target_id="sorry::PhysProof.Foundations.Metatheory.Perm1::perm_frontier",
                module="PhysProof.Foundations.Metatheory.Perm1",
                rel_path="PhysProof/Foundations/Metatheory/Perm1.lean",
                decl_name="perm_frontier",
                kind="open_sorry",
                domain="Foundations",
                line_no=1,
                stratum="open_sorry:Foundations",
            )
            with self.assertRaises(ProtectedPermanentSorryError):
                record_frontier_discharge_outcome(
                    SimLedger(),
                    obligation=ob,
                    protected_modules=protected,
                    discharged=True,
                    stock_lean_rc=0,
                    root_gates_passed=True,
                    blind_audit_passed=True,
                    cu_consumed=0.01,
                )

    def test_discharge_requires_all_three_kernel_gates_and_neon_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _make_synthetic_physproof(repo)
            protected = parse_permanent_sorry_registry(repo)
            ob = FrontierObligation(
                target_id="sorry::PhysProof.Physics.QFT.Demo::open_gap_1",
                module="PhysProof.Physics.QFT.Demo",
                rel_path="PhysProof/Physics/QFT/Demo.lean",
                decl_name="open_gap_1",
                kind="open_sorry",
                domain="Physics",
                line_no=3,
                stratum="open_sorry:Physics",
            )
            # Missing blind_audit_passed -> must NOT promote discharge!
            ledger = SimLedger()
            res_unverified = record_frontier_discharge_outcome(
                ledger,
                obligation=ob,
                protected_modules=protected,
                discharged=True,
                stock_lean_rc=0,
                root_gates_passed=True,
                blind_audit_passed=False,
                cu_consumed=0.02,
                first_unjustified_step="blind_audit_pending",
            )
            self.assertFalse(res_unverified["verified_discharge"])
            self.assertIsNone(res_unverified["cu_per_discharge"])

            # All 3 gates pass -> verified discharge recorded
            res_ok = record_frontier_discharge_outcome(
                ledger,
                obligation=ob,
                protected_modules=protected,
                discharged=True,
                stock_lean_rc=0,
                root_gates_passed=True,
                blind_audit_passed=True,
                cu_consumed=0.02,
            )
            self.assertTrue(res_ok["verified_discharge"])
            self.assertEqual(res_ok["cu_per_discharge"], 0.02)

            with self.assertRaises(ModelPolicyViolationError):
                build_frontier_burndown_plan(repo, policy_model="flash")

    def test_ten_module_registry_and_grid_area_law_manuscript_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _make_synthetic_physproof(repo, num_perm=10, include_grid_area_law=True)
            protected = parse_permanent_sorry_registry(repo)
            self.assertEqual(len(protected), MIN_PROTECTED_PERMANENT_SORRY_MODULES)
            scan = scan_real_corpus_frontier(repo)
            self.assertEqual(scan["protected_permanent_count"], 10)
            self.assertEqual(scan["excluded_protected_sorry_hits"], 1)
            self.assertEqual(scan["open_manuscript_sorry_count"], 1)
            self.assertEqual(
                scan["open_manuscript_sorry_modules"],
                ["PhysProof.Targets.Grid.GridAreaLaw"],
            )
            by_mod = {o.module: o for o in scan["obligations"] if o.kind == "open_sorry"}
            self.assertEqual(
                by_mod["PhysProof.Targets.Grid.GridAreaLaw"].classification,
                CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL,
            )
            self.assertEqual(
                by_mod["PhysProof.Physics.QFT.Demo"].classification,
                CLASSIFICATION_OPEN_FRONTIER,
            )
            self.assertEqual(
                classify_frontier_obligation("PhysProof.Targets.Grid.GridAreaLaw", "open_sorry"),
                CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL,
            )
            self.assertIn("PhysProof.Targets.Grid.GridAreaLaw", OPEN_MANUSCRIPT_SORRY_MODULES)

    def test_empty_and_tampered_permanent_sorry_registry_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            reg = repo / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean"
            reg.parent.mkdir(parents=True, exist_ok=True)

            # 1. Empty list must fail closed
            reg.write_text("meta def permanentSorryModules : List Lean.Name := []\n", encoding="utf-8")
            with self.assertRaises(ProtectedPermanentSorryError):
                parse_permanent_sorry_registry(repo)

            # 2. Truncated below 10 modules (9 entries) must fail closed
            mods_9 = [f"`PhysProof.Foundations.Metatheory.Perm{i}" for i in range(1, 10)]
            reg.write_text(
                "meta def permanentSorryModules : List Lean.Name := [\n  " + ",\n  ".join(mods_9) + "\n]\n",
                encoding="utf-8",
            )
            with self.assertRaises(ProtectedPermanentSorryError):
                parse_permanent_sorry_registry(repo)

            # 3. Commented-out 10th entry must NOT spoof the count
            reg.write_text(
                "meta def permanentSorryModules : List Lean.Name := [\n  "
                + ",\n  ".join(mods_9)
                + ",\n  -- `PhysProof.Foundations.Metatheory.Perm10\n]\n",
                encoding="utf-8",
            )
            with self.assertRaises(ProtectedPermanentSorryError):
                parse_permanent_sorry_registry(repo)

            # 4. Duplicate entry in an otherwise 10-module registry must fail closed
            mods_10 = [f"`PhysProof.Foundations.Metatheory.Perm{i}" for i in range(1, 11)]
            mods_dup = mods_10 + [mods_10[0]]
            reg.write_text(
                "meta def permanentSorryModules : List Lean.Name := [\n  " + ",\n  ".join(mods_dup) + "\n]\n",
                encoding="utf-8",
            )
            with self.assertRaises(ProtectedPermanentSorryError):
                parse_permanent_sorry_registry(repo)

            # 5. Tampered residual token inside permanentSorryModules must fail closed
            reg.write_text(
                "meta def permanentSorryModules : List Lean.Name := [\n  "
                + ",\n  ".join(mods_10)
                + ",\n  `Bogus.External.Mod\n]\n",
                encoding="utf-8",
            )
            with self.assertRaises(ProtectedPermanentSorryError):
                parse_permanent_sorry_registry(repo)

    def test_scans_real_physproof_checkout_when_present(self) -> None:
        if PHYSPROOF_DIR is None:
            self.skipTest("PhysProof checkout not present locally")
        scan = scan_real_corpus_frontier(PHYSPROOF_DIR)
        self.assertEqual(scan["protected_permanent_count"], 10)
        self.assertEqual(set(scan["protected_permanent_modules"]), REGISTERED_MODULES)
        self.assertEqual(scan["open_sorry_count"], 1)
        self.assertEqual(scan["open_manuscript_sorry_count"], 1)
        self.assertIn("PhysProof.Targets.Grid.GridAreaLaw", scan["open_manuscript_sorry_modules"])
        self.assertEqual(scan["live_axiom_count"], 17)
        protected = set(scan["protected_permanent_modules"])
        self.assertTrue(all(o.module not in protected for o in scan["obligations"] if o.kind == "open_sorry"))


if __name__ == "__main__":
    unittest.main()
