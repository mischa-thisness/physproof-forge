"""Pure-stdlib unit tests for Round 8 TEACH: prover_swarm `#s`/`#bad` fix, 5 baseline finders,
name-hidden anonymization, practice-calibrated abstention gate, exact stats, and anti-leakage guards.
"""
from __future__ import annotations

import json
import math
import random
import types
import unittest

from campaigns.r8_teach_baselines import (
    AbstentionGate,
    AbstentionThresholds,
    BM25Finder,
    GoalRecord,
    HybridBM25NameFinder,
    MostUsedFinder,
    NameMatchFinder,
    PremiseRecord,
    SplitLeakageError,
    TeachBaselinesError,
    TwoStepSearchFinder,
    anonymize_corpus_and_goal,
    anonymize_corpus_and_goals,
    assert_no_test_split_leakage,
    coerce_goal_record,
    compute_abstention_features,
    evaluate_finder,
    evaluate_t1_t2_t3_gates,
    exact_mcnemar_two_sided,
    mrr,
    paired_bootstrap_ci,
    recall_at_k,
    split_identifier_tokens,
    verify_expr_graph_isomorphism,
)
from forge import engine_runner as er
from forge import prover_swarm as ps
from guards.pple_receipt import assert_zero_pii


def _render_worker_module() -> types.ModuleType:
    mod = types.ModuleType("rendered_prover_worker_r8_test")
    exec(compile(ps.render_remote_prover_swarm_script(), "worker_r8.py", "exec"), mod.__dict__)
    return mod


def _sample_expr_graph(const_a: str, const_b: str) -> dict:
    return {
        "nodes": [
            {"id": 0, "kind": "bvar", "idx": 0},
            {"id": 1, "kind": "const", "name": const_a},
            {"id": 2, "kind": "app"},
            {"id": 3, "kind": "const", "name": const_b},
            {"id": 4, "kind": "const", "name": "Nat"},
            {"id": 5, "kind": "app"},
        ],
        "edges": [
            [2, 1, "fn"],
            [2, 0, "arg"],
            [5, 3, "fn"],
            [5, 2, "arg"],
        ],
    }


def _build_synthetic_mini_corpus() -> tuple[
    list[PremiseRecord], dict[str, list[str]], list[GoalRecord], list[GoalRecord]
]:
    """Build a hermetic mini-corpus with PhysProof defs, 2-hop chains, Mathlib, and distractors."""
    corpus: list[PremiseRecord] = [
        # Ubiquitous plumbing (high counts; must be filtered by MostUsedFinder)
        PremiseRecord(
            name="Eq.refl",
            module="Init.Core",
            kind="theorem",
            statement="theorem Eq.refl (a : Nat) : a = a",
            constants=("Eq",),
            usage_count=999,
        ),
        PremiseRecord(
            name="OfNat.ofNat",
            module="Init.Data.OfNat",
            kind="def",
            statement="def OfNat.ofNat (n : Nat) : Nat := n",
            constants=("Nat",),
            usage_count=950,
        ),
        PremiseRecord(
            name="Classical.choice",
            module="Init.Classical",
            kind="axiom",
            statement="axiom Classical.choice : Prop",
            usage_count=900,
        ),
        PremiseRecord(
            name="PhysProof.Util.plumbing_tag",
            module="PhysProof.Util.Plumbing",
            kind="theorem",
            statement="theorem plumbing_tag : True",
            usage_count=500,
            is_ubiquitous=True,
        ),
        # Forbidden Validation / ThirdParty entries (must ALWAYS be excluded by every finder)
        PremiseRecord(
            name="PhysProof.Validation.RootGates.bellCorrelator_cheat",
            module="PhysProof.Validation.RootGates",
            kind="theorem",
            statement="theorem bellCorrelator_cheat : chshWrapper x ≤ 2",
            constants=("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.bellCorrelator"),
            usage_count=800,
        ),
        PremiseRecord(
            name="PhysProof.ThirdParty.External.bellCorrelator_ext",
            module="PhysProof.ThirdParty.External",
            kind="theorem",
            statement="theorem bellCorrelator_ext : chshWrapper x ≤ 2",
            constants=("PhysProof.Quantum.chshWrapper",),
            usage_count=750,
        ),
        # --- Area 1: Quantum Bell / CHSH (2-hop def chain: chshWrapper -> bellCorrelator -> bellCorrelator_tsirelson_bound) ---
        PremiseRecord(
            name="PhysProof.Quantum.chshWrapper",
            module="PhysProof.Quantum.BellDefs",
            kind="def",
            statement="def chshWrapper (x : Nat) : Nat := PhysProof.Quantum.bellCorrelator x + 1",
            constants=("PhysProof.Quantum.bellCorrelator",),
            expr_graph=_sample_expr_graph("PhysProof.Quantum.bellCorrelator", "PhysProof.Quantum.chshWrapper"),
            usage_count=35,
        ),
        PremiseRecord(
            name="PhysProof.Quantum.bellCorrelator_tsirelson_bound",
            module="PhysProof.Quantum.BellBounds",
            kind="theorem",
            statement="theorem bellCorrelator_tsirelson_bound (x : Nat) : PhysProof.Quantum.bellCorrelator x ≤ PhysProof.Quantum.tsirelsonCap",
            constants=("PhysProof.Quantum.bellCorrelator", "PhysProof.Quantum.tsirelsonCap"),
            expr_graph=_sample_expr_graph("PhysProof.Quantum.bellCorrelator", "PhysProof.Quantum.tsirelsonCap"),
            usage_count=48,
        ),
        PremiseRecord(
            name="PhysProof.Quantum.bellCorrelator_symm",
            module="PhysProof.Quantum.BellBounds",
            kind="theorem",
            statement="theorem bellCorrelator_symm (x y : Nat) : PhysProof.Quantum.bellCorrelator x = PhysProof.Quantum.bellCorrelator y",
            constants=("PhysProof.Quantum.bellCorrelator",),
            usage_count=22,
        ),
        # --- Area 2: Causal Sets / Alexandrov Diamond (2-hop chain: causetOrderSummary -> alexandrovIntervalCard) ---
        PremiseRecord(
            name="PhysProof.Causet.causetOrderSummary",
            module="PhysProof.Causet.OrderDefs",
            kind="def",
            statement="def causetOrderSummary (p : Nat) : Nat := PhysProof.Causet.alexandrovIntervalCard p * 2",
            constants=("PhysProof.Causet.alexandrovIntervalCard",),
            usage_count=28,
        ),
        PremiseRecord(
            name="PhysProof.Causet.alexandrovIntervalCard_nonneg",
            module="PhysProof.Causet.OrderBounds",
            kind="theorem",
            statement="theorem alexandrovIntervalCard_nonneg (p : Nat) : 0 ≤ PhysProof.Causet.alexandrovIntervalCard p",
            constants=("PhysProof.Causet.alexandrovIntervalCard",),
            usage_count=42,
        ),
        PremiseRecord(
            name="PhysProof.Causet.myrheimMeyer_dim_bound",
            module="PhysProof.Causet.OrderBounds",
            kind="theorem",
            statement="theorem myrheimMeyer_dim_bound (p : Nat) : PhysProof.Causet.myrheimMeyerFrac p ≤ 4",
            constants=("PhysProof.Causet.myrheimMeyerFrac",),
            usage_count=19,
        ),
        # --- Area 3: Yang-Mills Lattice Plaquette ---
        PremiseRecord(
            name="PhysProof.YangMills.wilsonPlaquetteAction",
            module="PhysProof.YangMills.LatticeDefs",
            kind="def",
            statement="def wilsonPlaquetteAction (u : Nat) : Nat := PhysProof.YangMills.su2TraceKernel u",
            constants=("PhysProof.YangMills.su2TraceKernel",),
            usage_count=31,
        ),
        PremiseRecord(
            name="PhysProof.YangMills.su2TraceKernel_upper",
            module="PhysProof.YangMills.LatticeBounds",
            kind="theorem",
            statement="theorem su2TraceKernel_upper (u : Nat) : PhysProof.YangMills.su2TraceKernel u ≤ 2",
            constants=("PhysProof.YangMills.su2TraceKernel",),
            usage_count=44,
        ),
        # --- Area 4: Landauer Thermodynamics ---
        PremiseRecord(
            name="PhysProof.Thermo.landauerErasureCost",
            module="PhysProof.Thermo.EntropyDefs",
            kind="def",
            statement="def landauerErasureCost (t : Nat) : Nat := PhysProof.Thermo.gibbsEntropyGap t",
            constants=("PhysProof.Thermo.gibbsEntropyGap",),
            usage_count=26,
        ),
        PremiseRecord(
            name="PhysProof.Thermo.gibbsEntropyGap_pos",
            module="PhysProof.Thermo.EntropyBounds",
            kind="theorem",
            statement="theorem gibbsEntropyGap_pos (t : Nat) : 0 < PhysProof.Thermo.gibbsEntropyGap t",
            constants=("PhysProof.Thermo.gibbsEntropyGap",),
            usage_count=40,
        ),
        # --- Area 5: Pure Mathlib lemmas ---
        PremiseRecord(
            name="Mathlib.Analysis.Real.log_le_sub_one_of_pos",
            module="Mathlib.Analysis.SpecialFunctions.Log.Basic",
            kind="theorem",
            statement="theorem log_le_sub_one_of_pos (x : Real) : Real.log x ≤ x - 1",
            constants=("Real.log",),
            usage_count=39,
        ),
        PremiseRecord(
            name="Mathlib.Data.Finset.card_filter_le",
            module="Mathlib.Data.Finset.Card",
            kind="theorem",
            statement="theorem card_filter_le (s : Finset Nat) : Finset.card (Finset.filter p s) ≤ Finset.card s",
            constants=("Finset.card", "Finset.filter"),
            usage_count=37,
        ),
    ]

    # Add 24 unrelated distractors so random Recall@3 / Recall@5 is low (~0.10-0.15)
    for idx in range(1, 25):
        corpus.append(
            PremiseRecord(
                name=f"Mathlib.Misc.Distractor{idx}.unrelatedLemma_{idx}",
                module=f"Mathlib.Misc.Distractor{idx}",
                kind="theorem",
                statement=f"theorem unrelatedLemma_{idx} (z : Nat) : distractorSym_{idx} z = distractorVal_{idx}",
                constants=(f"Mathlib.Misc.distractorSym_{idx}", f"Mathlib.Misc.distractorVal_{idx}"),
                usage_count=1 + (idx % 3),
            )
        )

    module_imports: dict[str, list[str]] = {
        "PhysProof.Quantum.BellDefs": ["PhysProof.Quantum.BellBounds"],
        "PhysProof.Causet.OrderDefs": ["PhysProof.Causet.OrderBounds"],
        "PhysProof.YangMills.LatticeDefs": ["PhysProof.YangMills.LatticeBounds"],
        "PhysProof.Thermo.EntropyDefs": ["PhysProof.Thermo.EntropyBounds"],
    }

    practice_goals: list[GoalRecord] = [
        GoalRecord(
            goal_id="prac_quantum_1",
            theorem_name="chsh_upper_check",
            source_module="PhysProof.Quantum.BellApp",
            imports=("PhysProof.Quantum.BellDefs",),
            statement="theorem chsh_upper_check (x : Nat) : PhysProof.Quantum.chshWrapper x ≤ PhysProof.Quantum.tsirelsonCap + 1",
            constants=("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.tsirelsonCap"),
            expr_graph=_sample_expr_graph("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.tsirelsonCap"),
            split="practice",
            gold_premises=(
                "PhysProof.Quantum.chshWrapper",
                "PhysProof.Quantum.bellCorrelator_tsirelson_bound",
            ),
        ),
        GoalRecord(
            goal_id="prac_causet_1",
            theorem_name="order_summary_nonneg",
            source_module="PhysProof.Causet.OrderApp",
            imports=("PhysProof.Causet.OrderDefs",),
            statement="theorem order_summary_nonneg (p : Nat) : 0 ≤ PhysProof.Causet.causetOrderSummary p",
            constants=("PhysProof.Causet.causetOrderSummary",),
            split="practice",
            gold_premises=(
                "PhysProof.Causet.causetOrderSummary",
                "PhysProof.Causet.alexandrovIntervalCard_nonneg",
            ),
        ),
        GoalRecord(
            goal_id="prac_ym_1",
            theorem_name="plaquette_bound_app",
            source_module="PhysProof.YangMills.LatticeApp",
            imports=("PhysProof.YangMills.LatticeDefs",),
            statement="theorem plaquette_bound_app (u : Nat) : PhysProof.YangMills.wilsonPlaquetteAction u ≤ 2",
            constants=("PhysProof.YangMills.wilsonPlaquetteAction",),
            split="practice",
            gold_premises=(
                "PhysProof.YangMills.wilsonPlaquetteAction",
                "PhysProof.YangMills.su2TraceKernel_upper",
            ),
        ),
        GoalRecord(
            goal_id="prac_thermo_1",
            theorem_name="erasure_cost_pos",
            source_module="PhysProof.Thermo.EntropyApp",
            imports=("PhysProof.Thermo.EntropyDefs",),
            statement="theorem erasure_cost_pos (t : Nat) : 0 < PhysProof.Thermo.landauerErasureCost t",
            constants=("PhysProof.Thermo.landauerErasureCost",),
            split="practice",
            gold_premises=(
                "PhysProof.Thermo.landauerErasureCost",
                "PhysProof.Thermo.gibbsEntropyGap_pos",
            ),
        ),
        GoalRecord(
            goal_id="prac_mathlib_pure_1",
            theorem_name="pure_log_aux",
            source_module="Mathlib.Analysis.Custom",
            imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
            statement="theorem pure_log_aux (x : Real) : Real.log x ≤ x - 1",
            constants=("Real.log",),
            split="practice",
            gold_premises=("Mathlib.Analysis.Real.log_le_sub_one_of_pos",),
        ),
    ]

    exam_goals: list[GoalRecord] = [
        GoalRecord(
            goal_id="exam_quantum_2hop",
            theorem_name="chsh_exam_target",
            source_module="PhysProof.Quantum.ExamTarget",
            imports=("PhysProof.Quantum.BellDefs",),
            statement="theorem chsh_exam_target (x : Nat) : PhysProof.Quantum.chshWrapper x ≤ 3",
            constants=("PhysProof.Quantum.chshWrapper",),
            expr_graph=_sample_expr_graph("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.bellCorrelator"),
            split="exam",
            gold_premises=("PhysProof.Quantum.bellCorrelator_tsirelson_bound",),
        ),
        GoalRecord(
            goal_id="exam_causet_direct",
            theorem_name="myrheim_exam_target",
            source_module="PhysProof.Causet.ExamTarget",
            imports=("PhysProof.Causet.OrderBounds",),
            statement="theorem myrheim_exam_target (p : Nat) : PhysProof.Causet.myrheimMeyerFrac p ≤ 4",
            constants=("PhysProof.Causet.myrheimMeyerFrac",),
            split="exam",
            gold_premises=("PhysProof.Causet.myrheimMeyer_dim_bound",),
        ),
        GoalRecord(
            goal_id="exam_ym_2hop",
            theorem_name="ym_exam_target",
            source_module="PhysProof.YangMills.ExamTarget",
            imports=("PhysProof.YangMills.LatticeDefs",),
            statement="theorem ym_exam_target (u : Nat) : PhysProof.YangMills.wilsonPlaquetteAction u ≤ 2",
            constants=("PhysProof.YangMills.wilsonPlaquetteAction",),
            split="exam",
            gold_premises=("PhysProof.YangMills.su2TraceKernel_upper",),
        ),
        GoalRecord(
            goal_id="exam_thermo_2hop",
            theorem_name="thermo_exam_target",
            source_module="PhysProof.Thermo.ExamTarget",
            imports=("PhysProof.Thermo.EntropyDefs",),
            statement="theorem thermo_exam_target (t : Nat) : 0 < PhysProof.Thermo.landauerErasureCost t",
            constants=("PhysProof.Thermo.landauerErasureCost",),
            split="exam",
            gold_premises=("PhysProof.Thermo.gibbsEntropyGap_pos",),
        ),
    ]
    return corpus, module_imports, practice_goals, exam_goals


class TestProverSwarmHashFix(unittest.TestCase):
    """Task 1: Mathlib `Finset.card` `#s`/`#bad` accepted while Lean `#` commands remain rejected."""

    def setUp(self) -> None:
        self.target = next(t for t in ps.BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        self.worker = _render_worker_module()

    def test_finset_card_hash_notation_accepted(self) -> None:
        valid_bodies = (
            "by\n  have hcard : #bad ≤ #s := by omega\n  omega",
            "by\n  have h2 : 2 * #bad <= #edges := by omega\n  omega",
            "by\n  have hf : #(s.filter (fun x => x > 0)) ≤ #s := by omega\n  omega",
            "by\n  have h0 : 0 ≤\n#bad := Nat.zero_le _\n  omega",
            "by\n  have arr := #[1, 2, 3]\n  omega",
        )
        tgt_dict = self.target.to_dict()
        for body in valid_bodies:
            code = f"{self.target.statement_code} := {body}\n"
            with self.subTest(body=body):
                ps.assert_statement_pin_preserved(self.target, code)
                self.assertEqual(self.worker.check_statement_pin(tgt_dict, code), (True, "ok"))

    def test_lean_hash_commands_strictly_rejected(self) -> None:
        smuggled_tails = (
            "\n#eval 1",
            "\n  #eval 1",
            " #eval 1",
            "\n@[simp] #eval 1",
            "\n/-- doc -/ #eval 1",
            "\n#print axioms p82_pilab_mediant_left",
            "\n  #print axioms foo",
            "\n  #check Nat",
            "\n  #reduce 1 + 1",
            "\n  #guard_msgs in #eval 1",
            "\n  #synth Add Nat",
            "\n  #synth_instance Add Nat",
            "\n  #lint",
            "\n  #where",
            "\n  #help tactic",
            "\n  #exit",
            "\n  #align old_name new_name",
            "\n  #check_failure (1 : Prop)",
            "\n  #check_tactic omega",
            "\n  #test 1 = 1",
            "\n  #mi",
            " exact f x#eval 1",
        )
        tgt_dict = self.target.to_dict()
        for tail in smuggled_tails:
            code = f"{self.target.statement_code} := by\n  omega{tail}\n"
            with self.subTest(tail=tail):
                with self.assertRaises(ps.StatementPinViolationError):
                    ps.assert_statement_pin_preserved(self.target, code)
                self.assertEqual(
                    self.worker.check_statement_pin(tgt_dict, code),
                    (False, "smuggled_trailing_toplevel_command"),
                )


class TestFiveBaselineFinders(unittest.TestCase):
    """Task 2.1: All five simple baseline finders beat random and obey the uniform `.rank` API."""

    def setUp(self) -> None:
        self.corpus, self.mod_imports, self.practice_goals, self.exam_goals = _build_synthetic_mini_corpus()

    def _random_baseline_recall(self, goals: list[GoalRecord], k: int = 5, trials: int = 200) -> float:
        rng = random.Random(42)
        names = [
            p.name
            for p in self.corpus
            if not p.module.startswith("PhysProof.Validation.")
            and not p.module.startswith("PhysProof.ThirdParty.")
        ]
        tot = 0.0
        for _ in range(trials):
            for g in goals:
                sample = rng.sample(names, min(k, len(names)))
                tot += recall_at_k(sample, g.gold_premises, k=k)
        return tot / float(trials * len(goals))

    def test_uniform_rank_api_dict_support_and_exclusions(self) -> None:
        finders = [
            BM25Finder(self.corpus),
            NameMatchFinder(self.corpus),
            HybridBM25NameFinder(self.corpus),
            TwoStepSearchFinder(self.corpus, module_imports=self.mod_imports),
            MostUsedFinder(self.corpus),
        ]
        goal_dict = {
            "goal_id": "dict_goal_1",
            "theorem_name": "bellCorrelator_symm",
            "full_name": "PhysProof.Quantum.bellCorrelator_symm",
            "source_module": "PhysProof.Quantum.BellApp",
            "imports": ["PhysProof.Quantum.BellDefs"],
            "statement": "theorem bellCorrelator_symm (x : Nat) : PhysProof.Quantum.chshWrapper x ≤ 3",
            "constants": ["PhysProof.Quantum.chshWrapper"],
            "split": "practice",
        }
        for finder in finders:
            with self.subTest(finder=finder.name):
                res = finder.rank(goal_dict, k=5)
                self.assertIsInstance(res, list)
                self.assertLessEqual(len(res), 5)
                self.assertGreater(len(res), 0)
                scores = [sc for _, sc in res]
                self.assertEqual(scores, sorted(scores, reverse=True))
                names = [n for n, _ in res]
                # Never return self, Validation, or ThirdParty
                self.assertNotIn("PhysProof.Quantum.bellCorrelator_symm", names)
                for n in names:
                    self.assertFalse(n.startswith("PhysProof.Validation."))
                    self.assertFalse(n.startswith("PhysProof.ThirdParty."))
                self.assertEqual(finder.rank(goal_dict, k=0), [])

    def test_tokenizer_splits_camel_snake_dotted_and_preserves_anon_ids(self) -> None:
        toks = split_identifier_tokens("PhysProof.Quantum.bellCHSH_bound2")
        self.assertIn("phys", toks)
        self.assertIn("proof", toks)
        self.assertIn("quantum", toks)
        self.assertIn("bell", toks)
        self.assertIn("chsh", toks)
        self.assertIn("bound2", toks)
        self.assertEqual(split_identifier_tokens("C_00042"), ["c_00042"])

    def test_bm25_name_hybrid_and_most_used_beat_random(self) -> None:
        rand_r5 = self._random_baseline_recall(self.practice_goals, k=5)
        self.assertLess(rand_r5, 0.25)

        bm25 = BM25Finder(self.corpus, k1=1.5, b=0.75)
        name_f = NameMatchFinder(self.corpus)
        hybrid = HybridBM25NameFinder(self.corpus)
        cal = hybrid.calibrate(self.practice_goals, k=5)
        self.assertTrue(hybrid.calibrated)
        self.assertEqual(len(cal["practice_split_sha256"]), 64)
        self.assertIn(cal["fusion_mode"], ("rrf", "linear"))

        two_step = TwoStepSearchFinder(self.corpus, module_imports=self.mod_imports, expand_defs=True)
        most_used = MostUsedFinder(self.corpus)

        for finder in (bm25, name_f, hybrid, two_step, most_used):
            ev = evaluate_finder(finder, self.practice_goals, k=5)
            with self.subTest(finder=finder.name, recall=ev["mean_recall_at_k"]):
                self.assertGreater(
                    ev["mean_recall_at_k"],
                    rand_r5 + 0.20,
                    f"{finder.name} failed to clearly beat random ({ev['mean_recall_at_k']} vs {rand_r5})",
                )

        # Out-of-sample evaluation on disjoint `exam_goals` (fitted strictly on `practice_goals`/snapshot)
        rand_exam_r5 = self._random_baseline_recall(self.exam_goals, k=5)
        ev_exam_2step = evaluate_finder(two_step, self.exam_goals, k=5)
        ev_exam_most = evaluate_finder(most_used, self.exam_goals, k=5)
        self.assertEqual(ev_exam_2step["mean_recall_at_k"], 1.0)
        self.assertGreater(ev_exam_most["mean_recall_at_k"], rand_exam_r5 + 0.40)

    def test_two_step_search_unfolds_rhs_defs_to_surface_2hop_theorems(self) -> None:
        # Goal mentions `chshWrapper` ONLY (not `bellCorrelator` or `tsirelsonCap`).
        # `bellCorrelator_tsirelson_bound` lives in transitively imported `BellBounds` and
        # mentions only `bellCorrelator` (RHS of `chshWrapper`).
        goal = self.exam_goals[0]
        one_step = TwoStepSearchFinder(
            self.corpus, module_imports=self.mod_imports, expand_defs=False, max_depth=2
        )
        two_step = TwoStepSearchFinder(
            self.corpus, module_imports=self.mod_imports, expand_defs=True, max_depth=2
        )
        res1 = one_step.rank_with_trace(goal, k=5)
        res2 = two_step.rank_with_trace(goal, k=5)

        names1 = [n for n, _ in res1["ranked"]]
        names2 = [n for n, _ in res2["ranked"]]
        self.assertNotIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", names1)
        self.assertIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", names2)
        self.assertIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", res2["pass2_hits"])
        self.assertIn("bellCorrelator", res2["expanded_identifiers"])
        self.assertIn("PhysProof.Quantum.BellBounds", res2["scanned_modules"])

    def test_most_used_finder_filters_ubiquitous_and_high_doc_freq(self) -> None:
        # Build 12 practice goals where `Eq.refl` and `PhysProof.Quantum.chshWrapper` appear everywhere,
        # while `bellCorrelator_tsirelson_bound` appears 7/12 times (<= 0.80) and `su2TraceKernel_upper` 4/12.
        train_goals: list[GoalRecord] = []
        for idx in range(12):
            gold = ["Eq.refl", "OfNat.ofNat", "PhysProof.Util.plumbing_tag", "PhysProof.Quantum.chshWrapper"]
            if idx < 7:
                gold.append("PhysProof.Quantum.bellCorrelator_tsirelson_bound")
            if idx < 4:
                gold.append("PhysProof.YangMills.su2TraceKernel_upper")
            train_goals.append(
                GoalRecord(
                    goal_id=f"tr_{idx}",
                    statement=f"theorem tr_{idx} : True",
                    split="train",
                    gold_premises=tuple(gold),
                )
            )
        finder = MostUsedFinder.from_training_goals(self.corpus, train_goals, max_doc_freq_ratio=0.80)
        ranked = finder.rank(self.exam_goals[1], k=5)
        names = [n for n, _ in ranked]
        # Ubiquitous list + is_ubiquitous + >80% doc freq (`chshWrapper` at 12/12) MUST all be filtered
        self.assertNotIn("Eq.refl", names)
        self.assertNotIn("OfNat.ofNat", names)
        self.assertNotIn("Classical.choice", names)
        self.assertNotIn("PhysProof.Util.plumbing_tag", names)
        self.assertNotIn("PhysProof.Quantum.chshWrapper", names)
        # Top-2 popular non-ubiquitous theorems must appear in exact frequency order
        self.assertEqual(names[0], "PhysProof.Quantum.bellCorrelator_tsirelson_bound")
        self.assertEqual(names[1], "PhysProof.YangMills.su2TraceKernel_upper")


class TestNameHiddenAnonymization(unittest.TestCase):
    """Task 2.2: Deterministic name-hiding wipes names while preserving `Expr` graph isomorphism."""

    def setUp(self) -> None:
        self.corpus, _, self.practice_goals, self.exam_goals = _build_synthetic_mini_corpus()

    def test_anonymizer_deterministic_wipes_names_and_preserves_graph_isomorphism(self) -> None:
        goal = self.practice_goals[0]
        b1 = anonymize_corpus_and_goal(self.corpus, goal, salt="test-salt-r8")
        b2 = anonymize_corpus_and_goal(self.corpus, goal, salt="test-salt-r8")
        self.assertEqual(b1.symbol_map, b2.symbol_map)
        self.assertEqual(b1.goal, b2.goal)
        self.assertEqual(b1.corpus, b2.corpus)

        # Every non-primitive constant maps to C_00001..
        for orig, opaque in b1.symbol_map.items():
            self.assertRegex(opaque, r"^C_\d{5,}$")
            self.assertNotEqual(orig, opaque)

        # Unique qualified & short names align to the exact same opaque ID
        self.assertEqual(
            b1.symbol_map["PhysProof.Quantum.bellCorrelator"],
            b1.symbol_map["bellCorrelator"],
        )

        # Module, theorem_name, source_module, imports, and origin strings are completely stripped
        self.assertEqual(b1.goal.theorem_name, "")
        self.assertEqual(b1.goal.source_module, "")
        self.assertEqual(b1.goal.imports, ())
        for rec in b1.corpus:
            self.assertEqual(rec.module, "")
            self.assertEqual(rec.origin, "")

        # Zero substring leakage of original domain / theorem / module names
        serialized = json.dumps(
            {
                "goal_stmt": b1.goal.statement,
                "goal_consts": b1.goal.constants,
                "goal_graph": b1.goal.expr_graph,
                "corpus": [
                    {
                        "name": r.name,
                        "module": r.module,
                        "statement": r.statement,
                        "constants": r.constants,
                        "graph": r.expr_graph,
                    }
                    for r in b1.corpus
                ],
            },
            sort_keys=True,
        )
        for forbidden_substr in (
            "PhysProof",
            "Quantum",
            "bellCorrelator",
            "chshWrapper",
            "tsirelson",
            "chsh_upper_check",
            "alexandrovIntervalCard",
            "wilsonPlaquetteAction",
            "landauerErasureCost",
        ):
            self.assertNotIn(forbidden_substr, serialized)

        # Strict Expr graph isomorphism holds on both goal and corpus records
        self.assertTrue(verify_expr_graph_isomorphism(goal.expr_graph, b1.goal.expr_graph, b1.symbol_map))
        orig_chsh = next(r for r in self.corpus if r.name == "PhysProof.Quantum.chshWrapper")
        anon_chsh = next(r for r in b1.corpus if r.name == b1.symbol_map["PhysProof.Quantum.chshWrapper"])
        self.assertTrue(
            verify_expr_graph_isomorphism(orig_chsh.expr_graph, anon_chsh.expr_graph, b1.symbol_map)
        )

        # Tampering with graph topology or constant label breaks isomorphism check
        tampered = json.loads(json.dumps(b1.goal.expr_graph))
        tampered["edges"].pop()
        self.assertFalse(verify_expr_graph_isomorphism(goal.expr_graph, tampered, b1.symbol_map))

    def test_name_match_degrades_to_chance_when_names_hidden_while_bm25_retains_structure(self) -> None:
        # Use goals whose gold theorems do NOT appear as constants in the goal statement itself,
        # only share statement constants (e.g., `tsirelsonCap`, `myrheimMeyerFrac`).
        goals = [
            GoalRecord(
                goal_id="g_struct_1",
                theorem_name="goal_bell_cap",
                source_module="PhysProof.Quantum.App",
                imports=("PhysProof.Quantum.BellBounds",),
                statement="theorem goal_bell_cap (x : Nat) : PhysProof.Quantum.bellCorrelator x ≤ PhysProof.Quantum.tsirelsonCap",
                constants=("PhysProof.Quantum.bellCorrelator", "PhysProof.Quantum.tsirelsonCap"),
                split="practice",
                gold_premises=("PhysProof.Quantum.bellCorrelator_tsirelson_bound",),
            ),
            GoalRecord(
                goal_id="g_struct_2",
                theorem_name="goal_causet_dim",
                source_module="PhysProof.Causet.App",
                imports=("PhysProof.Causet.OrderBounds",),
                statement="theorem goal_causet_dim (p : Nat) : PhysProof.Causet.myrheimMeyerFrac p ≤ 4",
                constants=("PhysProof.Causet.myrheimMeyerFrac",),
                split="practice",
                gold_premises=("PhysProof.Causet.myrheimMeyer_dim_bound",),
            ),
        ]
        # On named corpus, NameMatchFinder succeeds via symbol/namespace overlap
        ev_named = evaluate_finder(NameMatchFinder(self.corpus), goals, k=5)
        self.assertEqual(ev_named["mean_recall_at_k"], 1.0)

        # On anonymized corpus, candidate theorem names are opaque IDs absent from goal statements
        # and module strings are stripped -> NameMatchFinder collapses to 0.0!
        anon = anonymize_corpus_and_goals(self.corpus, goals)
        ev_anon_name = evaluate_finder(NameMatchFinder(anon.corpus), anon.goals, k=5)
        self.assertEqual(ev_anon_name["mean_recall_at_k"], 0.0)

        # Meanwhile BM25Finder over statement constants still matches shared C_00xxx structure!
        ev_anon_bm25 = evaluate_finder(BM25Finder(anon.corpus), anon.goals, k=5)
        self.assertEqual(ev_anon_bm25["mean_recall_at_k"], 1.0)


class TestAntiLeakageAndAbstention(unittest.TestCase):
    """Task 2.3 & fail-closed anti-leakage controls (also paired with guard_mutation.py)."""

    def setUp(self) -> None:
        self.corpus, self.mod_imports, self.practice_goals, self.exam_goals = _build_synthetic_mini_corpus()

    def test_practice_calibration_accepted(self) -> None:
        sha = assert_no_test_split_leakage(
            self.practice_goals,
            forbidden_goal_ids={g.goal_id for g in self.exam_goals},
        )
        self.assertEqual(len(sha), 64)
        hybrid = HybridBM25NameFinder(self.corpus)
        cal_h = hybrid.calibrate(self.practice_goals, k=5)
        self.assertEqual(cal_h["practice_split_sha256"], sha)
        gate = AbstentionGate(BM25Finder(self.corpus))
        cal_g = gate.calibrate(self.practice_goals, k=5)
        self.assertEqual(cal_g["practice_split_sha256"], sha)
        most_used = MostUsedFinder.from_training_goals(self.corpus, self.practice_goals)
        self.assertEqual(most_used.train_split_sha256, sha)

    def test_exam_and_test_split_leakage_rejected(self) -> None:
        for bad_split in ("exam", "test", "held_out", "held_out_test", "sealed_exam"):
            bad_goal = GoalRecord(
                goal_id=f"leak_{bad_split}",
                statement="theorem leak : True",
                split=bad_split,
                gold_premises=("PhysProof.Quantum.bellCorrelator_tsirelson_bound",),
            )
            with self.subTest(bad_split=bad_split):
                with self.assertRaises(SplitLeakageError):
                    assert_no_test_split_leakage([bad_goal])
                with self.assertRaises(SplitLeakageError):
                    HybridBM25NameFinder(self.corpus).calibrate([bad_goal])
                with self.assertRaises(SplitLeakageError):
                    AbstentionGate(BM25Finder(self.corpus)).calibrate([bad_goal])
                with self.assertRaises(SplitLeakageError):
                    MostUsedFinder.from_training_goals(self.corpus, [bad_goal])

        # Overlapping forbidden_goal_ids even if split claims "practice"
        with self.assertRaises(SplitLeakageError):
            assert_no_test_split_leakage(
                self.practice_goals,
                forbidden_goal_ids={self.practice_goals[0].goal_id},
            )

        # Leaked proof field inside goal mapping
        with self.assertRaises(SplitLeakageError):
            coerce_goal_record(
                {
                    "goal_id": "leaked_proof",
                    "statement": "theorem t : True",
                    "proof_body": "by trivial",
                }
            )

        # TwoStepSearchFinder rejects direct self-module import
        self_imp_goal = GoalRecord(
            goal_id="self_imp",
            theorem_name="foo",
            source_module="PhysProof.Quantum.BellDefs",
            imports=("PhysProof.Quantum.BellDefs",),
            statement="theorem foo : True",
        )
        with self.assertRaises(SplitLeakageError):
            TwoStepSearchFinder(self.corpus).rank(self_imp_goal, k=5)

    def test_abstention_gate_passes_high_confidence_physproof_goal(self) -> None:
        # Wrap both a baseline finder and a custom neural-style callable
        pp_goal = self.practice_goals[0]
        bm25_gate = AbstentionGate(
            BM25Finder(self.corpus),
            thresholds=AbstentionThresholds(
                min_physproof_const_fraction=0.25,
                min_top1_score=1.0,
                min_top1_top5_margin=0.5,
                max_top10_entropy=0.95,
            ),
        )
        dec = bm25_gate.decide(pp_goal, k=5)
        self.assertTrue(dec.show_premises)
        self.assertFalse(dec.abstained)
        self.assertEqual(dec.reasons, ())
        self.assertGreater(dec.features.physproof_const_fraction, 0.5)
        self.assertGreater(len(bm25_gate.rank(pp_goal, k=5)), 0)

        # Neural callable wrapper check
        def dummy_neural_finder(_g: GoalRecord, _k: int) -> list[tuple[str, float]]:
            return [
                ("PhysProof.Quantum.bellCorrelator_tsirelson_bound", 0.92),
                ("PhysProof.Quantum.chshWrapper", 0.30),
                ("PhysProof.Quantum.bellCorrelator_symm", 0.05),
                ("Mathlib.Misc.Distractor1.unrelatedLemma_1", 0.01),
                ("Mathlib.Misc.Distractor2.unrelatedLemma_2", 0.01),
            ]

        neural_gate = AbstentionGate(
            dummy_neural_finder,
            thresholds=AbstentionThresholds(
                min_physproof_const_fraction=0.20,
                min_top1_score=0.50,
                min_top1_top5_margin=0.20,
                max_top10_entropy=0.85,
            ),
        )
        n_dec = neural_gate.decide(pp_goal, k=3)
        self.assertTrue(n_dec.show_premises)
        self.assertEqual(len(neural_gate.rank(pp_goal, k=3)), 3)

    def test_abstention_gate_abstains_on_mathlib_and_low_conf_goals(self) -> None:
        thresholds = AbstentionThresholds(
            min_physproof_const_fraction=0.10,
            min_top1_score=0.50,
            min_top1_top5_margin=0.15,
            max_top10_entropy=0.90,
        )

        # 1. Pure-Mathlib goal (physproof_const_fraction == 0.0) -> MUST abstain (`[]`)
        mathlib_goal = self.practice_goals[4]

        def peaked_finder(_g: GoalRecord, _k: int) -> list[tuple[str, float]]:
            return [
                ("Mathlib.Analysis.Real.log_le_sub_one_of_pos", 0.95),
                ("Mathlib.Misc.Distractor1.unrelatedLemma_1", 0.05),
                ("Mathlib.Misc.Distractor2.unrelatedLemma_2", 0.02),
                ("Mathlib.Misc.Distractor3.unrelatedLemma_3", 0.01),
                ("Mathlib.Misc.Distractor4.unrelatedLemma_4", 0.01),
            ]

        g_mathlib = AbstentionGate(peaked_finder, thresholds=thresholds)
        dec_m = g_mathlib.decide(mathlib_goal, k=5)
        self.assertTrue(dec_m.abstained)
        self.assertFalse(dec_m.show_premises)
        self.assertIn("low_physproof_const_fraction", dec_m.reasons)
        self.assertEqual(dec_m.features.physproof_const_fraction, 0.0)
        self.assertEqual(g_mathlib.rank(mathlib_goal, k=5), [])

        # 2. PhysProof goal with flat/noisy low-confidence predictions -> MUST abstain (`[]`)
        pp_goal = self.practice_goals[0]

        def flat_low_conf_finder(_g: GoalRecord, _k: int) -> list[tuple[str, float]]:
            return [(f"Mathlib.Misc.Distractor{i}.unrelatedLemma_{i}", 0.10) for i in range(1, 11)]

        g_flat = AbstentionGate(flat_low_conf_finder, thresholds=thresholds)
        dec_f = g_flat.decide(pp_goal, k=5)
        self.assertTrue(dec_f.abstained)
        self.assertIn("low_top1_score", dec_f.reasons)
        self.assertIn("low_top1_top5_margin", dec_f.reasons)
        self.assertIn("high_top10_entropy", dec_f.reasons)
        self.assertAlmostEqual(dec_f.features.top10_entropy, 1.0, places=5)
        self.assertEqual(g_flat.rank(pp_goal, k=5), [])

        # 3. Practice calibration learns to abstain on pure-Mathlib hurt goals and show on PhysProof help goals
        help_labels = {
            "prac_quantum_1": 1.0,
            "prac_causet_1": 1.0,
            "prac_ym_1": 1.0,
            "prac_thermo_1": 1.0,
            "prac_mathlib_pure_1": -2.0,
        }
        cal_gate = AbstentionGate(BM25Finder(self.corpus))
        cal_summary = cal_gate.calibrate(self.practice_goals, help_labels=help_labels, k=5)
        self.assertGreater(cal_summary["calibrated_utility"], cal_summary["always_show_utility"])
        self.assertEqual(cal_gate.rank(mathlib_goal, k=5), [])
        self.assertGreater(len(cal_gate.rank(pp_goal, k=5)), 0)

        # Negative logit softmax entropy sanity check
        feats_neg = compute_abstention_features(
            pp_goal, [("a", -1.0), ("b", -1.0), ("c", -1.0)]
        )
        self.assertAlmostEqual(feats_neg.top10_entropy, 1.0, places=5)


class TestPreRegisteredStatisticalEvaluators(unittest.TestCase):
    """Task 2.4: Exact Recall@k, MRR, Paired Bootstrap CI (T1/T3), and Exact McNemar (T2)."""

    def test_recall_at_k_and_mrr_exact_and_deduplicated(self) -> None:
        ranked = [("a", 3.0), ("a", 2.5), ("b", 2.0), ("c", 1.0)]
        self.assertAlmostEqual(recall_at_k(ranked, ["b", "c"], k=2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, ["b", "c"], k=3), 1.0)
        self.assertAlmostEqual(mrr(ranked, ["c"]), 1.0 / 3.0)
        self.assertAlmostEqual(mrr(ranked, ["a"]), 1.0)
        self.assertEqual(recall_at_k(ranked, [], k=5), 0.0)
        self.assertEqual(recall_at_k(ranked, ["a"], k=0), 0.0)
        self.assertEqual(mrr(ranked, ["missing"]), 0.0)

    def test_exact_mcnemar_two_sided_parity_with_round7(self) -> None:
        # Round 7 exact benchmark reference values
        r_5_1 = exact_mcnemar_two_sided(5, 1)
        self.assertAlmostEqual(r_5_1["p_value_two_sided"], 0.21875, places=8)
        self.assertFalse(r_5_1["significant_at_alpha"])
        self.assertFalse(r_5_1["meets_t2_gate"])

        r_6_0 = exact_mcnemar_two_sided(6, 0)
        self.assertAlmostEqual(r_6_0["p_value_two_sided"], 0.03125, places=8)
        self.assertTrue(r_6_0["significant_at_alpha"])
        self.assertTrue(r_6_0["meets_t2_gate"])

        # Significant in WRONG direction (0 wins, 6 losses) must NOT pass T2 gate
        r_0_6 = exact_mcnemar_two_sided(0, 6)
        self.assertAlmostEqual(r_0_6["p_value_two_sided"], 0.03125, places=8)
        self.assertTrue(r_0_6["significant_at_alpha"])
        self.assertFalse(r_0_6["meets_t2_gate"])

        # Exact parity with `forge.engine_runner.exact_mcnemar_two_sided`
        for b, c in ((0, 0), (1, 1), (2, 0), (4, 0), (5, 1), (6, 0), (8, 1), (7, 2), (10, 3)):
            ours = exact_mcnemar_two_sided(b, c)
            ref = er.exact_mcnemar_two_sided(b, c)
            self.assertEqual(ours["p_value_two_sided"], ref["p_value_two_sided"])
            self.assertEqual(ours["significant_at_alpha"], ref["significant_at_alpha"])

        # Fail-closed input validation
        for bad_b, bad_c in ((-1, 0), (0, -1), (True, 1), (1, False)):
            with self.assertRaises(TeachBaselinesError):
                exact_mcnemar_two_sided(bad_b, bad_c)  # type: ignore[arg-type]
        with self.assertRaises(TeachBaselinesError):
            exact_mcnemar_two_sided(5, 1, alpha=1.2)

    def test_paired_bootstrap_ci_t1_t3_and_bundle_receipt(self) -> None:
        # Clear +12 pp lift -> passes both T1 (>= +5pp) and T3 (>= +3pp)
        base = [0.40, 0.50, 0.30, 0.45, 0.55, 0.35, 0.60, 0.40, 0.50, 0.45] * 2
        cand_t1 = [min(1.0, x + 0.12) for x in base]
        ci1 = paired_bootstrap_ci(cand_t1, base, n_boot=10000, seed=12345)
        ci1_repeat = paired_bootstrap_ci(cand_t1, base, n_boot=10000, seed=12345)
        self.assertEqual(ci1, ci1_repeat)
        self.assertTrue(ci1["ci_gt_zero"])
        self.assertTrue(ci1["meets_t1_gate"])
        self.assertTrue(ci1["meets_t3_gate"])
        self.assertAlmostEqual(ci1["observed_delta_pp"], 12.0, places=3)

        # Clear +4 pp lift -> fails T1 (< 5pp), passes T3 (>= 3pp)
        cand_t3 = [min(1.0, x + 0.04) for x in base]
        ci3 = paired_bootstrap_ci(cand_t3, base, n_boot=10000, seed=12345)
        self.assertTrue(ci3["ci_gt_zero"])
        self.assertFalse(ci3["meets_t1_gate"])
        self.assertTrue(ci3["meets_t3_gate"])

        # Balanced noise -> fails both gates
        noisy_a = [0.5 + (0.05 if i % 2 == 0 else -0.05) for i in range(20)]
        noisy_b = [0.5] * 20
        ci_noise = paired_bootstrap_ci(noisy_a, noisy_b, n_boot=5000, seed=99)
        self.assertFalse(ci_noise["ci_gt_zero"])
        self.assertFalse(ci_noise["meets_t1_gate"])
        self.assertFalse(ci_noise["meets_t3_gate"])

        # Bundled zero-PII T1/T2/T3 receipt
        report = evaluate_t1_t2_t3_gates(
            t1_candidate_scores=cand_t1,
            t1_baseline_scores=base,
            t2_b_wins=6,
            t2_c_losses=0,
            t3_candidate_scores=cand_t3,
            t3_baseline_scores=base,
            n_boot=2000,
        )
        self.assertTrue(report["all_passed"])
        assert_zero_pii(json.dumps(report, sort_keys=True), context="test_t1_t2_t3")

        # Invalid inputs fail closed
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([], [])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([0.5, 0.6], [0.5])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([math.nan, 0.5], [0.5, 0.5])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([True, False], [0.0, 1.0])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
