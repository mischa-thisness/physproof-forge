"""Pure-stdlib unit tests for Round 8 TEACH: prover_swarm `#s`/`#bad` fix, 5 baseline finders,
name-hidden zero-leak anonymization, low-DoF LOOCV abstention gate, exact & module-clustered stats,
T1/T2/T3 self-improvement gates, and anti-leakage guards.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
import random
import types
import unittest

from campaigns.r8_teach_baselines import (
    ABSTENTION_CONFIDENCE_GRID,
    ABSTENTION_DOMAIN_FRAC_GRID,
    ALL_BASELINE_NAMES,
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    CORE_UBIQUITOUS_PRIMITIVES,
    DEFAULT_PRIMITIVE_CONSTANTS,
    EPISTEMIC_LABEL,
    KERNEL_AUTHORITY,
    T1_CUTOFF_ISO,
    T1_CUTOFF_UNIX_TS,
    T1_MIN_DISTINCT_FILES,
    T2_REQUIRED_ARMS,
    T3_MIN_NEW_THEOREMS_G2,
    T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
    UBIQUITOUS_DOC_FREQ_THRESHOLD,
    AbstentionGate,
    AbstentionThresholds,
    BM25Finder,
    GoalRecord,
    HybridBM25NameFinder,
    MostUsedFinder,
    NameMatchFinder,
    PremiseRecord,
    SameFileTop10Finder,
    SplitLeakageError,
    TeachBaselinesError,
    TwoStepSearchFinder,
    anonymize_corpus_and_goal,
    anonymize_corpus_and_goals,
    assert_no_test_split_leakage,
    assert_t1_type_graph_dedup,
    build_module_imports_map,
    check_t3_added_theorem_floor,
    coerce_goal_record,
    compute_abstention_features,
    deduplicate_t1_against_train,
    evaluate_finder,
    evaluate_t1_t2_t3_gates,
    exact_mcnemar_two_sided,
    filter_tactic_meta_premises,
    main as baselines_cli_main,
    module_clustered_bootstrap_ci,
    mrr,
    paired_bootstrap_ci,
    recall_at_k,
    select_t1_cutoff_commit,
    split_identifier_tokens,
    verify_expr_graph_isomorphism,
)
from forge import engine_runner as er
from forge import prover_swarm as ps
from guards.model_policy import ModelPolicyViolationError
from guards.pple_receipt import assert_zero_pii


def _render_worker_module() -> types.ModuleType:
    mod = types.ModuleType("rendered_prover_worker_r8_test")
    exec(compile(ps.render_remote_prover_swarm_script(), "worker_r8.py", "exec"), mod.__dict__)
    return mod


def _sample_expr_graph(
    const_a: str,
    const_b: str,
    *,
    proj_type: str | None = None,
    fvar_name: str | None = None,
    str_lit: str | None = None,
    binder_name: str | None = None,
) -> dict:
    nodes: list[dict] = [
        {"id": 0, "kind": "bvar", "idx": 0},
        {"id": 1, "kind": "const", "name": const_a},
        {"id": 2, "kind": "app"},
        {"id": 3, "kind": "const", "name": const_b},
        {"id": 4, "kind": "const", "name": "Nat"},
        {"id": 5, "kind": "app"},
    ]
    edges: list[list] = [
        [2, 1, "app_fn"],
        [2, 0, "app_arg"],
        [5, 3, "app_fn"],
        [5, 2, "app_arg"],
    ]
    if proj_type is not None:
        pid = len(nodes)
        nodes.append({"id": pid, "kind": "proj", "type_name": proj_type, "idx": 0})
        edges.append([pid, 0, "proj_struct"])
    if fvar_name is not None:
        fid = len(nodes)
        nodes.append({"id": fid, "kind": "fvar", "name": fvar_name})
    if str_lit is not None:
        lid = len(nodes)
        nodes.append({"id": lid, "kind": "lit", "lit_kind": "str", "value": str_lit})
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "lit", "lit_kind": "nat", "value": "42"})
    if binder_name is not None:
        bid = len(nodes)
        nodes.append({"id": bid, "kind": "lam", "binder_info": "default", "binder_name": binder_name})
        edges.append([bid, 4, "lam_dom"])
        edges.append([bid, 5, "lam_body"])
    return {
        "root": 0,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
    }


def _build_synthetic_mini_corpus() -> tuple[
    list[PremiseRecord], dict[str, list[str]], list[GoalRecord], list[GoalRecord]
]:
    """Build a hermetic mini-corpus with PhysProof, TauCeti, ThirdParty, Mathlib, and distractors."""
    corpus: list[PremiseRecord] = [
        # Core ubiquitous primitives (from the 29 CORE_UBIQUITOUS_PRIMITIVES)
        PremiseRecord(
            name="Eq.refl",
            module="Init.Core",
            kind="theorem",
            statement="theorem Eq.refl (a : Nat) : a = a",
            constants=("Eq",),
            usage_count=999,
        ),
        PremiseRecord(
            name="rfl",
            module="Init.Core",
            kind="theorem",
            statement="theorem rfl (a : Nat) : a = a",
            constants=("Eq",),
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
        # Forbidden Validation entry (MUST ALWAYS be excluded by every finder)
        PremiseRecord(
            name="PhysProof.Validation.RootGates.bellCorrelator_cheat",
            module="PhysProof.Validation.RootGates",
            kind="theorem",
            statement="theorem bellCorrelator_cheat : chshWrapper x ≤ 2",
            constants=("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.bellCorrelator"),
            usage_count=800,
        ),
        # ThirdParty entry (NOT hard-excluded under C4; shares exact candidate pool with neural models!)
        PremiseRecord(
            name="PhysProof.ThirdParty.External.thirdPartySpectralLemma",
            module="PhysProof.ThirdParty.External",
            kind="theorem",
            statement="theorem thirdPartySpectralLemma (x : Nat) : thirdPartyEigenGap x > 0",
            constants=("PhysProof.ThirdParty.External.thirdPartyEigenGap",),
            usage_count=12,
        ),
        # --- Area 1: Quantum Bell / CHSH (2-hop chain) ---
        PremiseRecord(
            name="PhysProof.Quantum.chshWrapper",
            module="PhysProof.Quantum.BellDefs",
            kind="def",
            statement="def chshWrapper (physProofState : Nat) : Nat := PhysProof.Quantum.bellCorrelator physProofState + 1",
            constants=("PhysProof.Quantum.bellCorrelator",),
            expr_graph=_sample_expr_graph(
                "PhysProof.Quantum.bellCorrelator",
                "PhysProof.Quantum.chshWrapper",
                proj_type="PhysProof.Quantum.BellStateStruct",
                fvar_name="PhysProof.Quantum.localWitnessFVar",
                str_lit="PhysProof.Quantum.secretLabel",
                binder_name="physProofHamiltonian",
            ),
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
        # --- Area 2: TauCeti operator theory ---
        PremiseRecord(
            name="TauCeti.Spectral.tauResolventNorm",
            module="TauCeti.Spectral.Defs",
            kind="def",
            statement="def tauResolventNorm (z : Nat) : Nat := TauCeti.Spectral.tauGreenKernel z",
            constants=("TauCeti.Spectral.tauGreenKernel",),
            usage_count=30,
        ),
        PremiseRecord(
            name="TauCeti.Spectral.tauGreenKernel_decay",
            module="TauCeti.Spectral.Bounds",
            kind="theorem",
            statement="theorem tauGreenKernel_decay (z : Nat) : TauCeti.Spectral.tauGreenKernel z ≤ 1",
            constants=("TauCeti.Spectral.tauGreenKernel",),
            usage_count=41,
        ),
        # --- Area 3: Causal Sets / Alexandrov Diamond ---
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
        # --- Area 4: Yang-Mills Lattice Plaquette ---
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
        # --- Area 5: Landauer Thermodynamics ---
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
        # --- Area 6: Pure Mathlib lemmas ---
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
        "TauCeti.Spectral.Defs": ["TauCeti.Spectral.Bounds"],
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
            statement='theorem chsh_upper_check (physProofBinder : Nat) : PhysProof.Quantum.chshWrapper physProofBinder ≤ PhysProof.Quantum.tsirelsonCap + 1',
            constants=("PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.tsirelsonCap"),
            expr_graph=_sample_expr_graph(
                "PhysProof.Quantum.chshWrapper",
                "PhysProof.Quantum.tsirelsonCap",
                proj_type="PhysProof.Quantum.BellStateStruct",
                fvar_name="PhysProof.Quantum.goalFVar",
                str_lit="PhysProof.Quantum.goalSecretString",
                binder_name="physProofGoalBinder",
            ),
            split="practice",
            gold_premises=(
                "PhysProof.Quantum.chshWrapper",
                "PhysProof.Quantum.bellCorrelator_tsirelson_bound",
            ),
        ),
        GoalRecord(
            goal_id="prac_tauceti_1",
            theorem_name="tau_resolvent_decay",
            source_module="TauCeti.Spectral.App",
            imports=("TauCeti.Spectral.Defs",),
            statement="theorem tau_resolvent_decay (z : Nat) : TauCeti.Spectral.tauResolventNorm z ≤ 1",
            constants=("TauCeti.Spectral.tauResolventNorm",),
            split="practice",
            gold_premises=(
                "TauCeti.Spectral.tauResolventNorm",
                "TauCeti.Spectral.tauGreenKernel_decay",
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
        GoalRecord(
            goal_id="prac_mathlib_pure_2",
            theorem_name="pure_card_aux",
            source_module="Mathlib.Data.Finset.Custom",
            imports=("Mathlib.Data.Finset.Card",),
            statement="theorem pure_card_aux (s : Finset Nat) : Finset.card (Finset.filter p s) ≤ Finset.card s",
            constants=("Finset.card", "Finset.filter"),
            split="practice",
            gold_premises=("Mathlib.Data.Finset.card_filter_le",),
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
            expr_graph=_sample_expr_graph("PhysProof.Quantum.chshWrapper", "Nat"),
            split="exam",
            gold_premises=("PhysProof.Quantum.bellCorrelator_tsirelson_bound",),
        ),
        GoalRecord(
            goal_id="exam_tauceti_2hop",
            theorem_name="tau_exam_target",
            source_module="TauCeti.Spectral.ExamTarget",
            imports=("TauCeti.Spectral.Defs",),
            statement="theorem tau_exam_target (z : Nat) : TauCeti.Spectral.tauResolventNorm z ≤ 1",
            constants=("TauCeti.Spectral.tauResolventNorm",),
            split="exam",
            gold_premises=("TauCeti.Spectral.tauGreenKernel_decay",),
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
    """Task 2.1 + C4 + Minor #1: All 5 finders unified, graph-aware, causal-pool filtered, and header-safe."""

    def setUp(self) -> None:
        self.corpus, self.mod_imports, self.practice_goals, self.exam_goals = _build_synthetic_mini_corpus()

    def _random_baseline_recall(self, goals: list[GoalRecord], k: int = 5, trials: int = 200) -> float:
        rng = random.Random(42)
        names = [p.name for p in self.corpus if not p.module.startswith("PhysProof.Validation.")]
        tot = 0.0
        for _ in range(trials):
            for g in goals:
                sample = rng.sample(names, min(k, len(names)))
                tot += recall_at_k(sample, g.gold_premises, k=k)
        return tot / float(trials * len(goals))

    def test_uniform_rank_api_unified_exclusions_and_allowed_candidates(self) -> None:
        finders = [
            BM25Finder(self.corpus),
            NameMatchFinder(self.corpus),
            HybridBM25NameFinder(self.corpus),
            TwoStepSearchFinder(self.corpus, module_imports=self.mod_imports),
            MostUsedFinder(self.corpus),
        ]
        # Consistent default `exclude_source_module == False` across all 5 finders (C4)
        for finder in finders:
            self.assertFalse(finder.exclude_source_module, f"{finder.name} must default exclude_source_module=False")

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
        causal_pool = {"PhysProof.Quantum.chshWrapper", "PhysProof.Quantum.bellCorrelator_tsirelson_bound"}
        for finder in finders:
            with self.subTest(finder=finder.name):
                res = finder.rank(goal_dict, k=5)
                self.assertIsInstance(res, list)
                self.assertLessEqual(len(res), 5)
                self.assertGreater(len(res), 0)
                scores = [sc for _, sc in res]
                self.assertEqual(scores, sorted(scores, reverse=True))
                names = [n for n, _ in res]
                self.assertNotIn("PhysProof.Quantum.bellCorrelator_symm", names)
                for n in names:
                    self.assertFalse(n.startswith("PhysProof.Validation."))
                # Causal candidate-pool filter strictly constrains returned candidates
                gated = finder.rank(goal_dict, k=5, allowed_candidates=causal_pool)
                self.assertTrue(all(n in causal_pool for n, _ in gated))
                self.assertEqual(finder.rank(goal_dict, k=0), [])

        # C4 + Minor Polish #1: `PhysProof.ThirdParty.*` is NOT hard-excluded;
        # BOTH exact `"PhysProof.Validation"` and `"PhysProof.Validation.*"` ARE excluded!
        corpus_with_exact_val = list(self.corpus) + [
            PremiseRecord(
                name="PhysProof.Validation.exact_val_cheat",
                module="PhysProof.Validation",
                kind="theorem",
                statement="theorem exact_val_cheat : PhysProof.Quantum.chshWrapper x ≤ 3",
                constants=("PhysProof.Quantum.chshWrapper",),
                usage_count=900,
            )
        ]
        for finder in (BM25Finder(corpus_with_exact_val), MostUsedFinder(corpus_with_exact_val)):
            self.assertNotIn("PhysProof.Validation.exact_val_cheat", [n for n, _ in finder.rank(goal_dict, k=10)])

        tp_goal = GoalRecord(
            goal_id="tp_query",
            statement="theorem tp_query (x : Nat) : PhysProof.ThirdParty.External.thirdPartyEigenGap x > 0",
            constants=("PhysProof.ThirdParty.External.thirdPartyEigenGap",),
            imports=("PhysProof.ThirdParty.External",),
        )
        for finder in (BM25Finder(self.corpus), NameMatchFinder(self.corpus), TwoStepSearchFinder(self.corpus)):
            names = [n for n, _ in finder.rank(tp_goal, k=5)]
            self.assertIn("PhysProof.ThirdParty.External.thirdPartySpectralLemma", names)

    def test_cross_schema_teach1_jsonl_rhs_unfolding_and_causal_decl_index(self) -> None:
        # V2-C1B: Feed verbatim `r8_teach_extract.py` `theorems.jsonl` + `defs.jsonl` dicts
        # (type-only `statement`, `rhs_constants`, `module_imports`, `decl_index`, `type_graph`, `used_theorems`)
        # into ALL 5 baselines!
        defs_jsonl = [
            {
                "record_type": "def",
                "module": "PhysProof.Quantum.RealDefs",
                "name": "PhysProof.Quantum.realChshOp",
                "kind": "def",
                "decl_index": 0,
                # Type-signature-only statement (does NOT mention `realInnerKernel`!)
                "statement": "Nat → Nat",
                "constants": ["Nat"],
                "rhs_constants": ["PhysProof.Quantum.realInnerKernel"],
                "module_imports": ["PhysProof.Quantum.RealBounds"],
            },
        ]
        theorems_jsonl = [
            {
                "record_type": "theorem",
                "module": "PhysProof.Quantum.RealBounds",
                "name": "PhysProof.Quantum.realInnerKernel_bound",
                "decl_kind": "thm",
                "decl_index": 0,
                "statement": "∀ (x : Nat), PhysProof.Quantum.realInnerKernel x ≤ 2",
                "constants": ["PhysProof.Quantum.realInnerKernel", "Nat"],
                "module_imports": [],
                "type_graph": _sample_expr_graph("PhysProof.Quantum.realInnerKernel", "Nat"),
                "used_theorems": [],
                "usage_count": 15,
            },
            # Same-module earlier theorem (`decl_index = 1 < goal.decl_index = 3`) -> CAUSALLY ALLOWED!
            {
                "record_type": "theorem",
                "module": "PhysProof.Quantum.RealApp",
                "name": "PhysProof.Quantum.earlierSameModLemma",
                "decl_kind": "defn_prop",
                "decl_index": 1,
                "statement": "∀ (x : Nat), PhysProof.Quantum.realChshOp x ≤ 4",
                "constants": ["PhysProof.Quantum.realChshOp", "Nat"],
                "module_imports": ["PhysProof.Quantum.RealDefs"],
                "type_graph": _sample_expr_graph("PhysProof.Quantum.realChshOp", "Nat"),
                "used_theorems": ["PhysProof.Quantum.realInnerKernel_bound"],
                "usage_count": 20,
            },
            # Same-module later theorem (`decl_index = 5 >= goal.decl_index = 3`) -> MUST BE EXCLUDED CAUSALLY!
            {
                "record_type": "theorem",
                "module": "PhysProof.Quantum.RealApp",
                "name": "PhysProof.Quantum.futureSameModLemma",
                "decl_kind": "thm",
                "decl_index": 5,
                "statement": "∀ (x : Nat), PhysProof.Quantum.realChshOp x ≤ 3",
                "constants": ["PhysProof.Quantum.realChshOp", "Nat"],
                "module_imports": ["PhysProof.Quantum.RealDefs"],
                "type_graph": _sample_expr_graph("PhysProof.Quantum.realChshOp", "Nat"),
                "used_theorems": ["PhysProof.Quantum.realInnerKernel_bound"],
                "usage_count": 99,
            },
        ]
        corpus = defs_jsonl + theorems_jsonl
        goal_jsonl = {
            "record_type": "theorem",
            "module": "PhysProof.Quantum.RealApp",
            "name": "PhysProof.Quantum.targetSameModGoal",
            "decl_kind": "thm",
            "decl_index": 3,
            "statement": "∀ (x : Nat), PhysProof.Quantum.realChshOp x ≤ 3",
            "constants": ["PhysProof.Quantum.realChshOp", "Nat"],
            "module_imports": ["PhysProof.Quantum.RealDefs"],
            "type_graph": _sample_expr_graph("PhysProof.Quantum.realChshOp", "Nat"),
            "used_theorems": ["PhysProof.Quantum.realInnerKernel_bound", "PhysProof.Quantum.earlierSameModLemma"],
            "split": "practice",
        }

        mod_map = build_module_imports_map(corpus)
        self.assertEqual(mod_map["PhysProof.Quantum.RealDefs"], ("PhysProof.Quantum.RealBounds",))

        # NO manual `module_imports=` passed: TwoStepSearchFinder builds it from `defs_jsonl`/`theorems_jsonl`!
        two_step = TwoStepSearchFinder(corpus, expand_defs=True, max_depth=2)
        trace = two_step.rank_with_trace(goal_jsonl, k=5)
        ts_names = [n for n, _ in trace["ranked"]]
        self.assertIn("PhysProof.Quantum.realInnerKernel_bound", ts_names)
        self.assertIn("PhysProof.Quantum.realInnerKernel_bound", trace["pass2_hits"])
        self.assertIn("PhysProof.Quantum.RealBounds", trace["scanned_modules"])
        self.assertIn("PhysProof.Quantum.earlierSameModLemma", ts_names)
        self.assertNotIn("PhysProof.Quantum.futureSameModLemma", ts_names)

        # ALL 5 baselines respect same-module causal `decl_index` exclusion!
        all_five = [
            BM25Finder(corpus),
            NameMatchFinder(corpus),
            HybridBM25NameFinder(corpus),
            two_step,
            MostUsedFinder(corpus),
        ]
        for finder in all_five:
            names = [n for n, _ in finder.rank(goal_jsonl, k=5)]
            with self.subTest(finder=finder.name):
                self.assertNotIn("PhysProof.Quantum.futureSameModLemma", names)
                self.assertIn("PhysProof.Quantum.earlierSameModLemma", names)

        # Anonymizer also anonymizes `rhs_constants` and strips `module_imports`/`decl_index`
        anon = anonymize_corpus_and_goal(corpus, goal_jsonl, salt="cross-schema-anon")
        self.assertIn("PhysProof.Quantum.realInnerKernel", anon.symbol_map)
        anon_def = next(r for r in anon.corpus if r.kind == "def")
        self.assertEqual(anon_def.rhs_constants, (anon.symbol_map["PhysProof.Quantum.realInnerKernel"],))
        self.assertEqual(anon_def.module_imports, ())
        self.assertIsNone(anon_def.decl_index)
        self.assertIsNone(anon.goal.decl_index)

    def test_type_graph_only_extract_records_supported_across_finders(self) -> None:
        # C4: Records straight from `r8_teach_extract.py` (only `type_graph`, no `statement` string!)
        graph_corpus = [
            {
                "name": "PhysProof.Quantum.chshGraphDef",
                "module": "PhysProof.Quantum.GraphMod",
                "decl_kind": "def",
                "type_graph": _sample_expr_graph(
                    "PhysProof.Quantum.graphInnerOp",
                    "PhysProof.Quantum.chshGraphDef",
                    proj_type="PhysProof.Quantum.GraphProjStruct",
                ),
            },
            {
                "name": "PhysProof.Quantum.graphInnerOp_bound",
                "module": "PhysProof.Quantum.GraphBounds",
                "decl_kind": "thm",
                "type_graph": _sample_expr_graph(
                    "PhysProof.Quantum.graphInnerOp",
                    "PhysProof.Quantum.graphCap",
                ),
            },
            {
                "name": "Mathlib.Misc.unrelatedGraph",
                "module": "Mathlib.Misc",
                "decl_kind": "thm",
                "type_graph": _sample_expr_graph("Mathlib.Misc.foo", "Mathlib.Misc.bar"),
            },
        ]
        graph_goal = {
            "name": "PhysProof.Quantum.target_goal",
            "module": "PhysProof.Quantum.TargetMod",
            "imports": ["PhysProof.Quantum.GraphMod"],
            "type_graph": _sample_expr_graph(
                "PhysProof.Quantum.chshGraphDef",
                "PhysProof.Quantum.GraphProjStruct",
            ),
            "used_theorems": ["PhysProof.Quantum.graphInnerOp_bound"],
            "split": "practice",
        }
        mod_imps = {"PhysProof.Quantum.GraphMod": ["PhysProof.Quantum.GraphBounds"]}
        self.assertEqual(BM25Finder(graph_corpus).rank(graph_goal, k=2)[0][0], "PhysProof.Quantum.chshGraphDef")
        self.assertEqual(NameMatchFinder(graph_corpus).rank(graph_goal, k=2)[0][0], "PhysProof.Quantum.chshGraphDef")
        self.assertEqual(HybridBM25NameFinder(graph_corpus).rank(graph_goal, k=2)[0][0], "PhysProof.Quantum.chshGraphDef")
        # TwoStepSearchFinder unfolds `chshGraphDef`'s `type_graph` constants to find 2-hop `graphInnerOp_bound`!
        ts_names = [n for n, _ in TwoStepSearchFinder(graph_corpus, module_imports=mod_imps).rank(graph_goal, k=3)]
        self.assertIn("PhysProof.Quantum.graphInnerOp_bound", ts_names)

    def test_goal_theorem_header_name_stripped_in_bm25_and_name_match(self) -> None:
        # Minor #1: Naming a goal `theorem bellCorrelator_tsirelson_bound_hint : ...` MUST NOT leak header tokens
        leaky_named_goal = GoalRecord(
            goal_id="header_leak_check",
            theorem_name="bellCorrelator_tsirelson_bound_hint",
            statement="theorem bellCorrelator_tsirelson_bound_hint (u : Unit) : u = u",
            split="practice",
        )
        plain_named_goal = GoalRecord(
            goal_id="header_plain_check",
            theorem_name="plain_unrelated_name",
            statement="theorem plain_unrelated_name (u : Unit) : u = u",
            split="practice",
        )
        bm25 = BM25Finder(self.corpus)
        nm = NameMatchFinder(self.corpus)
        self.assertEqual(bm25.rank(leaky_named_goal, k=5), bm25.rank(plain_named_goal, k=5))
        self.assertEqual(nm.rank(leaky_named_goal, k=5), nm.rank(plain_named_goal, k=5))
        self.assertNotIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", [n for n, _ in bm25.rank(leaky_named_goal, k=5)])
        self.assertNotIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", [n for n, _ in nm.rank(leaky_named_goal, k=5)])

    def test_tokenizer_splits_camel_snake_dotted_and_preserves_anon_ids(self) -> None:
        toks = split_identifier_tokens("PhysProof.Quantum.bellCHSH_bound2")
        self.assertIn("phys", toks)
        self.assertIn("proof", toks)
        self.assertIn("quantum", toks)
        self.assertIn("bell", toks)
        self.assertIn("chsh", toks)
        self.assertIn("bound2", toks)
        # V2-M2B: shared 6-digit + UNK + binder atomic tokens preserved intact
        self.assertEqual(split_identifier_tokens("C_000042"), ["c_000042"])
        self.assertEqual(split_identifier_tokens("C_UNK"), ["c_unk"])
        self.assertEqual(split_identifier_tokens("L_000007"), ["l_000007"])
        self.assertEqual(split_identifier_tokens("L_UNK"), ["l_unk"])
        self.assertEqual(split_identifier_tokens("v0"), ["v0"])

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

        # Out-of-sample evaluation on disjoint `exam_goals`
        rand_exam_r5 = self._random_baseline_recall(self.exam_goals, k=5)
        ev_exam_2step = evaluate_finder(two_step, self.exam_goals, k=5)
        ev_exam_most = evaluate_finder(most_used, self.exam_goals, k=5)
        self.assertEqual(ev_exam_2step["mean_recall_at_k"], 1.0)
        self.assertGreater(ev_exam_most["mean_recall_at_k"], rand_exam_r5 + 0.40)

    def test_two_step_search_unfolds_rhs_defs_to_surface_2hop_theorems(self) -> None:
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

    def test_most_used_finder_matches_r8_extract_29_primitives_5pct_cutoff_and_manifest(self) -> None:
        self.assertEqual(len(CORE_UBIQUITOUS_PRIMITIVES), 29)
        self.assertAlmostEqual(UBIQUITOUS_DOC_FREQ_THRESHOLD, 0.05)

        # Build 40 training goals:
        # - `Eq.refl`, `rfl`, `Classical.choice`: core 29 primitives -> dropped
        # - `PhysProof.Quantum.chshWrapper`: in 5/40 = 12.5% (> 5%) -> dropped
        # - `PhysProof.Quantum.bellCorrelator_tsirelson_bound`: in 2/40 = 5.0% (<= 5%) -> KEPT (rank 1)
        # - `PhysProof.YangMills.su2TraceKernel_upper`: in 1/40 = 2.5% (<= 5%) -> KEPT (rank 2)
        train_goals: list[GoalRecord] = []
        for idx in range(40):
            gold = ["Eq.refl", "rfl", "Classical.choice", "PhysProof.Util.plumbing_tag"]
            if idx < 5:
                gold.append("PhysProof.Quantum.chshWrapper")
            if idx < 2:
                gold.append("PhysProof.Quantum.bellCorrelator_tsirelson_bound")
            if idx == 0:
                gold.append("PhysProof.YangMills.su2TraceKernel_upper")
            train_goals.append(
                GoalRecord(
                    goal_id=f"tr_{idx}",
                    statement=f"theorem tr_{idx} : True",
                    split="train",
                    gold_premises=tuple(gold),
                )
            )
        finder = MostUsedFinder.from_training_goals(self.corpus, train_goals)
        ranked = finder.rank(self.exam_goals[1], k=5)
        names = [n for n, _ in ranked]
        self.assertNotIn("Eq.refl", names)
        self.assertNotIn("rfl", names)
        self.assertNotIn("Classical.choice", names)
        self.assertNotIn("PhysProof.Util.plumbing_tag", names)
        self.assertNotIn("PhysProof.Quantum.chshWrapper", names)
        self.assertEqual(names[0], "PhysProof.Quantum.bellCorrelator_tsirelson_bound")
        self.assertEqual(names[1], "PhysProof.YangMills.su2TraceKernel_upper")

        # Explicit ubiquitous manifest drops additional manifest-listed entries
        manifest_finder = MostUsedFinder.from_training_goals(
            self.corpus,
            train_goals,
            ubiquitous_manifest={"dropped_all": ["PhysProof.Quantum.bellCorrelator_tsirelson_bound"]},
        )
        m_names = [n for n, _ in manifest_finder.rank(self.exam_goals[1], k=5)]
        self.assertNotIn("PhysProof.Quantum.bellCorrelator_tsirelson_bound", m_names)
        self.assertEqual(m_names[0], "PhysProof.YangMills.su2TraceKernel_upper")


class TestNameHiddenAnonymization(unittest.TestCase):
    """Task 2.2 + M2: Zero-leak anonymization across const/proj/fvar/lit/binders + shuffled corpus."""

    def setUp(self) -> None:
        self.corpus, _, self.practice_goals, self.exam_goals = _build_synthetic_mini_corpus()

    def test_anonymizer_deterministic_wipes_all_leaks_shuffles_and_preserves_isomorphism(self) -> None:
        goal = self.practice_goals[0]
        b1 = anonymize_corpus_and_goal(self.corpus, goal, salt="test-salt-r8")
        b2 = anonymize_corpus_and_goal(self.corpus, goal, salt="test-salt-r8")
        self.assertEqual(b1.symbol_map, b2.symbol_map)
        self.assertEqual(b1.lit_map, b2.lit_map)
        self.assertEqual(b1.goal, b2.goal)
        self.assertEqual(b1.corpus, b2.corpus)

        # Shared contract with `teach-1`: 9 pure logical primitives only; `Nat` anonymized too!
        self.assertEqual(
            DEFAULT_PRIMITIVE_CONSTANTS,
            frozenset({"Eq", "Iff", "And", "Or", "Not", "True", "False", "Exists", "HEq"}),
        )
        self.assertIn("Nat", b1.symbol_map)

        # Every non-primitive constant maps to 1-based 6-digit `C_000001`.. and literals to `L_000001`..
        for orig, opaque in b1.symbol_map.items():
            self.assertRegex(opaque, r"^C_\d{6}$")
            self.assertNotEqual(orig, opaque)
        for orig_lit, opaque_lit in b1.lit_map.items():
            self.assertRegex(opaque_lit, r"^L_\d{6}$")
            self.assertNotEqual(orig_lit, opaque_lit)
        self.assertIn("nat:42", b1.lit_map)
        self.assertIn("str:PhysProof.Quantum.goalSecretString", b1.lit_map)

        # Unique qualified & short names align to the exact same opaque ID
        self.assertEqual(
            b1.symbol_map["PhysProof.Quantum.bellCorrelator"],
            b1.symbol_map["bellCorrelator"],
        )
        # `proj.type_name` is in `symbol_map` and anonymized consistently across corpus & goal
        self.assertIn("PhysProof.Quantum.BellStateStruct", b1.symbol_map)

        # Module, theorem_name, source_module, imports, and origin strings are stripped
        self.assertEqual(b1.goal.theorem_name, "")
        self.assertEqual(b1.goal.source_module, "")
        self.assertEqual(b1.goal.imports, ())
        for rec in b1.corpus:
            self.assertEqual(rec.module, "")
            self.assertEqual(rec.origin, "")

        # Deterministic corpus shuffle destroys original `(library, module, name)` index ordering
        orig_mapped_order = [b1.symbol_map.get(r.name, r.name) for r in self.corpus]
        anon_actual_order = [r.name for r in b1.corpus]
        self.assertEqual(set(orig_mapped_order), set(anon_actual_order))
        self.assertNotEqual(orig_mapped_order, anon_actual_order)
        # Non-monotonic relative to original indices
        orig_pos = {name: idx for idx, name in enumerate(orig_mapped_order)}
        perm_indices = [orig_pos[n] for n in anon_actual_order]
        self.assertNotEqual(perm_indices, sorted(perm_indices))

        # Zero substring leakage across const, proj.type_name, fvar, lit, binders, modules, names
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
            "TauCeti",
            "Quantum",
            "bellCorrelator",
            "chshWrapper",
            "tsirelson",
            "chsh_upper_check",
            "BellStateStruct",
            "localWitnessFVar",
            "goalFVar",
            "secretLabel",
            "goalSecretString",
            "physProofHamiltonian",
            "physProofGoalBinder",
            "physProofState",
            "physProofBinder",
            "alexandrovIntervalCard",
            "wilsonPlaquetteAction",
            "landauerErasureCost",
        ):
            self.assertNotIn(forbidden_substr, serialized)

        # Strict Expr graph isomorphism holds on both goal and corpus records (incl. proj/fvar/lit/binder)
        self.assertTrue(
            verify_expr_graph_isomorphism(
                goal.expr_graph, b1.goal.expr_graph, b1.symbol_map, lit_map=b1.lit_map
            )
        )
        orig_chsh = next(r for r in self.corpus if r.name == "PhysProof.Quantum.chshWrapper")
        anon_chsh = next(r for r in b1.corpus if r.name == b1.symbol_map["PhysProof.Quantum.chshWrapper"])
        self.assertTrue(
            verify_expr_graph_isomorphism(
                orig_chsh.expr_graph, anon_chsh.expr_graph, b1.symbol_map, lit_map=b1.lit_map
            )
        )

        # Tampering with topology OR leaking proj.type_name breaks isomorphism check
        tampered_edge = json.loads(json.dumps(b1.goal.expr_graph))
        tampered_edge["edges"].pop()
        self.assertFalse(verify_expr_graph_isomorphism(goal.expr_graph, tampered_edge, b1.symbol_map))

        tampered_proj = json.loads(json.dumps(b1.goal.expr_graph))
        for nd in tampered_proj["nodes"]:
            if nd["kind"] == "proj":
                nd["type_name"] = "PhysProof.Quantum.BellStateStruct"
        self.assertFalse(verify_expr_graph_isomorphism(goal.expr_graph, tampered_proj, b1.symbol_map))

    def test_anonymizer_blocks_proj_fvar_lit_and_binder_leaks(self) -> None:
        # Dedicated negative control for `r8_teach_anon_proj_type_leak_disabled` mutant
        goal = self.practice_goals[0]
        bundle = anonymize_corpus_and_goal(self.corpus, goal, salt="proj-leak-check")
        proj_nodes = [n for n in bundle.goal.expr_graph["nodes"] if n["kind"] == "proj"]
        self.assertEqual(len(proj_nodes), 1)
        self.assertRegex(proj_nodes[0]["type_name"], r"^C_\d{6}$")
        self.assertNotIn("PhysProof", proj_nodes[0]["type_name"])
        lit_nodes = [n for n in bundle.goal.expr_graph["nodes"] if n["kind"] == "lit"]
        self.assertEqual(len(lit_nodes), 2)
        for ln in lit_nodes:
            self.assertRegex(ln["value"], r"^L_\d{6}$")
        self.assertTrue(
            verify_expr_graph_isomorphism(
                goal.expr_graph, bundle.goal.expr_graph, bundle.symbol_map, lit_map=bundle.lit_map
            )
        )

    def test_anonymizer_wipes_unicode_binders_strict_implicit_and_primitives(self) -> None:
        # V2-M2B: Unicode binders `α`, `ψ`, `L₁` and `⦃...⦄` strict-implicit binders MUST be alpha-renamed
        # to `v0, v1, v2`, and `Nat`/`Int`/`Real`/`List`/`H` anonymized to `C_000001`..
        uni_goal = GoalRecord(
            goal_id="unicode_binder_goal",
            theorem_name="unicode_spectral_thm",
            source_module="PhysProof.Quantum.UnicodeMod",
            statement="theorem unicode_spectral_thm : ∀ {α : Type} ⦃ψ : H⦄ (L₁ : List α), PhysProof.Quantum.bellOp ψ L₁ = 42",
            constants=("PhysProof.Quantum.bellOp", "H", "List"),
            split="practice",
        )
        bundle = anonymize_corpus_and_goal(self.corpus[:4], uni_goal, salt="unicode-salt")
        anon_stmt = bundle.goal.statement
        for leaked in ("α", "ψ", "L₁", "List", "bellOp", "PhysProof", "Quantum", "unicode_spectral_thm", "42"):
            self.assertNotIn(leaked, anon_stmt)
        self.assertIn("{v0 : Type}", anon_stmt)
        self.assertIn("⦃v1 : C_", anon_stmt)
        self.assertIn("(v2 : C_", anon_stmt)
        self.assertIn("v1 v2", anon_stmt)
        self.assertIn("L_", anon_stmt)
        self.assertIn("List", bundle.symbol_map)
        self.assertRegex(bundle.symbol_map["List"], r"^C_\d{6}$")

    def test_name_match_degrades_to_chance_when_names_hidden_while_bm25_retains_structure(self) -> None:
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
        ev_named = evaluate_finder(NameMatchFinder(self.corpus), goals, k=5)
        self.assertEqual(ev_named["mean_recall_at_k"], 1.0)

        anon = anonymize_corpus_and_goals(self.corpus, goals)
        ev_anon_name = evaluate_finder(NameMatchFinder(anon.corpus), anon.goals, k=5)
        self.assertEqual(ev_anon_name["mean_recall_at_k"], 0.0)

        ev_anon_bm25 = evaluate_finder(BM25Finder(anon.corpus), anon.goals, k=5)
        self.assertEqual(ev_anon_bm25["mean_recall_at_k"], 1.0)


class TestAntiLeakageAndAbstention(unittest.TestCase):
    """Task 2.3 + C3: Low-DoF LOOCV abstention gate (PhysProof + TauCeti) & anti-leakage controls."""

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
        self.assertLessEqual(cal_g["candidate_grid_size"], 25)
        self.assertEqual(cal_g["cv_method"], "leave_one_out")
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

        with self.assertRaises(SplitLeakageError):
            assert_no_test_split_leakage(
                self.practice_goals,
                forbidden_goal_ids={self.practice_goals[0].goal_id},
            )

        with self.assertRaises(SplitLeakageError):
            coerce_goal_record(
                {
                    "goal_id": "leaked_proof",
                    "statement": "theorem t : True",
                    "proof_body": "by trivial",
                }
            )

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
        # Verifies PhysProof goal, TauCeti goal, TwoStepSearchFinder wrapping (T2 parity), and neural callable!
        pp_goal = self.practice_goals[0]
        tau_goal = self.practice_goals[1]
        self.assertLessEqual(len(ABSTENTION_DOMAIN_FRAC_GRID) * len(ABSTENTION_CONFIDENCE_GRID), 25)

        bm25_gate = AbstentionGate(
            BM25Finder(self.corpus),
            thresholds=AbstentionThresholds(
                min_physproof_or_tauceti_const_fraction=0.20,
                min_confidence=0.10,
            ),
        )
        dec = bm25_gate.decide(pp_goal, k=5)
        self.assertTrue(dec.show_premises)
        self.assertFalse(dec.abstained)
        self.assertEqual(dec.reasons, ())
        self.assertGreater(dec.features.physproof_or_tauceti_const_fraction, 0.5)
        self.assertGreater(len(bm25_gate.rank(pp_goal, k=5)), 0)

        # C3: TauCeti goal recognized as domain goal (`physproof_or_tauceti_const_fraction == 1.0`)
        dec_tau = bm25_gate.decide(tau_goal, k=5)
        self.assertTrue(dec_tau.show_premises)
        self.assertAlmostEqual(dec_tau.features.physproof_or_tauceti_const_fraction, 1.0, places=6)

        # C3: Wraps `TwoStepSearchFinder` identically to neural finders (T2 parity)
        twostep_gate = AbstentionGate(
            TwoStepSearchFinder(self.corpus, module_imports=self.mod_imports),
            thresholds=AbstentionThresholds(
                min_physproof_or_tauceti_const_fraction=0.20,
                min_confidence=0.10,
            ),
        )
        dec_ts = twostep_gate.decide(pp_goal, k=5)
        self.assertTrue(dec_ts.show_premises)
        self.assertGreater(len(twostep_gate.rank(pp_goal, k=5)), 0)

        # Scale invariance & smoothness across zero check (Minor Polish #2):
        # multiplying all scores by 100.0 leaves confidence unchanged, and dipping slightly below 0
        # causes no discontinuous jump!
        raw_a = [("a", 0.92), ("b", 0.30), ("c", 0.05), ("d", 0.01), ("e", 0.01)]
        raw_b = [(n, s * 100.0) for n, s in raw_a]
        f_a = compute_abstention_features(pp_goal, raw_a)
        f_b = compute_abstention_features(pp_goal, raw_b)
        self.assertAlmostEqual(f_a.scale_invariant_confidence, f_b.scale_invariant_confidence, places=6)
        self.assertAlmostEqual(f_a.top1_zscore, f_b.top1_zscore, places=6)

        cos_pos = [("a", 0.80), ("b", 0.20), ("c", 0.10), ("d", 0.05), ("e", 0.00)]
        cos_neg = [("a", 0.80), ("b", 0.20), ("c", 0.10), ("d", 0.05), ("e", -0.01)]
        f_pos = compute_abstention_features(pp_goal, cos_pos)
        f_neg = compute_abstention_features(pp_goal, cos_neg)
        self.assertLess(abs(f_pos.scale_invariant_confidence - f_neg.scale_invariant_confidence), 0.01)

        def dummy_neural_finder(_g: GoalRecord, _k: int) -> list[tuple[str, float]]:
            return raw_a

        neural_gate = AbstentionGate(
            dummy_neural_finder,
            thresholds=AbstentionThresholds(
                min_physproof_or_tauceti_const_fraction=0.20,
                min_confidence=0.25,
            ),
        )
        self.assertTrue(neural_gate.decide(pp_goal, k=3).show_premises)
        self.assertEqual(len(neural_gate.rank(pp_goal, k=3)), 3)

    def test_abstention_gate_abstains_on_mathlib_and_low_conf_goals(self) -> None:
        thresholds = AbstentionThresholds(
            min_physproof_or_tauceti_const_fraction=0.10,
            min_confidence=0.25,
        )

        # 1. Pure-Mathlib goal -> MUST abstain (`[]`)
        mathlib_goal = self.practice_goals[-1]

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
        self.assertIn("low_physproof_or_tauceti_const_fraction", dec_m.reasons)
        self.assertEqual(dec_m.features.physproof_or_tauceti_const_fraction, 0.0)
        self.assertEqual(g_mathlib.rank(mathlib_goal, k=5), [])

        # 2. PhysProof goal with flat/noisy predictions -> MUST abstain (`[]`)
        pp_goal = self.practice_goals[0]

        def flat_finder(_g: GoalRecord, _k: int) -> list[tuple[str, float]]:
            return [(f"Mathlib.Misc.Distractor{i}.unrelatedLemma_{i}", 0.10) for i in range(1, 11)]

        g_flat = AbstentionGate(flat_finder, thresholds=thresholds)
        dec_f = g_flat.decide(pp_goal, k=5)
        self.assertTrue(dec_f.abstained)
        self.assertIn("low_scale_invariant_confidence", dec_f.reasons)
        self.assertAlmostEqual(dec_f.features.scale_invariant_confidence, 0.0, places=5)
        self.assertEqual(g_flat.rank(pp_goal, k=5), [])

        # 3. Low-DoF LOOCV calibration improves utility & abstains on pure-Mathlib hurt goals
        help_labels = {
            "prac_quantum_1": 1.0,
            "prac_tauceti_1": 1.0,
            "prac_causet_1": 1.0,
            "prac_ym_1": 1.0,
            "prac_thermo_1": 1.0,
            "prac_mathlib_pure_1": -2.0,
            "prac_mathlib_pure_2": -2.0,
        }
        cal_gate = AbstentionGate(BM25Finder(self.corpus))
        cal_summary = cal_gate.calibrate(self.practice_goals, help_labels=help_labels, k=5)
        self.assertLessEqual(cal_summary["candidate_grid_size"], 25)
        self.assertEqual(cal_summary["cv_method"], "leave_one_out")
        self.assertGreater(cal_summary["loocv_utility"], cal_summary["always_show_utility"])
        self.assertEqual(cal_gate.rank(mathlib_goal, k=5), [])
        self.assertGreater(len(cal_gate.rank(pp_goal, k=5)), 0)

        feats_neg = compute_abstention_features(pp_goal, [("a", -1.0), ("b", -1.0), ("c", -1.0)])
        self.assertAlmostEqual(feats_neg.top10_entropy, 1.0, places=5)


class TestPreRegisteredStatisticalEvaluators(unittest.TestCase):
    """Task 2.4 + C2 + M4 + M5 + Minor #2: Exact stats, empty-gold/sorry exclusion, module-clustered CI, T3 control."""

    def test_recall_at_k_mrr_and_evaluate_finder_excludes_empty_gold_and_sorry(self) -> None:
        ranked = [("a", 3.0), ("a", 2.5), ("b", 2.0), ("c", 1.0)]
        self.assertAlmostEqual(recall_at_k(ranked, ["b", "c"], k=2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, ["b", "c"], k=3), 1.0)
        self.assertAlmostEqual(mrr(ranked, ["c"]), 1.0 / 3.0)
        self.assertAlmostEqual(mrr(ranked, ["a"]), 1.0)
        self.assertEqual(recall_at_k(ranked, [], k=5), 0.0)
        self.assertEqual(recall_at_k(ranked, ["a"], k=0), 0.0)
        self.assertEqual(mrr(ranked, ["missing"]), 0.0)

        # C2/M4: `evaluate_finder` excludes `gold == []` and `sorryAx` records from mean Recall@k!
        dummy = lambda _g, _k: [("target_a", 1.0)]
        mixed_goals = [
            GoalRecord(goal_id="g_ok", statement="x", gold_premises=("target_a",), source_module="M1"),
            GoalRecord(goal_id="g_empty", statement="x", gold_premises=(), source_module="M2"),
            GoalRecord(goal_id="g_sorry_gold", statement="x", gold_premises=("sorryAx",), source_module="M3"),
            GoalRecord(
                goal_id="g_sorry_flag",
                statement="x",
                gold_premises=("target_a",),
                has_sorry=True,
                source_module="M4",
            ),
        ]
        ev = evaluate_finder(dummy, mixed_goals, k=5)
        self.assertEqual(ev["total_goals"], 4)
        self.assertEqual(ev["n_goals"], 1)
        self.assertEqual(ev["excluded_empty_gold_count"], 1)
        self.assertEqual(ev["excluded_sorry_count"], 2)
        self.assertEqual(ev["mean_recall_at_k"], 1.0)
        self.assertEqual(ev["mean_mrr"], 1.0)

    def test_exact_mcnemar_two_sided_parity_with_round7(self) -> None:
        r_5_1 = exact_mcnemar_two_sided(5, 1)
        self.assertAlmostEqual(r_5_1["p_value_two_sided"], 0.21875, places=8)
        self.assertFalse(r_5_1["significant_at_alpha"])
        self.assertFalse(r_5_1["meets_t2_gate"])

        r_6_0 = exact_mcnemar_two_sided(6, 0)
        self.assertAlmostEqual(r_6_0["p_value_two_sided"], 0.03125, places=8)
        self.assertTrue(r_6_0["significant_at_alpha"])
        self.assertTrue(r_6_0["meets_t2_gate"])

        r_0_6 = exact_mcnemar_two_sided(0, 6)
        self.assertAlmostEqual(r_0_6["p_value_two_sided"], 0.03125, places=8)
        self.assertTrue(r_0_6["significant_at_alpha"])
        self.assertFalse(r_0_6["meets_t2_gate"])

        for b, c in ((0, 0), (1, 1), (2, 0), (4, 0), (5, 1), (6, 0), (8, 1), (7, 2), (10, 3)):
            ours = exact_mcnemar_two_sided(b, c)
            ref = er.exact_mcnemar_two_sided(b, c)
            self.assertEqual(ours["p_value_two_sided"], ref["p_value_two_sided"])
            self.assertEqual(ours["significant_at_alpha"], ref["significant_at_alpha"])

        for bad_b, bad_c in ((-1, 0), (0, -1), (True, 1), (1, False)):
            with self.assertRaises(TeachBaselinesError):
                exact_mcnemar_two_sided(bad_b, bad_c)  # type: ignore[arg-type]
        with self.assertRaises(TeachBaselinesError):
            exact_mcnemar_two_sided(5, 1, alpha=1.2)

    def test_module_clustered_bootstrap_ci_and_positive_t1_t2_t3_gates(self) -> None:
        base = [0.40, 0.50, 0.30, 0.45, 0.55] * 10  # 50 goals across 25 distinct modules
        modules = [f"PhysProof.Mod{i % 25:02d}" for i in range(len(base))]
        cand_t1 = [min(1.0, x + 0.12) for x in base]
        g3_ctrl = [min(1.0, x + 0.02) for x in base]
        g3 = [min(1.0, x + 0.07) for x in base]

        ci1 = paired_bootstrap_ci(cand_t1, base, n_boot=5000, seed=12345)
        ci1_repeat = paired_bootstrap_ci(cand_t1, base, n_boot=5000, seed=12345)
        self.assertEqual(ci1, ci1_repeat)
        self.assertTrue(ci1["ci_gt_zero"])
        self.assertTrue(ci1["meets_t1_gate"])

        cl1 = module_clustered_bootstrap_ci(cand_t1, base, modules, n_boot=5000, seed=12345)
        self.assertEqual(cl1["n_clusters"], 25)
        self.assertAlmostEqual(cl1["observed_delta"], ci1["observed_delta"], places=6)
        self.assertTrue(cl1["ci_gt_zero"])
        self.assertTrue(cl1["meets_t1_gate"])

        # Concentrated lift in only 1 of 5 modules has wider module-clustered CI crossing 0
        small_mods = [f"PhysProof.Mod{i % 5}" for i in range(20)]
        conc_a = [1.0 if i % 5 == 0 else 0.5 for i in range(20)]
        conc_b = [0.5] * 20
        cl_conc = module_clustered_bootstrap_ci(conc_a, conc_b, small_mods, n_boot=5000, seed=7)
        self.assertLessEqual(cl_conc["ci_low"], 0.0)
        self.assertFalse(cl_conc["ci_gt_zero"])

        # Positive control for all-6-baselines T1 (>=25 files, dedup, tactic/meta filtered)
        # + 4-arm T2 (no_search + two_step_ungated + two_step_gated + stratum)
        # + T3 (>=50 G2 / >=100 G3 + g1 + g3_ctrl) + M5
        all_six_baselines = {
            "bm25": base,
            "name_match": [max(0.0, x - 0.02) for x in base],
            "hybrid_bm25_name": [min(1.0, x + 0.01) for x in base],
            "two_step_search": [min(1.0, x + 0.02) for x in base],
            "most_used": [max(0.0, x - 0.05) for x in base],
            "same_file_top10": [min(1.0, x + 0.03) for x in base],
        }
        self.assertEqual(set(all_six_baselines.keys()), set(ALL_BASELINE_NAMES))
        report = evaluate_t1_t2_t3_gates(
            t1_candidate_scores=cand_t1,
            t1_baselines=all_six_baselines,
            t1_modules=modules,
            t1_type_graph_dedup_verified=True,
            tactic_meta_filtered=True,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            g3_scores=g3,
            g1_scores=base,
            g3_ctrl_scores=g3_ctrl,
            t3_modules=modules,
            t3_g2_added_theorems=T3_MIN_NEW_THEOREMS_G2,
            t3_g3_cumulative_added_theorems=T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
            prover_model="Gemini Neon (XHigh)",
            n_boot=2000,
        )
        self.assertTrue(report["all_passed"])
        self.assertEqual(report["t1_retrieval_gate"]["status"], "passed")
        self.assertTrue(report["t1_retrieval_gate"]["all_6_baselines_checked"])
        self.assertEqual(report["t1_retrieval_gate"]["t1_distinct_files_count"], 25)
        self.assertTrue(report["t1_retrieval_gate"]["t1_sufficient_files"])
        self.assertTrue(report["t1_retrieval_gate"]["t1_type_graph_dedup_verified"])
        self.assertTrue(report["t1_retrieval_gate"]["tactic_meta_filtered"])
        self.assertTrue(report["t1_retrieval_gate"]["beats_all_baselines"])
        self.assertTrue(report["t1_retrieval_gate"]["meets_t1_gate"])
        self.assertIn("module_clustered_ci", report["t1_retrieval_gate"]["per_baseline"]["same_file_top10"])
        self.assertEqual(report["t2_solve_rate_gate"]["required_arms"], list(T2_REQUIRED_ARMS))
        self.assertTrue(report["t2_solve_rate_gate"]["beats_no_search"])
        self.assertEqual(report["t2_solve_rate_gate"]["t2_classification"], "LEARNED_RETRIEVAL_WIN")
        self.assertTrue(report["t2_solve_rate_gate"]["meets_t2_gate"])
        self.assertIn("t3_self_improvement_gate", report)
        self.assertEqual(report["t3_self_improvement_gate"]["status"], "passed")
        self.assertTrue(report["t3_self_improvement_gate"]["meets_t3_gate"])
        self.assertTrue(report["t3_self_improvement_gate"]["beats_g3_ctrl_ci_gt_zero"])
        self.assertEqual(report["epistemic_label"], EPISTEMIC_LABEL)
        self.assertEqual(report["kernel_authority"], KERNEL_AUTHORITY)
        self.assertFalse(report["autonomous_rsi_default_enabled"])
        self.assertEqual(report["prover_model"], "Gemini Neon (XHigh)")
        self.assertIn("g3_vs_g3_ctrl_module_clustered_ci", report["t3_self_improvement_gate"])
        assert_zero_pii(json.dumps(report, sort_keys=True), context="test_t1_t2_t3")

        # Invalid cluster count fails closed
        with self.assertRaises(TeachBaselinesError):
            module_clustered_bootstrap_ci([0.5, 0.6], [0.4, 0.5], ["OnlyMod", "OnlyMod"])

    def _valid_t1_t3_kwargs(self) -> dict:
        g1 = [0.40, 0.50, 0.30, 0.45, 0.55] * 10
        g3 = [min(1.0, x + 0.12) for x in g1]
        g3_ctrl = [min(1.0, x + 0.02) for x in g1]
        mods = [f"PhysProof.Mod{i % 25:02d}" for i in range(len(g1))]
        baselines = {name: list(g1) for name in ALL_BASELINE_NAMES}
        return {
            "t1_candidate_scores": g3,
            "t1_baselines": baselines,
            "t1_modules": mods,
            "t1_type_graph_dedup_verified": True,
            "tactic_meta_filtered": True,
            "g3_scores": g3,
            "g1_scores": g1,
            "g3_ctrl_scores": g3_ctrl,
            "t3_modules": mods,
            "t3_g2_added_theorems": 50,
            "t3_g3_cumulative_added_theorems": 100,
        }

    def test_t2_abstention_gate_only_gain_rejected(self) -> None:
        # V2-C2B negative control (also kills `r8_teach_t2_gated_arm_check_disabled` mutant):
        # vs_no_search = 11-0 (p < 0.05), vs_ungated = 13-0 (p < 0.05), vs_gated = 1-0 (p = 1.0)
        # -> MUST return `meets_t2_gate == False` and `t2_classification == "ABSTENTION_GATE_ONLY_GAIN"`!
        kw = self._valid_t1_t3_kwargs()
        report = evaluate_t1_t2_t3_gates(
            **kw,
            t2_vs_no_search_b_wins=11,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=13,
            t2_c_losses=0,
            t2_vs_gated_b_wins=1,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=1,
            t2_mathlib_net_wins=12,
            n_boot=1000,
        )
        self.assertTrue(report["t2_solve_rate_gate"]["beats_no_search"])
        self.assertTrue(report["t2_solve_rate_gate"]["beats_two_step_ungated"])
        self.assertFalse(report["t2_solve_rate_gate"]["beats_two_step_gated"])
        self.assertFalse(report["t2_solve_rate_gate"]["meets_t2_gate"])
        self.assertEqual(report["t2_solve_rate_gate"]["t2_classification"], "ABSTENTION_GATE_ONLY_GAIN")
        self.assertFalse(report["all_passed"])

        # Stratum regression check: beating all 3 control arms while regressing on Mathlib (-1) or PhysProof (0) fails T2
        for pp_net, ml_net in ((0, 8), (8, -1)):
            rep_strat = evaluate_t1_t2_t3_gates(
                **kw,
                t2_vs_no_search_b_wins=10,
                t2_vs_no_search_c_losses=0,
                t2_b_wins=10,
                t2_c_losses=0,
                t2_vs_gated_b_wins=8,
                t2_vs_gated_c_losses=0,
                t2_physproof_net_wins=pp_net,
                t2_mathlib_net_wins=ml_net,
                n_boot=1000,
            )
            self.assertFalse(rep_strat["t2_solve_rate_gate"]["meets_t2_gate"])
            self.assertEqual(rep_strat["t2_solve_rate_gate"]["t2_classification"], "STRATUM_REGRESSION_BLOCKED")

        # All-6-baselines T1 check fails if candidate fails even ONE baseline (e.g. same_file_top10)
        kw_one_fail = self._valid_t1_t3_kwargs()
        kw_one_fail["t1_baselines"]["same_file_top10"] = list(kw_one_fail["t1_candidate_scores"])
        rep_one_fail = evaluate_t1_t2_t3_gates(
            **kw_one_fail,
            t2_vs_no_search_b_wins=10,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=1000,
        )
        self.assertFalse(rep_one_fail["t1_retrieval_gate"]["beats_all_baselines"])
        self.assertFalse(rep_one_fail["t1_retrieval_gate"]["meets_t1_gate"])
        self.assertFalse(rep_one_fail["all_passed"])

    def test_t2_beats_old_search_not_no_search_rejected(self) -> None:
        # Negative control for 4th arm `no_search` (kills `r8_teach_t2_no_search_arm_check_disabled`):
        # beats two_step_ungated (10-0) AND two_step_gated (8-0) with p < 0.05, BUT fails to beat
        # no_search (2-1, p = 1.0) -> MUST classify as BEATS_OLD_SEARCH_NOT_NO_SEARCH (NOT T2 YES!).
        kw = self._valid_t1_t3_kwargs()
        report = evaluate_t1_t2_t3_gates(
            **kw,
            t2_vs_no_search_b_wins=2,
            t2_vs_no_search_c_losses=1,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=8,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=1000,
        )
        self.assertFalse(report["t2_solve_rate_gate"]["beats_no_search"])
        self.assertTrue(report["t2_solve_rate_gate"]["beats_two_step_ungated"])
        self.assertTrue(report["t2_solve_rate_gate"]["beats_two_step_gated"])
        self.assertFalse(report["t2_solve_rate_gate"]["meets_t2_gate"])
        self.assertEqual(
            report["t2_solve_rate_gate"]["t2_classification"],
            "BEATS_OLD_SEARCH_NOT_NO_SEARCH",
        )
        self.assertFalse(report["all_passed"])

    def test_t1_fail_closed_rejects_missing_baselines_missing_or_few_files_dedup_and_tactic_meta(self) -> None:
        # (a) Missing 1 of 6 baselines (`same_file_top10`) fails closed!
        kw_5 = self._valid_t1_t3_kwargs()
        del kw_5["t1_baselines"]["same_file_top10"]
        rep_5 = evaluate_t1_t2_t3_gates(
            **kw_5,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertFalse(rep_5["t1_retrieval_gate"]["all_6_baselines_checked"])
        self.assertEqual(rep_5["t1_retrieval_gate"]["missing_baselines"], ["same_file_top10"])
        self.assertEqual(rep_5["t1_retrieval_gate"]["status"], "incomplete_baselines")
        self.assertFalse(rep_5["t1_retrieval_gate"]["meets_t1_gate"])
        self.assertFalse(rep_5["all_passed"])

        # (b) Missing `t1_modules=None` fails closed!
        kw_nomod = self._valid_t1_t3_kwargs()
        kw_nomod["t1_modules"] = None
        rep_nomod = evaluate_t1_t2_t3_gates(
            **kw_nomod,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertEqual(rep_nomod["t1_retrieval_gate"]["status"], "not_tested_missing_modules")
        self.assertFalse(rep_nomod["t1_retrieval_gate"]["t1_sufficient_files"])
        self.assertFalse(rep_nomod["t1_retrieval_gate"]["meets_t1_gate"])

        # (c) Fewer than 25 distinct non-Validation files (e.g. 10 files) fails closed as `not_tested_insufficient_files`!
        kw_few = self._valid_t1_t3_kwargs()
        kw_few["t1_modules"] = [f"PhysProof.Mod{i % 10:02d}" for i in range(len(kw_few["t1_candidate_scores"]))]
        rep_few = evaluate_t1_t2_t3_gates(
            **kw_few,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertEqual(rep_few["t1_retrieval_gate"]["status"], "not_tested_insufficient_files")
        self.assertEqual(rep_few["t1_retrieval_gate"]["t1_distinct_files_count"], 10)
        self.assertFalse(rep_few["t1_retrieval_gate"]["t1_sufficient_files"])
        self.assertFalse(rep_few["t1_retrieval_gate"]["meets_t1_gate"])

        # (d) `t1_type_graph_dedup_verified=False` fails closed!
        kw_nodedup = self._valid_t1_t3_kwargs()
        kw_nodedup["t1_type_graph_dedup_verified"] = False
        rep_nodedup = evaluate_t1_t2_t3_gates(
            **kw_nodedup,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertEqual(rep_nodedup["t1_retrieval_gate"]["status"], "unverified_type_graph_dedup")
        self.assertFalse(rep_nodedup["t1_retrieval_gate"]["meets_t1_gate"])

        # (e) `tactic_meta_filtered=False` fails closed!
        kw_notm = self._valid_t1_t3_kwargs()
        kw_notm["tactic_meta_filtered"] = False
        rep_notm = evaluate_t1_t2_t3_gates(
            **kw_notm,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertEqual(rep_notm["t1_retrieval_gate"]["status"], "unfiltered_tactic_meta")
        self.assertFalse(rep_notm["t1_retrieval_gate"]["meets_t1_gate"])

    def _make_scorable_t1_theorem(
        self,
        mod: str,
        idx: int,
        *,
        gold: Sequence[str] = ("PhysProof.Entropy.dpi_bound",),
        has_sorry: bool = False,
        type_graph: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "name": f"{mod}.thm_{idx:03d}",
            "module": mod,
            "statement": f"∀ x : Nat, x = x",
            "used_theorems": list(gold),
            "has_sorry": has_sorry,
            "type_graph": type_graph or _sample_expr_graph(f"PhysProof.Tag{idx:03d}", f"PhysProof.Aux{idx:03d}"),
        }

    def test_t1_cutoff_commit_positive_scorable_files(self) -> None:
        # Positive control: every non-Validation touched file retains >= 1 scorable theorem after all filters.
        commits_enough = [
            {
                "commit": "a" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 3600,
                "touched_files": [f"PhysProof.New{i:02d}" for i in range(15)]
                + ["PhysProof.Validation.RootGates", "Mathlib.Tactic.Ring"],
                "theorems": [
                    self._make_scorable_t1_theorem(f"PhysProof.New{i:02d}", i) for i in range(15)
                ]
                + [
                    self._make_scorable_t1_theorem("PhysProof.Validation.RootGates", 900),
                    self._make_scorable_t1_theorem("Mathlib.Tactic.Ring", 901),
                ],
            },
            {
                "commit": "b" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 1800,
                "touched_files": [f"PhysProof.New{i:02d}" for i in range(15, 27)],
                "theorems": [
                    self._make_scorable_t1_theorem(f"PhysProof.New{i:02d}", i) for i in range(15, 27)
                ],
            },
            {
                "commit": "c" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 600,
                "touched_files": ["PhysProof.New99"],
                "theorems": [self._make_scorable_t1_theorem("PhysProof.New99", 99)],
            },
        ]
        res_ok = select_t1_cutoff_commit(commits_enough)
        self.assertEqual(res_ok["status"], "ready")
        self.assertTrue(res_ok["sufficient_files"])
        self.assertEqual(res_ok["cutoff_reason"], "reached_min_files")
        self.assertEqual(res_ok["closing_commit"], "b" * 40)
        self.assertEqual(res_ok["distinct_files_count"], 27)
        self.assertEqual(res_ok["scorable_files_count"], 27)
        self.assertEqual(res_ok["unscorable_touched_files_count"], 0)
        self.assertEqual(res_ok["excluded_forbidden_module_count"], 2)
        self.assertNotIn("PhysProof.New99", res_ok["distinct_files"])

    def test_t1_cutoff_commit_ignores_unscorable_touched_files(self) -> None:
        # Negative control (also kills `r8_teach_t1_cutoff_counts_unscorable_files` mutant):
        # Commit 1 touches 25 non-Validation PhysProof files, but 3 have 0 scorable theorems after filtering:
        #   - PhysProof.UnscorableSorry: only a `sorryAx` theorem
        #   - PhysProof.UnscorableTacticOnly: gold collapses to empty after ubiquitous + tactic/meta filter
        #   - PhysProof.UnscorableTrainDup: theorem duplicates training `type_graph`
        # Plus a 4th test subcase where a file is touched in `files` with 0 theorems (defs/docs only).
        # MUST NOT close early at 22 scorable files on Commit 1; MUST wait until Commit 2 reaches 25 scorable files!
        g_dup = _sample_expr_graph("PhysProof.TrainSharedA", "PhysProof.TrainSharedB")
        train_recs = [{"name": "Train.dup_seed", "module": "PhysProof.TrainMod", "type_graph": g_dup}]

        commit1_theorems = [
            self._make_scorable_t1_theorem(f"PhysProof.Scorable{i:02d}", i) for i in range(22)
        ] + [
            self._make_scorable_t1_theorem("PhysProof.UnscorableSorry", 101, has_sorry=True),
            self._make_scorable_t1_theorem(
                "PhysProof.UnscorableTacticOnly",
                102,
                gold=("Eq.refl", "congrFun'", "Mathlib.Tactic.Ring.Common.atom_pf", "Ring.hidden_tactic_helper"),
            ),
            self._make_scorable_t1_theorem("PhysProof.UnscorableTrainDup", 103, type_graph=g_dup),
        ]
        commit1_touched = [f"PhysProof.Scorable{i:02d}" for i in range(22)] + [
            "PhysProof.UnscorableSorry",
            "PhysProof.UnscorableTacticOnly",
            "PhysProof.UnscorableTrainDup",
        ]
        commits_wait_for_25 = [
            {
                "commit": "1" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 3600,
                "touched_files": commit1_touched,
                "theorems": commit1_theorems,
            },
            {
                "commit": "2" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 1800,
                "touched_files": ["PhysProof.Scorable22", "PhysProof.Scorable23", "PhysProof.Scorable24"],
                "theorems": [
                    self._make_scorable_t1_theorem(f"PhysProof.Scorable{i:02d}", i) for i in range(22, 25)
                ],
            },
            {
                "commit": "3" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 600,
                "touched_files": ["PhysProof.Scorable99"],
                "theorems": [self._make_scorable_t1_theorem("PhysProof.Scorable99", 99)],
            },
        ]
        res_waited = select_t1_cutoff_commit(
            commits_wait_for_25,
            ubiquitous_premises=CORE_UBIQUITOUS_PRIMITIVES | {"congrFun'"},
            tactic_meta_constants={"Ring.hidden_tactic_helper"},
            train_records=train_recs,
        )
        self.assertEqual(res_waited["status"], "ready")
        self.assertEqual(res_waited["closing_commit"], "2" * 40)
        self.assertEqual(res_waited["commits_included"], 2)
        self.assertEqual(res_waited["distinct_files_count"], 25)
        self.assertEqual(res_waited["scorable_files_count"], 25)
        self.assertEqual(res_waited["touched_files_count"], 28)
        self.assertEqual(res_waited["unscorable_touched_files_count"], 3)
        self.assertEqual(
            res_waited["unscorable_touched_files"],
            [
                "PhysProof.UnscorableSorry",
                "PhysProof.UnscorableTacticOnly",
                "PhysProof.UnscorableTrainDup",
            ],
        )
        self.assertEqual(res_waited["excluded_sorry_count"], 1)
        self.assertEqual(res_waited["excluded_empty_gold_count"], 1)
        self.assertEqual(res_waited["excluded_train_type_graph_dup_count"], 1)
        self.assertNotIn("PhysProof.Scorable99", res_waited["distinct_files"])

        # Same 25 touched / 22 scorable files with NO second commit before cutoff -> MUST fail closed!
        commits_only_22_scorable = [
            commits_wait_for_25[0],
            {
                "commit": "4" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 120,
                "files": ["PhysProof.DefsOnlyNoTheorems"],
                "theorems": [],
            },
            {
                "commit": "5" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS + 100,  # strictly past cutoff -> ignored
                "theorems": [self._make_scorable_t1_theorem(f"PhysProof.Late{i:02d}", 200 + i) for i in range(10)],
            },
        ]
        res_fail = select_t1_cutoff_commit(
            commits_only_22_scorable,
            ubiquitous_premises=CORE_UBIQUITOUS_PRIMITIVES | {"congrFun'"},
            tactic_meta_constants={"Ring.hidden_tactic_helper"},
            train_records=train_recs,
        )
        self.assertEqual(res_fail["status"], "not_tested_insufficient_files")
        self.assertFalse(res_fail["sufficient_files"])
        self.assertEqual(res_fail["distinct_files_count"], 22)
        self.assertEqual(res_fail["scorable_files_count"], 22)
        self.assertEqual(res_fail["touched_files_count"], 26)
        self.assertEqual(res_fail["unscorable_touched_files_count"], 4)
        self.assertIn("PhysProof.DefsOnlyNoTheorems", res_fail["unscorable_touched_files"])

    def test_t1_cutoff_commit_and_type_graph_dedup_helpers(self) -> None:
        # Reaches time cutoff with only 12 scorable files -> fail-closed `not_tested_insufficient_files`
        commits_few = [
            {
                "commit": "d" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS - 100,
                "theorems": [self._make_scorable_t1_theorem(f"PhysProof.New{i:02d}", i) for i in range(12)],
            },
            {
                "commit": "e" * 40,
                "unix_ts": T1_CUTOFF_UNIX_TS + 100,  # strictly past cutoff -> ignored
                "theorems": [self._make_scorable_t1_theorem(f"PhysProof.Late{i:02d}", 100 + i) for i in range(30)],
            },
        ]
        res_few = select_t1_cutoff_commit(commits_few)
        self.assertEqual(res_few["status"], "not_tested_insufficient_files")
        self.assertEqual(res_few["distinct_files_count"], 12)

        # type_graph deduplication against training
        g_dup = _sample_expr_graph("PhysProof.A", "PhysProof.B")
        g_fresh = _sample_expr_graph("PhysProof.FreshX", "PhysProof.FreshY")
        train_recs = [{"name": "Train.t0", "module": "PhysProof.Train", "type_graph": g_dup}]
        t1_recs = [
            {"name": "T1.dup", "module": "PhysProof.New01", "type_graph": g_dup},
            {"name": "T1.fresh", "module": "PhysProof.New02", "type_graph": g_fresh},
        ]
        kept, dropped = deduplicate_t1_against_train(t1_recs, train_recs)
        self.assertEqual([r["name"] for r in kept], ["T1.fresh"])
        self.assertEqual([d["goal_id"] for d in dropped], ["T1.dup"])
        assert_t1_type_graph_dedup(kept, train_recs)
        with self.assertRaises(SplitLeakageError):
            assert_t1_type_graph_dedup(t1_recs, train_recs)

    def test_t3_added_theorem_floor_fail_closed(self) -> None:
        # < 50 G2 or < 100 cumulative G3 -> `not_tested_insufficient_new_theorems` and `meets_t3_gate == False`
        self.assertTrue(check_t3_added_theorem_floor(g2_added_theorems=50, g3_cumulative_added_theorems=100)["meets_floor"])
        for bad_g2, bad_g3 in ((49, 100), (50, 99), (None, 120), (60, None)):
            chk = check_t3_added_theorem_floor(
                g2_added_theorems=bad_g2,
                g3_cumulative_added_theorems=bad_g3,
            )
            self.assertEqual(chk["status"], "not_tested_insufficient_new_theorems")
            self.assertFalse(chk["meets_floor"])
            self.assertTrue(chk["skip_gpu_training"])

        kw = self._valid_t1_t3_kwargs()
        kw["t3_g2_added_theorems"] = 49
        kw["t3_g3_cumulative_added_theorems"] = 90
        rep = evaluate_t1_t2_t3_gates(
            **kw,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=500,
        )
        self.assertEqual(rep["t3_self_improvement_gate"]["status"], "not_tested_insufficient_new_theorems")
        self.assertTrue(rep["t3_self_improvement_gate"]["skip_gpu_training"])
        self.assertFalse(rep["t3_self_improvement_gate"]["meets_t3_gate"])
        self.assertFalse(rep["all_passed"])

    def test_t3_self_improvement_gate_rejects_unbeaten_g3_ctrl_and_banned_models(self) -> None:
        # Negative control for `r8_teach_t3_ctrl_gate_disabled`:
        # `g3` beats `g1` by +12 pp, BUT `g3_ctrl` ALSO achieves +12 pp (no real self-improvement!) -> MUST FAIL T3!
        # Keep `t3_modules=None` on this first call so the theorem-level `t3_ctrl_beats` guard is isolated cleanly.
        kw = self._valid_t1_t3_kwargs()
        kw["g3_ctrl_scores"] = list(kw["g3_scores"])
        kw["t3_modules"] = None
        report = evaluate_t1_t2_t3_gates(
            **kw,
            t2_vs_no_search_b_wins=9,
            t2_vs_no_search_c_losses=0,
            t2_b_wins=10,
            t2_c_losses=0,
            t2_vs_gated_b_wins=7,
            t2_vs_gated_c_losses=0,
            t2_physproof_net_wins=5,
            t2_mathlib_net_wins=2,
            n_boot=2000,
        )
        self.assertTrue(report["t3_self_improvement_gate"]["beats_g1_by_3pp_ci_gt_zero"])
        self.assertFalse(report["t3_self_improvement_gate"]["beats_g3_ctrl_ci_gt_zero"])
        self.assertFalse(report["t3_self_improvement_gate"]["meets_t3_gate"])
        self.assertFalse(report["all_passed"])

        # M5: Banned/non-standard models rejected fail-closed by model_policy
        for bad_model in ("flash", "Gemini Carbon (High)", "Gemini 4 Argon"):
            with self.subTest(bad_model=bad_model):
                with self.assertRaises(ModelPolicyViolationError):
                    evaluate_t1_t2_t3_gates(
                        **kw,
                        t2_vs_no_search_b_wins=9,
                        t2_vs_no_search_c_losses=0,
                        t2_b_wins=10,
                        t2_c_losses=0,
                        t2_vs_gated_b_wins=7,
                        t2_vs_gated_c_losses=0,
                        t2_physproof_net_wins=5,
                        t2_mathlib_net_wins=2,
                        prover_model=bad_model,
                        n_boot=500,
                    )

        # Invalid bootstrap inputs fail closed
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([], [])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([0.5, 0.6], [0.5])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([math.nan, 0.5], [0.5, 0.5])
        with self.assertRaises(TeachBaselinesError):
            paired_bootstrap_ci([True, False], [0.0, 1.0])  # type: ignore[list-item]

    def test_same_file_top10_causal_ordering_tiebreak_and_exam_fallback(self) -> None:
        corpus = [
            PremiseRecord(name="PhysProof.Defs.lemma_a", module="PhysProof.Defs", usage_count=5),
            PremiseRecord(name="PhysProof.Defs.lemma_b", module="PhysProof.Defs", usage_count=50),
            PremiseRecord(name="PhysProof.Defs.lemma_c", module="PhysProof.Defs", usage_count=10),
            PremiseRecord(name="PhysProof.Defs.future_secret", module="PhysProof.Defs", usage_count=99),
            PremiseRecord(
                name="Mathlib.Tactic.Ring.Common.mul_pf_left",
                module="Mathlib.Tactic.Ring.Common",
                usage_count=500,
            ),
            PremiseRecord(
                name="Ring.hidden_tactic_helper",
                module="Mathlib.Algebra.Ring.Basic",
                usage_count=400,
            ),
        ]
        file_history = [
            {
                "module": "PhysProof.Quantum.FileA",
                "name": "PhysProof.Quantum.FileA.t0",
                "decl_index": 0,
                "used_theorems": [
                    "PhysProof.Defs.lemma_a",
                    "PhysProof.Defs.lemma_c",
                    "Mathlib.Tactic.Ring.Common.mul_pf_left",
                    "Ring.hidden_tactic_helper",
                ],
            },
            {
                "module": "PhysProof.Quantum.FileA",
                "name": "PhysProof.Quantum.FileA.t1",
                "decl_index": 1,
                "used_theorems": ["PhysProof.Defs.lemma_a", "PhysProof.Defs.lemma_b"],
            },
            {
                "module": "PhysProof.Quantum.FileA",
                "name": "PhysProof.Quantum.FileA.t_future",
                "decl_index": 5,
                "used_theorems": ["PhysProof.Defs.future_secret"],
            },
        ]
        finder = SameFileTop10Finder(
            corpus,
            earlier_theorems=file_history,
            tactic_meta_constants={"Ring.hidden_tactic_helper"},
        )
        # Query at decl_index=3 sees ONLY t0 (0) and t1 (1), NEVER t_future (5)!
        q = GoalRecord(
            goal_id="q_mid",
            full_name="PhysProof.Quantum.FileA.t3",
            source_module="PhysProof.Quantum.FileA",
            decl_index=3,
        )
        ranked = finder.rank(q, k=10)
        # lemma_a used 2x; lemma_b & lemma_c used 1x each -> tie-broken by global usage (50 > 10)
        self.assertEqual(
            [n for n, _ in ranked],
            ["PhysProof.Defs.lemma_a", "PhysProof.Defs.lemma_b", "PhysProof.Defs.lemma_c"],
        )
        self.assertNotIn("PhysProof.Defs.future_secret", [n for n, _ in ranked])
        self.assertNotIn("Mathlib.Tactic.Ring.Common.mul_pf_left", [n for n, _ in ranked])
        self.assertNotIn("Ring.hidden_tactic_helper", [n for n, _ in ranked])

        # Standalone exam goal (decl_index=None or new file with no earlier theorems) returns [] gracefully
        exam_q = GoalRecord(
            goal_id="exam_standalone",
            source_module="PhysProof.Exam.Standalone01",
            decl_index=None,
        )
        self.assertEqual(finder.rank(exam_q, k=10), [])
        first_in_file = GoalRecord(
            goal_id="q_first",
            source_module="PhysProof.Quantum.FileA",
            decl_index=0,
        )
        self.assertEqual(finder.rank(first_in_file, k=10), [])

        # All 6 finders exclude Mathlib.Tactic.* / Mathlib.Meta.* and tactic_meta_constants
        for bfinder in (
            BM25Finder(corpus, tactic_meta_constants={"Ring.hidden_tactic_helper"}),
            NameMatchFinder(corpus, tactic_meta_constants={"Ring.hidden_tactic_helper"}),
            HybridBM25NameFinder(corpus, tactic_meta_constants={"Ring.hidden_tactic_helper"}),
            TwoStepSearchFinder(corpus, tactic_meta_constants={"Ring.hidden_tactic_helper"}),
            MostUsedFinder(corpus, tactic_meta_constants={"Ring.hidden_tactic_helper"}),
            finder,
        ):
            res = bfinder.rank(
                GoalRecord(
                    goal_id="tm_probe",
                    statement="theorem tm_probe : Mathlib.Tactic.Ring.Common.mul_pf_left ∧ Ring.hidden_tactic_helper",
                    constants=("Mathlib.Tactic.Ring.Common.mul_pf_left", "Ring.hidden_tactic_helper"),
                    source_module="PhysProof.Quantum.FileA",
                    decl_index=3,
                ),
                k=10,
            )
            names = [n for n, _ in res]
            self.assertNotIn("Mathlib.Tactic.Ring.Common.mul_pf_left", names)
            self.assertNotIn("Ring.hidden_tactic_helper", names)

    def test_evaluate_finder_drops_tactic_meta_and_reports_legacy_unfiltered(self) -> None:
        kept, dropped = filter_tactic_meta_premises(
            [
                "PhysProof.Quantum.real_thm",
                "Mathlib.Tactic.Ring.Common.mul_pf_left",
                "Ring.non_prefix_helper",
            ],
            tactic_meta_constants={"Ring.non_prefix_helper"},
        )
        self.assertEqual(kept, ["PhysProof.Quantum.real_thm"])
        self.assertEqual(
            dropped,
            ["Mathlib.Tactic.Ring.Common.mul_pf_left", "Ring.non_prefix_helper"],
        )

        # Dummy finder returns ONLY tactic helpers -> 0.0 filtered Recall@10, >0.0 legacy unfiltered Recall@10!
        dummy = lambda _g, _k: [("Mathlib.Tactic.Ring.Common.mul_pf_left", 1.0)]
        goals = [
            GoalRecord(
                goal_id="g_mixed",
                source_module="PhysProof.Demo",
                gold_premises=(
                    "PhysProof.Quantum.real_thm",
                    "Mathlib.Tactic.Ring.Common.mul_pf_left",
                ),
            ),
            GoalRecord(
                goal_id="g_tactic_only",
                source_module="PhysProof.Demo",
                gold_premises=("Mathlib.Tactic.Ring.Common.mul_pf_left",),
            ),
            GoalRecord(
                goal_id="g_tactic_mod",
                source_module="Mathlib.Tactic.Ring.Common",
                gold_premises=("PhysProof.Quantum.real_thm",),
            ),
        ]
        ev = evaluate_finder(dummy, goals, k=10)
        self.assertTrue(ev["tactic_meta_filtered"])
        self.assertEqual(ev["excluded_tactic_meta_module_count"], 1)
        self.assertEqual(ev["tactic_meta_gold_dropped_total"], 2)
        self.assertEqual(ev["n_goals"], 1)
        self.assertEqual(ev["filtered_gold_premise_count"], 1)
        self.assertEqual(ev["mean_recall_at_k"], 0.0)
        # Old unfiltered legacy count & score ALWAYS ALSO reported!
        self.assertEqual(ev["legacy_unfiltered_n_goals"], 2)
        self.assertEqual(ev["legacy_unfiltered_gold_premise_count"], 3)
        self.assertAlmostEqual(ev["legacy_unfiltered_mean_recall_at_k"], 0.75, places=6)

    def test_cli_dry_run_branch_is_real(self) -> None:
        # Minor #2: no flag prints usage/help (NOT dry-run JSON); `--dry-run` prints JSON receipt
        buf_help = io.StringIO()
        with redirect_stdout(buf_help):
            rc_help = baselines_cli_main([])
        self.assertEqual(rc_help, 0)
        self.assertIn("--dry-run", buf_help.getvalue())
        self.assertNotIn("reference_mcnemar_5_1", buf_help.getvalue())

        buf_dry = io.StringIO()
        with redirect_stdout(buf_dry):
            rc_dry = baselines_cli_main(["--dry-run"])
        self.assertEqual(rc_dry, 0)
        parsed = json.loads(buf_dry.getvalue())
        self.assertEqual(parsed["epistemic_label"], "computed_not_proved")
        self.assertEqual(parsed["kernel_authority"], 0)
        self.assertFalse(parsed["autonomous_rsi_default_enabled"])
        self.assertEqual(parsed["core_ubiquitous_primitives_count"], 29)
        self.assertEqual(parsed["finders"], list(ALL_BASELINE_NAMES))
        self.assertEqual(parsed["t1_min_distinct_files"], T1_MIN_DISTINCT_FILES)
        self.assertEqual(parsed["t1_cutoff_iso"], T1_CUTOFF_ISO)
        self.assertEqual(parsed["t2_required_arms"], list(T2_REQUIRED_ARMS))
        self.assertEqual(parsed["t3_min_new_theorems_g2"], T3_MIN_NEW_THEOREMS_G2)
        self.assertEqual(parsed["t3_min_new_theorems_g3_cumulative"], T3_MIN_NEW_THEOREMS_G3_CUMULATIVE)
        self.assertLessEqual(parsed["abstention_grid_size"], 25)
        assert_zero_pii(buf_dry.getvalue(), context="test_cli_dry_run")


if __name__ == "__main__":
    unittest.main()
