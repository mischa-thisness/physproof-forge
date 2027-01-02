#!/usr/bin/env python3
"""Unit and GPU smoke tests for Round 8 TEACH-3 from-scratch <=10M neural premise finders.

Split cleanly into two layers:
  1. Pure-stdlib tests (NEVER skipped; verified even when `sys.modules["torch"] = None`
     and targeted by `guards/guard_mutation.py` single-guard mutants).
  2. PyTorch / GPU model, training, invariance, resume, and overfitting tests (skipped
     only when running under bare stdlib Python without optional `[gpu]` extra).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from campaigns.r8_teach_baselines import (
    AbstentionGate,
    GoalRecord,
    SplitLeakageError as BaselinesSplitLeakageError,
    coerce_goal_record,
    coerce_premise_record,
    evaluate_finder,
)
from campaigns.r8_teach_extract import (
    SNAPSHOT_COMMIT,
    ExcludedModuleError,
    SnapshotLeakageError,
    SplitLeakageError,
    T3ContaminationError,
    TacticMetaLeakageError,
    anonymize_expr_graph,
    build_global_anonymization_map,
    compute_ubiquitous_filter,
    save_ubiquitous_filter,
    validate_expr_graph,
)
from campaigns.r8_teach_models import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    CHECKPOINT_SCHEMA,
    EPISTEMIC_LABEL,
    FROM_SCRATCH_WEIGHT_ORIGIN,
    GNNConfig,
    HybridRerankerConfig,
    HybridRerankerPremiseFinder,
    IS_PROVER_MODEL,
    KERNEL_AUTHORITY,
    MAX_PARAMS,
    MODEL_ROLE,
    NUM_PAIRWISE_FEATURES,
    PAIRWISE_FEATURE_NAMES,
    SAME_FILE_FEATURE_INDICES,
    AnonymizedLeakageError,
    FromScratchGuardError,
    HardNegativeMiner,
    NeuralPremiseFinder,
    ParityGuardError,
    SnapshotVocab,
    StageACandidateRetriever,
    TorchUnavailableError,
    TransformerConfig,
    _atomic_write_text,
    assert_anonymized_vocab_clean,
    assert_from_scratch_checkpoint_guard,
    assert_from_scratch_source_clean,
    assert_generation_parity,
    assert_hybrid_same_file_features_clean,
    assert_stage_a_pool_causal,
    build_fallback_expr_graph,
    build_model,
    check_t3_generation_floor,
    compute_pairwise_features,
    compute_vocab_sha256,
    count_batchnorm_layers,
    count_model_trainable_params,
    encode_expr_graph,
    encode_record_for_arch,
    extract_expr_structural_summary,
    fuse_have_step_expr_graph,
    is_torch_available,
    linearize_expr_graph,
    load_checkpoint,
    load_premise_finder_from_checkpoint,
    load_teach_dataset,
    main as models_cli_main,
    prepare_training_splits,
    save_checkpoint,
    train_premise_finder,
    verify_single_vs_batch_invariance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = is_torch_available()


# ---------------------------------------------------------------------------
# Synthetic `r8_teach_extract.py`-Schema Corpus Fixtures (32 Theorems + Haves)
# ---------------------------------------------------------------------------
def _make_typed_expr_graph(
    head_const: str,
    arg_const: str,
    *,
    extra_const: str | None = None,
    lit_val: str | None = None,
    use_proj: bool = False,
) -> dict:
    """Build a valid `r8_teach_extract.py` `type_graph` with diverse node & edge types."""
    nodes = [
        {"id": 0, "kind": "forallE", "binder_info": "default"},
        {"id": 1, "kind": "const", "name": arg_const},
        {"id": 2, "kind": "app"},
        {"id": 3, "kind": "const", "name": head_const},
        {"id": 4, "kind": "bvar", "idx": 0},
    ]
    edges = [
        [0, 1, "forall_dom"],
        [0, 2, "forall_body"],
        [2, 3, "app_fn"],
        [2, 4, "app_arg"],
    ]
    if extra_const is not None:
        idx_app = len(nodes)
        idx_c = idx_app + 1
        nodes.append({"id": idx_app, "kind": "app"})
        nodes.append({"id": idx_c, "kind": "const", "name": extra_const})
        edges.append([idx_app, 2, "app_fn"])
        edges.append([idx_app, idx_c, "app_arg"])
        # Re-link forall_body to include extra_const node inside reachable graph
        edges[1] = [0, idx_app, "forall_body"]
    if lit_val is not None:
        idx_let = len(nodes)
        idx_sort = idx_let + 1
        idx_lit = idx_let + 2
        nodes.append({"id": idx_let, "kind": "letE", "non_dep": True})
        nodes.append({"id": idx_sort, "kind": "sort", "level": "Type 0"})
        nodes.append({"id": idx_lit, "kind": "lit", "lit_kind": "nat", "value": lit_val})
        prev_body = edges[1][1]
        edges.append([idx_let, idx_sort, "let_type"])
        edges.append([idx_let, idx_lit, "let_val"])
        edges.append([idx_let, prev_body, "let_body"])
        edges[1] = [0, idx_let, "forall_body"]
    if use_proj:
        idx_p = len(nodes)
        nodes.append({"id": idx_p, "kind": "proj", "type_name": head_const, "idx": 0})
        edges.append([idx_p, 4, "proj_struct"])

    g = {
        "root": 0,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "truncated": False,
        "nodes": nodes,
        "edges": edges,
    }
    validate_expr_graph(g)
    return g


def build_synthetic_32_theorem_corpus() -> tuple[list[dict], list[dict], list[dict]]:
    """Build a realistic 32-theorem + 8-def + 8-have_step corpus across 8 modules & 4 physics families.

    Each family has 2 foundation lemmas (decl_index 0..1) and 6 derived theorems (decl_index 2..7)
    across 2 modules, with distinct graph structures & domain constants so both standard and
    all-names-hidden (`--anonymized`) neural models can learn true graph-to-premise structure.
    """
    families = [
        (
            "Entropy",
            "PhysProof.Quantum.Entropy",
            "PhysProof.Quantum.EntropyOp",
            "PhysProof.Quantum.DensityState",
            "PhysProof.Quantum.VonNeumann",
        ),
        (
            "Gauge",
            "PhysProof.Gauge.WilsonLoop",
            "PhysProof.Gauge.CurvatureOp",
            "PhysProof.Gauge.LatticeLink",
            "PhysProof.Gauge.Plaquette",
        ),
        (
            "Horizon",
            "PhysProof.Gravity.HorizonArea",
            "PhysProof.Gravity.SurfaceGrav",
            "PhysProof.Gravity.KillingVec",
            "PhysProof.Gravity.Bekenstein",
        ),
        (
            "Spectral",
            "PhysProof.Spectral.MassGap",
            "PhysProof.Spectral.TransferOp",
            "PhysProof.Spectral.HilbertSpace",
            "PhysProof.Spectral.Resolvent",
        ),
    ]

    theorems: list[dict] = []
    defs: list[dict] = []
    haves: list[dict] = []

    for f_idx, (fam, mod_base, op_c, state_c, aux_c) in enumerate(families):
        mod_a = f"{mod_base}A"
        mod_b = f"{mod_base}B"

        defs.append(
            {
                "library": "PhysProof",
                "module": mod_a,
                "name": op_c,
                "decl_index": 0,
                "kind": "def",
                "statement": f"def {op_c} ({state_c}) : Real",
                "constants": [state_c, "Real"],
                "rhs_constants": [aux_c, state_c],
                "module_imports": [],
            }
        )
        defs.append(
            {
                "library": "PhysProof",
                "module": mod_a,
                "name": aux_c,
                "decl_index": 1,
                "kind": "structure",
                "statement": f"structure {aux_c} ({state_c})",
                "constants": [state_c],
                "rhs_constants": [op_c],
                "module_imports": [],
            }
        )

        # Two foundation lemmas in mod_a (used by later theorems)
        f1_name = f"{mod_a}.{fam.lower()}_base_nonneg"
        f2_name = f"{mod_a}.{fam.lower()}_base_monotone"
        g_f1 = _make_typed_expr_graph(op_c, state_c, lit_val=str(f_idx + 1), use_proj=(f_idx % 2 == 0))
        g_f2 = _make_typed_expr_graph(aux_c, state_c, extra_const=op_c, lit_val=str(f_idx + 10))
        theorems.append(
            {
                "library": "PhysProof",
                "module": mod_a,
                "name": f1_name,
                "decl_index": 2,
                "decl_kind": "thm",
                "is_instance": False,
                "source_commit": SNAPSHOT_COMMIT,
                "statement": f"theorem {f1_name} (s : {state_c}) : {op_c} s ≥ 0",
                "constants": sorted({op_c, state_c}),
                "module_imports": [],
                "type_graph": g_f1,
                "used_theorems": [],
            }
        )
        theorems.append(
            {
                "library": "PhysProof",
                "module": mod_a,
                "name": f2_name,
                "decl_index": 3,
                "decl_kind": "thm",
                "is_instance": False,
                "source_commit": SNAPSHOT_COMMIT,
                "statement": f"theorem {f2_name} (s : {state_c}) : {aux_c} ({op_c} s)",
                "constants": sorted({op_c, state_c, aux_c}),
                "module_imports": [],
                "type_graph": g_f2,
                "used_theorems": [f1_name],
            }
        )

        # 6 derived theorems per family (2 in mod_a after foundations + 4 in mod_b importing mod_a)
        for j in range(6):
            in_mod_a = j < 2
            cur_mod = mod_a if in_mod_a else mod_b
            cur_didx = (4 + j) if in_mod_a else (j - 2)
            uses_second = (j % 2 == 1)
            t_name = f"{cur_mod}.{fam.lower()}_bound_{j}"
            if uses_second:
                g_t = _make_typed_expr_graph(
                    aux_c,
                    state_c,
                    extra_const=op_c,
                    lit_val=str(f_idx * 100 + j + 10),
                )
                gold = [f1_name, f2_name] if j >= 4 else [f2_name]
                stmt = f"theorem {t_name} (s : {state_c}) : {aux_c} ({op_c} s)"
                consts = sorted({op_c, state_c, aux_c})
            else:
                g_t = _make_typed_expr_graph(
                    op_c,
                    state_c,
                    lit_val=str(f_idx * 100 + j + 1),
                    use_proj=(f_idx % 2 == 0),
                )
                gold = [f1_name]
                stmt = f"theorem {t_name} (s : {state_c}) : {op_c} s ≥ 0"
                consts = sorted({op_c, state_c})

            theorems.append(
                {
                    "library": "PhysProof",
                    "module": cur_mod,
                    "name": t_name,
                    "decl_index": cur_didx,
                    "decl_kind": "thm",
                    "is_instance": False,
                    "source_commit": SNAPSHOT_COMMIT,
                    "statement": stmt,
                    "constants": consts,
                    "module_imports": [] if in_mod_a else [mod_a],
                    "type_graph": g_t,
                    "used_theorems": gold,
                }
            )

            if j in (0, 3):
                haves.append(
                    {
                        "library": "PhysProof",
                        "module": cur_mod,
                        "parent_theorem": t_name,
                        "parent_decl_index": cur_didx,
                        "step_index": 0,
                        "have_kind": "letE",
                        "statement": stmt,
                        "constants": consts,
                        "local_ctx_binders_count": 1,
                        "local_hyps_exprs": [
                            {
                                "pos": 0,
                                "bvar_index": 0,
                                "type_graph": _make_typed_expr_graph(op_c, state_c),
                            }
                        ],
                        "have_goal_type_expr": g_t,
                        "used_theorems_in_have_proof": gold,
                    }
                )

    assert len(theorems) == 32
    return theorems, defs, haves


def _valid_vocab_and_metadata(arch: str = "gnn", *, anonymized: bool = False) -> tuple[dict, dict]:
    tok_map = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<CLS>": 2,
        "<SEP>": 3,
        "<REF>": 4,
        "const:Eq": 5,
        "const:C_000001" if anonymized else "const:PhysProof.Entropy": 6,
    }
    vocab = {
        "schema": "physproof-r8-teach-vocab/v1",
        "anonymized": anonymized,
        "max_vocab_size": 1024,
        "vocab_size": len(tok_map),
        "token_to_id": tok_map,
    }
    vsha = compute_vocab_sha256(vocab)
    vocab["vocab_sha256"] = vsha
    meta = {
        "schema": CHECKPOINT_SCHEMA,
        "arch": arch,
        "param_count": 4_120_000,
        "max_params": MAX_PARAMS,
        "pretrained": False,
        "weight_origin": FROM_SCRATCH_WEIGHT_ORIGIN,
        "vocab_sha256": vsha,
        "vocab_size": len(tok_map),
        "corpus_snapshot_commit": SNAPSHOT_COMMIT,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "is_prover_model": IS_PROVER_MODEL,
        "role": MODEL_ROLE,
        "anonymized": anonymized,
        "generation": "G1",
        "seed": 20270101,
        "batchnorm_layer_count": 0,
        "global_step": 10,
        "epoch": 1,
        "best_val_recall10": 0.5,
    }
    return vocab, meta


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Mechanical Guards & Anti-Leakage Tests (Targeted by Mutants)
# ---------------------------------------------------------------------------
class TestFromScratchMechanicalGuards(unittest.TestCase):
    """Pure-stdlib tests covering Plan M5 mechanical guards (work with torch=None)."""

    def test_valid_checkpoint_metadata_positive_control(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        res = assert_from_scratch_checkpoint_guard(
            meta,
            state_dict={"tok_emb.weight": [0.0] * 16},
            vocab=vocab,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["arch"], "gnn")
        self.assertEqual(res["param_count"], 4_120_000)

        vocab_t, meta_t = _valid_vocab_and_metadata("transformer", anonymized=True)
        res_t = assert_from_scratch_checkpoint_guard(meta_t, vocab=vocab_t)
        self.assertTrue(res_t["ok"])
        self.assertEqual(res_t["arch"], "transformer")

    def test_rejects_param_count_over_10m_and_nonpositive(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        over = dict(meta, param_count=MAX_PARAMS + 1)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(over, vocab=vocab)
        zero = dict(meta, param_count=0)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(zero, vocab=vocab)
        bool_p = dict(meta, param_count=True)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bool_p, vocab=vocab)

    def test_rejects_pretrained_true(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("transformer")
        bad = dict(meta, pretrained=True)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad, vocab=vocab)
        missing = dict(meta)
        missing.pop("pretrained")
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(missing, vocab=vocab)

    def test_rejects_wrong_weight_origin(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        bad = dict(meta, weight_origin="downloaded_hub_checkpoint")
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad, vocab=vocab)

    def test_rejects_missing_malformed_or_mismatched_vocab_sha256(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        missing = dict(meta)
        missing.pop("vocab_sha256")
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(missing)

        malformed = dict(meta, vocab_sha256="not-a-sha256")
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(malformed)

        wrong_hex = dict(meta, vocab_sha256="0" * 64)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(wrong_hex, vocab=vocab)

    def test_rejects_nonzero_kernel_authority_and_bad_epistemic_label(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        bad_ka = dict(meta, kernel_authority=1)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_ka, vocab=vocab)

        bad_lbl = dict(meta, epistemic_label="proved_by_kernel")
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_lbl, vocab=vocab)

    def test_rejects_autonomous_rsi_enabled_and_prover_model_flag(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("transformer")
        bad_rsi = dict(meta, autonomous_rsi_default_enabled=True)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_rsi, vocab=vocab)

        bad_prover = dict(meta, is_prover_model=True)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_prover, vocab=vocab)

    def test_rejects_batchnorm_count_and_state_dict_buffers(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        bad_bn = dict(meta, batchnorm_layer_count=1)
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_bn, vocab=vocab)

        bad_sd = {
            "layers.0.bn.running_mean": [0.0, 0.0],
            "layers.0.bn.running_var": [1.0, 1.0],
        }
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(meta, state_dict=bad_sd, vocab=vocab)

    def test_rejects_mismatched_snapshot_commit(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("gnn")
        bad_commit = dict(meta, corpus_snapshot_commit="f" * 40)
        with self.assertRaises(SnapshotLeakageError):
            assert_from_scratch_checkpoint_guard(bad_commit, vocab=vocab)

    def test_static_ast_guard_positive_control(self) -> None:
        own_src = (REPO_ROOT / "campaigns" / "r8_teach_models.py").read_text(encoding="utf-8")
        res = assert_from_scratch_source_clean(own_src, context="campaigns/r8_teach_models.py")
        self.assertTrue(res["ok"])
        self.assertEqual(res["violations"], 0)

    def test_static_ast_guard_rejects_forbidden_imports_calls_and_urls(self) -> None:
        bad_snippets = [
            "import transformers\n",
            "from huggingface_hub import hf_hub_download\n",
            "import timm\n",
            "import torch.hub\n",
            "from torch import hub\n",
            "x = torch.hub.load('repo', 'model')\n",
            "m = AutoModel.from_pretrained('foo/bar')\n",
            "url = 'https://huggingface.co/foo/bar/resolve/main/model.safetensors'\n",
            "mod = __import__('transformers')\n",
            "import importlib\nm = importlib.import_module('huggingface_hub')\n",
        ]
        for snippet in bad_snippets:
            with self.subTest(snippet=snippet.strip()):
                with self.assertRaises(FromScratchGuardError):
                    assert_from_scratch_source_clean(snippet, context="bad_snippet")

    def test_stdlib_works_with_torch_simulated_none(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertFalse(is_torch_available())
            with self.assertRaises(TorchUnavailableError):
                build_model("gnn", GNNConfig(vocab_size=128))
            # All stdlib guards, vocab, encoders, and hard-negative miners still work with torch=None
            vocab, meta = _valid_vocab_and_metadata("gnn")
            self.assertTrue(assert_from_scratch_checkpoint_guard(meta, vocab=vocab)["ok"])
            built_v = SnapshotVocab.build_from_records(theorems, anonymized=False, max_vocab_size=512)
            enc_g = encode_expr_graph(theorems[0]["type_graph"], built_v)
            enc_s = linearize_expr_graph(theorems[0]["type_graph"], built_v, statement=theorems[0]["statement"])
            self.assertGreater(enc_g.num_nodes, 0)
            self.assertGreater(len(enc_s.token_ids), 0)
            miner = HardNegativeMiner(theorems, anonymized=False)
            mined = miner.mine_for_goal(theorems[4], gold_premises=theorems[4]["used_theorems"], num_negatives=4)
            self.assertGreater(len(mined["negatives"]), 0)
            self.assertGreater(len(haves), 0)


class TestVocabEncodingHardNegativesAndSplits(unittest.TestCase):
    """Pure-stdlib tests for anonymization, causal hard negatives, splits, and G2/G3 parity."""

    def test_anonymized_vocab_clean_positive_control(self) -> None:
        theorems, _defs, _haves = build_synthetic_32_theorem_corpus()
        cmap, lmap = build_global_anonymization_map([t["type_graph"] for t in theorems], seed=20270101)
        anon_recs = [
            {
                "type_graph": anonymize_expr_graph(t["type_graph"], const_map=cmap, lit_map=lmap, allow_extend=False),
                "statement": "",
                "constants": [],
            }
            for t in theorems
        ]
        vocab = SnapshotVocab.build_from_records(anon_recs, anonymized=True, max_vocab_size=512)
        assert_anonymized_vocab_clean(vocab.to_dict(), context="anon_positive")
        # No raw physics domain names may appear in anonymized vocab
        for tok in vocab.token_to_id:
            self.assertNotIn("Entropy", tok)
            self.assertNotIn("WilsonLoop", tok)
            self.assertNotIn("Horizon", tok)

    def test_anonymized_vocab_rejects_raw_domain_token_leak(self) -> None:
        vocab, _meta = _valid_vocab_and_metadata("gnn", anonymized=True)
        leaked_vocab = dict(vocab)
        leaked_toks = dict(vocab["token_to_id"])
        leaked_toks["const:PhysProof.Quantum.EntropyOp"] = 99
        leaked_vocab["token_to_id"] = leaked_toks
        with self.assertRaises(AnonymizedLeakageError):
            assert_anonymized_vocab_clean(leaked_vocab, context="anon_leak")

    def test_prepare_training_splits_positive_control(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        extra = [
            {
                "library": "PhysProof",
                "module": "PhysProof.Extra.PostSnapshotMod",
                "name": "PhysProof.Extra.PostSnapshotMod.new_thm",
                "decl_index": 0,
                "statement": "theorem new_thm : True",
                "constants": ["True"],
                "type_graph": build_fallback_expr_graph("True", ["True"]),
                "used_theorems": [theorems[0]["name"]],
            }
        ]
        t3_manifest = {
            "goal_names": ["PhysProof.Sealed.t3_goal"],
            "modules": ["PhysProof.Sealed.T3Mod"],
            "donating_lanes": ["order-5"],
            "type_graph_hashes": [],
        }
        splits = prepare_training_splits(
            theorems,
            haves,
            extra_train_records=extra,
            t3_eval_manifest=t3_manifest,
            val_fraction=0.25,
            seed=20270101,
        )
        train_mods = {r["module"] for r in splits["train_theorems"] + splits["train_haves"]}
        val_mods = {r["module"] for r in splits["val_theorems"] + splits["val_haves"]}
        self.assertTrue(train_mods.isdisjoint(val_mods))
        self.assertGreater(len(val_mods), 0)

    def test_prepare_training_splits_rejects_val_module_and_t3_leakage(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        base_splits = prepare_training_splits(theorems, haves, val_fraction=0.25, seed=20270101)
        leaked_val_mod = base_splits["val_theorems"][0]["module"]
        extra_leaking_val = [
            {
                "library": "PhysProof",
                "module": leaked_val_mod,
                "name": f"{leaked_val_mod}.leaked_extra",
                "decl_index": 99,
                "type_graph": build_fallback_expr_graph("True", ["True"]),
                "used_theorems": [theorems[0]["name"]],
            }
        ]
        with self.assertRaises(SplitLeakageError):
            prepare_training_splits(
                theorems,
                haves,
                extra_train_records=extra_leaking_val,
                val_fraction=0.25,
                seed=20270101,
            )

        t3_manifest = {
            "goal_names": ["PhysProof.Extra.t3_blocked"],
            "modules": ["PhysProof.Extra.BlockedMod"],
            "donating_lanes": ["area-5"],
            "type_graph_hashes": [],
        }
        extra_t3 = [
            {
                "library": "PhysProof",
                "module": "PhysProof.Extra.BlockedMod",
                "name": "PhysProof.Extra.BlockedMod.thm1",
                "decl_index": 0,
                "type_graph": build_fallback_expr_graph("True", ["True"]),
                "used_theorems": [],
            }
        ]
        with self.assertRaises(T3ContaminationError):
            prepare_training_splits(
                theorems,
                haves,
                extra_train_records=extra_t3,
                t3_eval_manifest=t3_manifest,
                val_fraction=0.25,
                seed=20270101,
            )

    def test_hard_negative_miner_causal_and_three_sources(self) -> None:
        theorems, _defs, _haves = build_synthetic_32_theorem_corpus()
        miner = HardNegativeMiner(theorems, anonymized=False, use_baseline_finders=True)
        # Pick theorem at decl_index=5 in EntropyA (index 3 in theorems list)
        target = next(t for t in theorems if t["module"].endswith("EntropyA") and t["decl_index"] == 5)
        res = miner.mine_for_goal(target, gold_premises=target["used_theorems"], num_negatives=9)
        self.assertGreater(len(res["same_module"]), 0)
        self.assertGreater(len(res["similar_name"]), 0)
        self.assertGreater(len(res["baseline_distractors"]), 0)

        gold_set = set(target["used_theorems"])
        for n_idx in res["negatives"]:
            cand = miner.corpus[n_idx]
            self.assertNotIn(cand.name, gold_set)
            self.assertNotEqual(cand.name, target["name"])
            if cand.module == target["module"]:
                self.assertLess(cand.decl_index, target["decl_index"])

    def test_generation_parity_guard_positive_control(self) -> None:
        ref = {
            "generation": "G2",
            "extra_theorems_count": 24,
            "extra_haves_count": 12,
            "total_steps": 500,
            "batch_size": 32,
            "lr": 1e-3,
            "hard_negatives": 4,
            "seed": 20270101,
        }
        assert_generation_parity(
            "G2_ctrl",
            added_theorems_count=24,
            added_haves_count=12,
            max_steps=500,
            batch_size=32,
            lr=1e-3,
            hard_negatives=4,
            seed=20270101,
            reference_summary=ref,
        )

    def test_generation_parity_guard_rejects_mismatched_counts_or_steps(self) -> None:
        ref = {
            "generation": "G3",
            "extra_theorems_count": 40,
            "extra_haves_count": 16,
            "total_steps": 800,
            "batch_size": 32,
            "lr": 1e-3,
            "hard_negatives": 4,
            "seed": 20270101,
        }
        with self.assertRaises(ParityGuardError):
            assert_generation_parity(
                "G3_ctrl",
                added_theorems_count=39,
                added_haves_count=16,
                max_steps=800,
                batch_size=32,
                lr=1e-3,
                hard_negatives=4,
                seed=20270101,
                reference_summary=ref,
            )
        with self.assertRaises(ParityGuardError):
            assert_generation_parity(
                "G3_ctrl",
                added_theorems_count=40,
                added_haves_count=16,
                max_steps=750,
                batch_size=32,
                lr=1e-3,
                hard_negatives=4,
                seed=20270101,
                reference_summary=ref,
            )

    def test_have_step_fusion_and_check_guards_cli(self) -> None:
        _theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        fused = fuse_have_step_expr_graph(haves[0])
        validate_expr_graph(fused)
        self.assertGreater(fused["node_count"], haves[0]["have_goal_type_expr"]["node_count"])

        proc = subprocess.run(
            [sys.executable, "-m", "campaigns.r8_teach_models", "check-guards"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["kernel_authority"], 0)
        self.assertEqual(payload["epistemic_label"], "computed_not_proved")
        self.assertTrue(payload["source_ast_guard"]["ok"])

    def test_atomic_write_text_and_zero_non_atomic_writes_in_models(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pp-r8-atomic-") as td:
            target = Path(td) / "train_summary.json"
            _atomic_write_text(target, '{"step":1}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"step":1}\n')
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

            # Failed replace preserves prior target file intact and cleans up `.tmp`
            with mock.patch("os.replace", side_effect=OSError("simulated crash")):
                with self.assertRaises(OSError):
                    _atomic_write_text(target, '{"step":2}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"step":1}\n')
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

        # Static audit: zero direct `.write_text(` or `.write_bytes(` calls in campaigns/r8_teach_models.py
        src = (REPO_ROOT / "campaigns" / "r8_teach_models.py").read_text(encoding="utf-8")
        self.assertNotIn(".write_text(", src)
        self.assertNotIn(".write_bytes(", src)
        self.assertIn("os.replace(str(tmp_path), str(out_path))", src)
        self.assertIn("os.fsync(fh.fileno())", src)

    def test_load_teach_dataset_rejects_tactic_meta_module_and_premise_leak(self) -> None:
        theorems, defs, haves = build_synthetic_32_theorem_corpus()
        with tempfile.TemporaryDirectory(prefix="pp-r8-tm-") as td:
            data_dir = Path(td)
            spec = compute_ubiquitous_filter(
                theorems,
                tactic_meta_constants=["Ring.mul_pf_left"],
                min_theorems_for_freq_filter=100,
            )
            save_ubiquitous_filter(spec, data_dir / "ubiquitous_filter.json")
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in theorems) + "\n", encoding="utf-8"
            )
            (data_dir / "defs.jsonl").write_text(
                "\n".join(json.dumps(r) for r in defs) + "\n", encoding="utf-8"
            )
            (data_dir / "have_steps.jsonl").write_text(
                "\n".join(json.dumps(r) for r in haves) + "\n", encoding="utf-8"
            )
            loaded_t, _, _ = load_teach_dataset(data_dir, validate_records=True)
            self.assertEqual(len(loaded_t), len(theorems))

            # Prefix tactic helper leaked in used_theorems -> rejected fail-closed
            bad_thms = list(theorems)
            bad_thms[0] = dict(bad_thms[0], used_theorems=["Mathlib.Tactic.Ring.Common.mul_pf_left"])
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in bad_thms) + "\n", encoding="utf-8"
            )
            with self.assertRaises(TacticMetaLeakageError):
                load_teach_dataset(data_dir, validate_records=True)

            # Non-prefix helper listed in ubiquitous_filter.json -> rejected fail-closed
            bad_thms[0] = dict(theorems[0], used_theorems=["Ring.mul_pf_left"])
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in bad_thms) + "\n", encoding="utf-8"
            )
            with self.assertRaises(TacticMetaLeakageError):
                load_teach_dataset(data_dir, validate_records=True)

            # Module starting with Mathlib.Tactic -> rejected fail-closed
            bad_thms[0] = dict(theorems[0], module="Mathlib.Tactic.Ring.Common", used_theorems=[])
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in bad_thms) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ExcludedModuleError):
                load_teach_dataset(data_dir, validate_records=True)

    def test_t3_generation_floor_skips_insufficient_g2_and_g3(self) -> None:
        g2_low = check_t3_generation_floor("G2", added_theorems_count=49)
        self.assertEqual(g2_low["status"], "not_tested_insufficient_new_theorems")
        self.assertFalse(g2_low["meets_floor"])
        self.assertTrue(g2_low["skip_gpu_training"])

        g2_ok = check_t3_generation_floor("G2", added_theorems_count=50)
        self.assertEqual(g2_ok["status"], "ok")
        self.assertTrue(g2_ok["meets_floor"])
        self.assertFalse(g2_ok["skip_gpu_training"])

        g3_low = check_t3_generation_floor("G3", added_theorems_count=40, cumulative_added_theorems=99)
        self.assertEqual(g3_low["status"], "not_tested_insufficient_new_theorems")
        self.assertFalse(g3_low["meets_floor"])
        self.assertTrue(g3_low["skip_gpu_training"])

        g3_ok = check_t3_generation_floor("G3", added_theorems_count=50, cumulative_added_theorems=100)
        self.assertEqual(g3_ok["status"], "ok")
        self.assertTrue(g3_ok["meets_floor"])
        self.assertFalse(g3_ok["skip_gpu_training"])

    def test_hybrid_reranker_stage_a_causal_guard_positive_control(self) -> None:
        theorems, defs, _haves = build_synthetic_32_theorem_corpus()
        retriever = StageACandidateRetriever(
            list(theorems) + list(defs),
            earlier_theorems=theorems,
            anonymized=False,
        )
        target = next(t for t in theorems if t["module"].endswith("EntropyA") and t["decl_index"] == 5)
        cands = retriever.retrieve_candidates(target, pool_size=16)
        self.assertGreater(len(cands), 0)
        assert_stage_a_pool_causal(target, cands)
        # Verify strictly causal same-module earlier declarations and exact normalized distance
        for c in cands:
            self.assertEqual(len(c.features), NUM_PAIRWISE_FEATURES)
            if c.premise.module == target["module"]:
                self.assertLess(c.premise.decl_index, target["decl_index"])
                self.assertEqual(c.features[18], 1.0)
                expected_dist = (target["decl_index"] - c.premise.decl_index) / float(max(1, target["decl_index"]))
                self.assertAlmostEqual(c.features[19], expected_dist, places=6)

    def test_hybrid_reranker_stage_a_causal_guard_rejects_future_self_and_tactic_meta(self) -> None:
        theorems, _defs, _haves = build_synthetic_32_theorem_corpus()
        target = next(t for t in theorems if t["module"].endswith("EntropyA") and t["decl_index"] == 4)
        future_same_mod = next(t for t in theorems if t["module"].endswith("EntropyA") and t["decl_index"] == 5)
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_stage_a_pool_causal(target, [future_same_mod])
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_stage_a_pool_causal(target, [target])
        tactic_cand = dict(theorems[0], name="Ring.mul_pf_left")
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_stage_a_pool_causal(
                target,
                [tactic_cand],
                tactic_meta_constants=frozenset({"Ring.mul_pf_left"}),
            )

    def test_hybrid_reranker_standalone_and_same_file_zero_guard_positive_and_negative(self) -> None:
        theorems, defs, _haves = build_synthetic_32_theorem_corpus()
        retriever = StageACandidateRetriever(
            list(theorems) + list(defs),
            earlier_theorems=theorems,
            anonymized=False,
        )
        # Standalone exam goal (no source_module, decl_index=None) -> all same-file features MUST be 0.0
        standalone_goal = GoalRecord(
            goal_id="exam_standalone_001",
            statement="theorem exam_standalone_001 (s : PhysProof.Quantum.DensityState) : PhysProof.Quantum.EntropyOp s ≥ 0",
            source_module="",
            theorem_name="exam_standalone_001",
            full_name="exam_standalone_001",
            imports=("PhysProof.Quantum.EntropyA",),
            constants=("PhysProof.Quantum.DensityState", "PhysProof.Quantum.EntropyOp"),
            decl_index=None,
            expr_graph=theorems[0]["type_graph"],
        )
        cands_standalone = retriever.retrieve_candidates(standalone_goal, pool_size=12)
        self.assertGreater(len(cands_standalone), 0)
        for c in cands_standalone:
            for sf_idx in SAME_FILE_FEATURE_INDICES:
                self.assertEqual(c.features[sf_idx], 0.0)
            assert_hybrid_same_file_features_clean(
                c.features,
                anonymized=False,
                disable_same_file_features=False,
                is_standalone_goal=True,
                is_same_module_earlier=False,
            )

        # In-file goal with disable_same_file_features=True -> all same-file features MUST be 0.0
        in_file_target = next(t for t in theorems if t["module"].endswith("EntropyA") and t["decl_index"] == 5)
        cands_disabled = retriever.retrieve_candidates(
            in_file_target,
            pool_size=12,
            disable_same_file_features=True,
        )
        self.assertGreater(len(cands_disabled), 0)
        for c in cands_disabled:
            for sf_idx in SAME_FILE_FEATURE_INDICES:
                self.assertEqual(c.features[sf_idx], 0.0)

        # Negative controls: tampering any same-file feature to nonzero under standalone/disabled/anon MUST fail closed
        tampered = list(cands_standalone[0].features)
        tampered[18] = 1.0
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_hybrid_same_file_features_clean(
                tampered,
                anonymized=False,
                disable_same_file_features=False,
                is_standalone_goal=True,
                is_same_module_earlier=False,
            )
        tampered_sf = list(cands_disabled[0].features)
        tampered_sf[20] = 0.5
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_hybrid_same_file_features_clean(
                tampered_sf,
                anonymized=False,
                disable_same_file_features=True,
                is_standalone_goal=False,
                is_same_module_earlier=False,
            )
        with self.assertRaises(BaselinesSplitLeakageError):
            assert_hybrid_same_file_features_clean(
                tampered_sf,
                anonymized=True,
                disable_same_file_features=False,
                is_standalone_goal=False,
                is_same_module_earlier=False,
            )

    def test_hybrid_reranker_config_and_checkpoint_guard_positive_and_negative(self) -> None:
        vocab, meta = _valid_vocab_and_metadata("hybrid_reranker")
        cfg = HybridRerankerConfig(vocab_size=vocab["vocab_size"])
        meta_ok = dict(meta, config=cfg.to_dict())
        res = assert_from_scratch_checkpoint_guard(meta_ok, vocab=vocab)
        self.assertTrue(res["ok"])
        self.assertEqual(res["arch"], "hybrid_reranker")

        with self.assertRaises(FromScratchGuardError):
            HybridRerankerConfig(vocab_size=128, pair_feat_dim=NUM_PAIRWISE_FEATURES - 1)
        with self.assertRaises(FromScratchGuardError):
            HybridRerankerConfig(vocab_size=128, same_file_dropout_p=1.5)

        bad_pfd = dict(meta, config=dict(cfg.to_dict(), pair_feat_dim=7))
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_pfd, vocab=vocab)

        bad_sfd = dict(meta, config=dict(cfg.to_dict(), same_file_dropout_p=-0.1))
        with self.assertRaises(FromScratchGuardError):
            assert_from_scratch_checkpoint_guard(bad_sfd, vocab=vocab)

    def test_expr_structural_summary_and_pairwise_collapse_match_features(self) -> None:
        theorems, _defs, _haves = build_synthetic_32_theorem_corpus()
        g_rec = coerce_goal_record(theorems[2])
        c_same = coerce_premise_record(theorems[0])
        c_diff = coerce_premise_record(theorems[8])
        gs = extract_expr_structural_summary(g_rec.expr_graph, g_rec.constants)
        cs_same = extract_expr_structural_summary(c_same.expr_graph, c_same.constants)
        cs_diff = extract_expr_structural_summary(c_diff.expr_graph, c_diff.constants)
        self.assertEqual(gs.head_const, "PhysProof.Quantum.EntropyOp")
        self.assertEqual(cs_same.head_const, "PhysProof.Quantum.EntropyOp")
        self.assertNotEqual(cs_diff.head_const, gs.head_const)

        f_same = compute_pairwise_features(
            g_rec, c_same, goal_summary=gs, cand_summary=cs_same, const_idf={}
        )
        f_diff = compute_pairwise_features(
            g_rec, c_diff, goal_summary=gs, cand_summary=cs_diff, const_idf={}
        )
        self.assertEqual(len(f_same), len(PAIRWISE_FEATURE_NAMES))
        self.assertEqual(f_same[0], 1.0)  # exact_head_const_match
        self.assertEqual(f_diff[0], 0.0)
        self.assertGreater(f_same[3], f_diff[3])  # goal_consts_in_cand_concl_frac


# ---------------------------------------------------------------------------
# 2. PyTorch / GPU Architecture, Invariance, Resume & Overfit Tests
# ---------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, "PyTorch optional [gpu] extra not installed in bare-stdlib env")
class TestNeuralModelsTrainingAndResume(unittest.TestCase):
    """End-to-end GPU/CPU tests for LeanExprTypedGNN & LeanExprMiniTransformer."""

    def test_full_16k_vocab_param_budgets_and_checkpoint_sizes(self) -> None:
        import torch

        with tempfile.TemporaryDirectory(prefix="pp-r8-size-") as td:
            td_p = Path(td)
            tok_map = {f"const:T_{i}": i for i in range(16_384)}
            tok_map["<PAD>"] = 0
            tok_map["<UNK>"] = 1
            vocab_dict = {
                "schema": "physproof-r8-teach-vocab/v1",
                "anonymized": False,
                "max_vocab_size": 16_384,
                "token_to_id": tok_map,
            }
            vocab_dict["vocab_sha256"] = compute_vocab_sha256(vocab_dict)
            vocab = SnapshotVocab.from_dict(vocab_dict)

            for arch, cfg in (
                ("gnn", GNNConfig(vocab_size=vocab.size)),
                ("transformer", TransformerConfig(vocab_size=vocab.size)),
                ("hybrid_reranker", HybridRerankerConfig(vocab_size=vocab.size)),
            ):
                model = build_model(arch, cfg)
                n_params = count_model_trainable_params(model)
                self.assertGreaterEqual(n_params, 3_000_000, msg=f"{arch} params={n_params}")
                self.assertLessEqual(n_params, 7_000_000, msg=f"{arch} params={n_params}")
                self.assertLessEqual(n_params, MAX_PARAMS)
                self.assertEqual(count_batchnorm_layers(model), 0)

                # Simulate 1 AdamW step so optimizer state is fully populated
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                for p in model.parameters():
                    p.grad = torch.zeros_like(p)
                opt.step()

                meta = {
                    "schema": CHECKPOINT_SCHEMA,
                    "arch": arch,
                    "param_count": n_params,
                    "max_params": MAX_PARAMS,
                    "pretrained": False,
                    "weight_origin": FROM_SCRATCH_WEIGHT_ORIGIN,
                    "vocab_sha256": vocab.vocab_sha256,
                    "vocab_size": vocab.size,
                    "corpus_snapshot_commit": SNAPSHOT_COMMIT,
                    "kernel_authority": KERNEL_AUTHORITY,
                    "epistemic_label": EPISTEMIC_LABEL,
                    "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
                    "is_prover_model": IS_PROVER_MODEL,
                    "role": MODEL_ROLE,
                    "anonymized": False,
                    "generation": "G1",
                    "seed": 20270101,
                    "batchnorm_layer_count": 0,
                    "global_step": 1,
                    "epoch": 0,
                    "best_val_recall10": 0.0,
                    "config": cfg.to_dict(),
                }
                best_info = save_checkpoint(
                    td_p / f"{arch}_best.pt",
                    arch=arch,
                    model=model,
                    vocab=vocab,
                    config=cfg,
                    metadata=meta,
                    optimizer=None,
                )
                latest_info = save_checkpoint(
                    td_p / f"{arch}_latest.pt",
                    arch=arch,
                    model=model,
                    vocab=vocab,
                    config=cfg,
                    metadata=meta,
                    optimizer=opt,
                )
                # Both best and resumable latest checkpoints must fit cleanly <= 35 MB
                self.assertLessEqual(
                    best_info["size_bytes"],
                    35 * 1024 * 1024,
                    msg=f"{arch} ckpt_best too large: {best_info['size_mb']} MB",
                )
                self.assertLessEqual(
                    latest_info["size_bytes"],
                    35 * 1024 * 1024,
                    msg=f"{arch} ckpt_latest too large: {latest_info['size_mb']} MB",
                )

    def test_single_vs_batch_invariance_and_zero_edge_graph_both_archs(self) -> None:
        import torch

        theorems, _defs, _haves = build_synthetic_32_theorem_corpus()
        vocab = SnapshotVocab.build_from_records(theorems, anonymized=False, max_vocab_size=1024)
        zero_edge_rec = {
            "name": "PhysProof.ZeroEdge",
            "module": "PhysProof.ZeroMod",
            "statement": "True",
            "constants": ["True"],
            "type_graph": {
                "root": 0,
                "node_count": 1,
                "edge_count": 0,
                "truncated": False,
                "nodes": [{"id": 0, "kind": "const", "name": "True"}],
                "edges": [],
            },
        }
        sample_recs = theorems[:6] + [zero_edge_rec]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        for dev_name in devices:
            dev = torch.device(dev_name)
            for arch, cfg in (
                ("gnn", GNNConfig(vocab_size=vocab.size, d_model=96, emb_dim=64, num_layers=3)),
                ("transformer", TransformerConfig(vocab_size=vocab.size, d_model=96, emb_dim=64, num_layers=3, n_heads=4, d_ff=192)),
                ("hybrid_reranker", HybridRerankerConfig(vocab_size=vocab.size, d_model=96, emb_dim=64, num_layers=3, rerank_hidden_dim=128)),
            ):
                model = build_model(arch, cfg).to(dev)
                encoded = [encode_record_for_arch(arch, r, vocab, config=cfg) for r in sample_recs]
                inv = verify_single_vs_batch_invariance(model, encoded, device=dev, tol=1e-5)
                self.assertTrue(inv["ok"])
                self.assertLess(inv["max_diff"], 1e-5, msg=f"{arch} on {dev_name}: {inv}")
                if arch == "hybrid_reranker":
                    self.assertIn("rerank_max_diff", inv)
                    self.assertLess(inv["rerank_max_diff"], 1e-5)

    def test_gnn_overfit_32_theorems_standard_and_anonymized(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        for anonymized in (False, True):
            with self.subTest(arch="gnn", anonymized=anonymized):
                with tempfile.TemporaryDirectory(prefix=f"pp-r8-gnn-{anonymized}-") as td:
                    out_dir = Path(td)
                    summary = train_premise_finder(
                        arch="gnn",
                        theorems=theorems,
                        have_steps=haves,
                        out_dir=out_dir,
                        anonymized=anonymized,
                        epochs=40,
                        batch_size=16,
                        lr=2e-3,
                        hard_negatives=4,
                        seed=20270101,
                        d_model=128,
                        emb_dim=64,
                        num_layers=3,
                        dropout=0.0,
                        overfit_train=True,
                        device="auto",
                    )
                    self.assertLessEqual(summary["param_count"], MAX_PARAMS)
                    self.assertEqual(summary["batchnorm_layer_count"], 0)
                    self.assertLess(summary["single_vs_batch_invariance"]["max_diff"], 1e-5)
                    self.assertGreater(
                        summary["eval_recall_at_5"],
                        0.90,
                        msg=f"GNN anonymized={anonymized} Recall@5={summary['eval_recall_at_5']}",
                    )
                    # Verify checkpoint reloads cleanly into NeuralPremiseFinder + AbstentionGate
                    finder = NeuralPremiseFinder.from_checkpoint(out_dir / "ckpt_best.pt", theorems)
                    gate = AbstentionGate(finder)
                    ev_targets = [t for t in theorems if t["used_theorems"]]
                    eval_res = evaluate_finder(finder, ev_targets, k=5)
                    self.assertGreater(eval_res["mean_recall_at_k"], 0.90)
                    dec = gate.decide(ev_targets[0], k=5)
                    self.assertEqual(len(dec.features.__dict__), 8)

    def test_transformer_overfit_32_theorems_standard_and_anonymized(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        for anonymized in (False, True):
            with self.subTest(arch="transformer", anonymized=anonymized):
                with tempfile.TemporaryDirectory(prefix=f"pp-r8-tx-{anonymized}-") as td:
                    out_dir = Path(td)
                    summary = train_premise_finder(
                        arch="transformer",
                        theorems=theorems,
                        have_steps=haves,
                        out_dir=out_dir,
                        anonymized=anonymized,
                        epochs=50,
                        batch_size=16,
                        lr=2e-3,
                        hard_negatives=4,
                        seed=20270101,
                        d_model=128,
                        emb_dim=64,
                        num_layers=3,
                        n_heads=4,
                        d_ff=256,
                        dropout=0.0,
                        overfit_train=True,
                        device="auto",
                    )
                    self.assertLessEqual(summary["param_count"], MAX_PARAMS)
                    self.assertEqual(summary["batchnorm_layer_count"], 0)
                    self.assertLess(summary["single_vs_batch_invariance"]["max_diff"], 1e-5)
                    self.assertGreater(
                        summary["eval_recall_at_5"],
                        0.90,
                        msg=f"Transformer anonymized={anonymized} Recall@5={summary['eval_recall_at_5']}",
                    )
                    finder = NeuralPremiseFinder.from_checkpoint(out_dir / "ckpt_best.pt", theorems)
                    ev_targets = [t for t in theorems if t["used_theorems"]]
                    eval_res = evaluate_finder(finder, ev_targets, k=5)
                    self.assertGreater(eval_res["mean_recall_at_k"], 0.90)

    def test_save_resume_exact_step_continuation_and_wall_cutoff(self) -> None:
        theorems, _defs, haves = build_synthetic_32_theorem_corpus()
        with tempfile.TemporaryDirectory(prefix="pp-r8-resume-") as td:
            out_dir = Path(td)
            s1 = train_premise_finder(
                arch="gnn",
                theorems=theorems,
                have_steps=haves,
                out_dir=out_dir,
                max_steps=6,
                batch_size=16,
                lr=1e-3,
                ckpt_every=3,
                seed=20270101,
                d_model=96,
                emb_dim=64,
                num_layers=2,
                overfit_train=True,
            )
            self.assertEqual(s1["total_steps"], 6)
            ckpt_latest = out_dir / "ckpt_latest.pt"
            self.assertTrue(ckpt_latest.is_file())
            loaded_mid = load_checkpoint(ckpt_latest)
            self.assertEqual(loaded_mid["metadata"]["global_step"], 6)

            # Resume from step 6 -> step 12 with exact step continuation
            s2 = train_premise_finder(
                arch="gnn",
                theorems=theorems,
                have_steps=haves,
                out_dir=out_dir,
                max_steps=12,
                batch_size=16,
                lr=1e-3,
                ckpt_every=3,
                seed=20270101,
                resume_path=ckpt_latest,
                overfit_train=True,
            )
            self.assertEqual(s2["total_steps"], 12)
            self.assertEqual(s2["vocab_sha256"], s1["vocab_sha256"])
            loaded_end = load_checkpoint(ckpt_latest)
            self.assertEqual(loaded_end["metadata"]["global_step"], 12)

            # Graceful wall-clock cutoff (--max-minutes 0.0 stops before first step and saves ckpt_latest)
            out_wall = out_dir / "wall_stop"
            s_wall = train_premise_finder(
                arch="transformer",
                theorems=theorems,
                out_dir=out_wall,
                max_steps=20,
                batch_size=16,
                max_minutes=0.0,
                d_model=96,
                emb_dim=64,
                num_layers=2,
                n_heads=4,
                d_ff=192,
                overfit_train=True,
            )
            self.assertTrue(s_wall["stopped_early_wall_limit"])
            self.assertEqual(s_wall["total_steps"], 0)
            self.assertTrue((out_wall / "ckpt_latest.pt").is_file())
            self.assertTrue((out_wall / "ckpt_best.pt").is_file())

    def test_cli_train_eval_score_and_g2_ctrl_parity(self) -> None:
        theorems, defs, haves = build_synthetic_32_theorem_corpus()
        with tempfile.TemporaryDirectory(prefix="pp-r8-cli-") as td:
            td_p = Path(td)
            data_dir = td_p / "data"
            data_dir.mkdir()
            (data_dir / "theorems.jsonl").write_text(
                "\n".join(json.dumps(r) for r in theorems) + "\n",
                encoding="utf-8",
            )
            (data_dir / "defs.jsonl").write_text(
                "\n".join(json.dumps(r) for r in defs) + "\n",
                encoding="utf-8",
            )
            (data_dir / "have_steps.jsonl").write_text(
                "\n".join(json.dumps(r) for r in haves) + "\n",
                encoding="utf-8",
            )

            extra_g2 = td_p / "extra_g2.jsonl"
            extra_g2_ctrl = td_p / "extra_g2_ctrl.jsonl"
            extra_rec = {
                "library": "PhysProof",
                "module": "PhysProof.Extra.Gen2Mod",
                "name": "PhysProof.Extra.Gen2Mod.lemma_g2",
                "decl_index": 0,
                "statement": "theorem lemma_g2 (s : PhysProof.Quantum.DensityState) : PhysProof.Quantum.EntropyOp s ≥ 0",
                "constants": ["PhysProof.Quantum.DensityState", "PhysProof.Quantum.EntropyOp"],
                "module_imports": ["PhysProof.Quantum.EntropyA"],
                "type_graph": theorems[0]["type_graph"],
                "used_theorems": [theorems[0]["name"]],
            }
            ctrl_rec = dict(
                extra_rec,
                library="Mathlib",
                module="Mathlib.Reservoir.CtrlMod",
                name="Mathlib.Reservoir.CtrlMod.lemma_ctrl",
            )
            extra_g2.write_text(json.dumps(extra_rec) + "\n", encoding="utf-8")
            extra_g2_ctrl.write_text(json.dumps(ctrl_rec) + "\n", encoding="utf-8")

            out_g2 = td_p / "out_g2"
            rc_g2 = models_cli_main(
                [
                    "train",
                    "--arch",
                    "gnn",
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(out_g2),
                    "--generation",
                    "G2",
                    "--allow-small-smoke-generation",
                    "--extra-train-jsonl",
                    str(extra_g2),
                    "--steps",
                    "4",
                    "--batch-size",
                    "16",
                    "--lr",
                    "0.001",
                    "--hard-negatives",
                    "2",
                    "--d-model",
                    "96",
                    "--emb-dim",
                    "64",
                    "--num-layers",
                    "2",
                    "--overfit-train",
                ]
            )
            self.assertEqual(rc_g2, 0)
            self.assertTrue((out_g2 / "train_summary.json").is_file())

            out_ctrl = td_p / "out_g2_ctrl"
            rc_ctrl = models_cli_main(
                [
                    "train",
                    "--arch",
                    "gnn",
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(out_ctrl),
                    "--generation",
                    "G2_ctrl",
                    "--allow-small-smoke-generation",
                    "--extra-train-jsonl",
                    str(extra_g2_ctrl),
                    "--parity-reference-summary",
                    str(out_g2 / "train_summary.json"),
                    "--steps",
                    "4",
                    "--batch-size",
                    "16",
                    "--lr",
                    "0.001",
                    "--hard-negatives",
                    "2",
                    "--d-model",
                    "96",
                    "--emb-dim",
                    "64",
                    "--num-layers",
                    "2",
                    "--overfit-train",
                ]
            )
            self.assertEqual(rc_ctrl, 0)

            eval_out = td_p / "eval.json"
            rc_ev = models_cli_main(
                [
                    "eval",
                    "--checkpoint",
                    str(out_g2 / "ckpt_best.pt"),
                    "--data-dir",
                    str(data_dir),
                    "--k",
                    "5",
                    "--compare-baselines",
                    "--n-boot",
                    "200",
                    "--out-json",
                    str(eval_out),
                ]
            )
            self.assertEqual(rc_ev, 0)
            ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(ev_data["kernel_authority"], 0)
            self.assertIn("bm25", ev_data["baselines"])
            self.assertIn("two_step_search", ev_data["baselines"])
            self.assertIn("same_file_top10", ev_data["baselines"])

            score_out = td_p / "scores.jsonl"
            goals_file = td_p / "goals.jsonl"
            goals_file.write_text(
                "\n".join(json.dumps(r) for r in theorems[2:5]) + "\n",
                encoding="utf-8",
            )
            rc_sc = models_cli_main(
                [
                    "score",
                    "--checkpoint",
                    str(out_g2 / "ckpt_best.pt"),
                    "--data-dir",
                    str(data_dir),
                    "--goals-jsonl",
                    str(goals_file),
                    "--k",
                    "5",
                    "--out-jsonl",
                    str(score_out),
                ]
            )
            self.assertEqual(rc_sc, 0)
            scored_lines = [json.loads(ln) for ln in score_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(scored_lines), 3)
            self.assertEqual(len(scored_lines[0]["ranked"]), 5)

    def test_hybrid_reranker_overfit_32_theorems_std_anon_standalone_and_amp(self) -> None:
        import torch

        theorems, defs, haves = build_synthetic_32_theorem_corpus()
        for anonymized in (False, True):
            with self.subTest(arch="hybrid_reranker", anonymized=anonymized):
                with tempfile.TemporaryDirectory(prefix=f"pp-r8-hr-{anonymized}-") as td:
                    out_dir = Path(td)
                    summary = train_premise_finder(
                        arch="hybrid_reranker",
                        theorems=theorems,
                        defs=defs,
                        have_steps=haves,
                        out_dir=out_dir,
                        anonymized=anonymized,
                        epochs=25,
                        batch_size=16,
                        lr=2e-3,
                        seed=20270101,
                        d_model=96,
                        emb_dim=64,
                        num_layers=2,
                        rerank_hidden_dim=128,
                        dropout=0.0,
                        use_amp=True,
                        overfit_train=True,
                        device="auto",
                    )
                    self.assertEqual(summary["arch"], "hybrid_reranker")
                    self.assertLessEqual(summary["param_count"], MAX_PARAMS)
                    self.assertEqual(summary["batchnorm_layer_count"], 0)
                    self.assertEqual(summary["amp_enabled"], bool(torch.cuda.is_available()))
                    self.assertLess(summary["single_vs_batch_invariance"]["max_diff"], 1e-5)
                    self.assertGreater(
                        summary["eval_recall_at_5"],
                        0.90,
                        msg=f"HybridReranker anonymized={anonymized} Recall@5={summary['eval_recall_at_5']}",
                    )

                    # Reload cleanly into HybridRerankerPremiseFinder (both full and standalone-no-same-file!)
                    finder = load_premise_finder_from_checkpoint(
                        out_dir / "ckpt_best.pt",
                        list(theorems) + list(defs),
                        earlier_theorems=theorems,
                    )
                    self.assertIsInstance(finder, HybridRerankerPremiseFinder)
                    ev_targets = [t for t in theorems if t["used_theorems"]]
                    eval_res = evaluate_finder(finder, ev_targets, k=5)
                    self.assertGreater(eval_res["mean_recall_at_k"], 0.90)

                    # Standalone exam ablation (disable_same_file_features=True) & AbstentionGate
                    finder_standalone = load_premise_finder_from_checkpoint(
                        out_dir / "ckpt_best.pt",
                        list(theorems) + list(defs),
                        earlier_theorems=None,
                        disable_same_file_features=True,
                    )
                    eval_standalone = evaluate_finder(finder_standalone, ev_targets, k=5)
                    self.assertGreater(eval_standalone["mean_recall_at_k"], 0.85)

                    gate = AbstentionGate(finder_standalone)
                    dec = gate.decide(ev_targets[0], k=5)
                    self.assertEqual(len(dec.features.__dict__), 8)

    def test_amp_flag_clean_noop_on_cpu_and_enabled_on_cuda_for_all_archs(self) -> None:
        import torch

        theorems, defs, _haves = build_synthetic_32_theorem_corpus()
        for arch in ("gnn", "transformer", "hybrid_reranker"):
            with self.subTest(arch=arch):
                with tempfile.TemporaryDirectory(prefix=f"pp-r8-amp-{arch}-") as td:
                    out_cpu = Path(td) / "cpu"
                    s_cpu = train_premise_finder(
                        arch=arch,
                        theorems=theorems,
                        defs=defs,
                        out_dir=out_cpu,
                        max_steps=2,
                        batch_size=8,
                        d_model=64,
                        emb_dim=32,
                        num_layers=2,
                        n_heads=4,
                        d_ff=128,
                        rerank_hidden_dim=64,
                        use_amp=True,
                        device="cpu",
                        overfit_train=True,
                    )
                    self.assertFalse(s_cpu["amp_enabled"])
                    self.assertEqual(s_cpu["total_steps"], 2)

                    if torch.cuda.is_available():
                        out_gpu = Path(td) / "gpu"
                        s_gpu = train_premise_finder(
                            arch=arch,
                            theorems=theorems,
                            defs=defs,
                            out_dir=out_gpu,
                            max_steps=2,
                            batch_size=8,
                            d_model=64,
                            emb_dim=32,
                            num_layers=2,
                            n_heads=4,
                            d_ff=128,
                            rerank_hidden_dim=64,
                            use_amp=True,
                            device="cuda",
                            overfit_train=True,
                        )
                        self.assertTrue(s_gpu["amp_enabled"])
                        self.assertEqual(s_gpu["total_steps"], 2)


if __name__ == "__main__":
    unittest.main()
