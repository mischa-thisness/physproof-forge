#!/usr/bin/env python3
"""Round 8 TEACH-3: From-Scratch <= 10M-Weight Neural Premise Finders (GNN + Transformer).

Implements two genuinely distinct, 100% from-scratch neural premise-selection architectures
under a hard `MAX_PARAMS = 10_000_000` budget, strict fail-closed anti-pretrained guards,
hard-negative mining, matched anonymized-from-scratch training, `G1`/`G2`/`G3`/`G3_ctrl`
parity controls, and a resumable GPU training/evaluation/scoring CLI for Google Colab and
local RTX 5090 execution.

Architecture & Non-Negotiable Invariants:
  - Pure Python >= 3.10 stdlib-importable module (`pyproject.toml` `[project].dependencies == []`).
    PyTorch (`torch`) is imported strictly lazily inside `_require_torch()` so bare-stdlib CI,
    unit tests, and `guards/guard_mutation.py` stay 100% green without PyTorch installed.
  - Strictly off-kernel Class-C retrieval tool (`KERNEL_AUTHORITY == 0`,
    `EPISTEMIC_LABEL == "computed_not_proved"`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`,
    `IS_PROVER_MODEL == False`). Never registered as a proving model in `guards/model_policy.py`.
  - Strictly from-scratch (`pretrained == False`, `weight_origin == "from_scratch_random_init"`,
    `0 < param_count <= 10_000_000`, `batchnorm_layer_count == 0`, deterministic training-split
    `vocab_sha256`, pinned `corpus_snapshot_commit == "1ab3fce0f79c294402562f657bef16579d23e6bf"`).
  - Static AST guard (`assert_from_scratch_source_clean`) bans `from_pretrained`,
    `transformers`, `huggingface_hub`, `timm`, `torch.hub`, and external weight URLs.
  - Two distinct architectures (ZERO `BatchNorm` -> `< 1e-5` single-vs-batch invariance):
      1. `LeanExprTypedGNN`: basis-decomposed R-DGCN over 10 forward + 10 reverse typed
         `Lean.Expr` DAG edges with edge-type attention, LayerNorm, root+attention+mean+max
         pooling, and asymmetric L2-normalized dual-encoder heads (inspired by arXiv:2612.07376).
      2. `LeanExprMiniTransformer`: Pre-LN RoPE Transformer encoder with RMSNorm over
         preorder-linearized `Lean.Expr` DAGs (+ stripped statement tokens in standard mode;
         strictly anonymized `type_graph` only in `--anonymized` mode) with identical fast
         dual-encoder Top-K retrieval interface.
  - Compatible 1:1 with `campaigns/r8_teach_baselines.py`'s `BasePremiseFinder`,
    `AbstentionGate`, `evaluate_finder`, and `evaluate_t1_t2_t3_gates`.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from campaigns.r8_teach_baselines import (
    ALL_BASELINE_NAMES,
    AbstentionGate,
    AbstentionThresholds,
    BM25Finder,
    BasePremiseFinder,
    GoalRecord,
    HybridBM25NameFinder,
    MostUsedFinder,
    NameMatchFinder,
    PremiseRecord,
    SameFileTop10Finder,
    T3_MIN_NEW_THEOREMS_G2,
    T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
    TwoStepSearchFinder,
    _is_forbidden_module,
    _strip_goal_decl_header,
    assert_no_test_split_leakage,
    coerce_goal_record,
    coerce_premise_record,
    evaluate_finder,
    module_clustered_bootstrap_ci,
    paired_bootstrap_ci,
    recall_at_k,
    split_identifier_tokens,
    tokenize_lean_text,
)
from campaigns.r8_teach_extract import (
    DEFAULT_PRIMITIVE_CONSTANTS,
    EXPR_EDGE_TYPES,
    EXPR_NODE_KINDS,
    SNAPSHOT_COMMIT,
    anonymize_expr_graph,
    assert_disjoint_from_t3_eval,
    assert_disjoint_modules,
    assert_module_allowed,
    assert_no_autogen_leakage,
    assert_no_sorry_ax,
    assert_no_tactic_meta_leakage,
    build_global_anonymization_map,
    load_ubiquitous_filter,
    validate_expr_graph,
    validate_snapshot_commit,
)
from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Frozen Constants & Epistemic / Security Contract
# ---------------------------------------------------------------------------
SCHEMA_R8_TEACH_MODELS: str = "physproof-r8-teach-models/v1"
CHECKPOINT_SCHEMA: str = "physproof-r8-teach-checkpoint/v1"
VOCAB_SCHEMA: str = "physproof-r8-teach-vocab/v1"
TRAIN_SUMMARY_SCHEMA: str = "physproof-r8-teach-train-summary/v1"
EVAL_SUMMARY_SCHEMA: str = "physproof-r8-teach-eval-summary/v1"

MAX_PARAMS: int = 10_000_000
FROM_SCRATCH_WEIGHT_ORIGIN: str = "from_scratch_random_init"
KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"
AUTONOMOUS_RSI_DEFAULT_ENABLED: bool = False
IS_PROVER_MODEL: bool = False
MODEL_ROLE: str = "off_kernel_premise_retriever"

SUPPORTED_ARCHS: tuple[str, ...] = ("gnn", "transformer")
SUPPORTED_GENERATIONS: tuple[str, ...] = ("G1", "G2", "G2_ctrl", "G3", "G3_ctrl")
PRE_REGISTERED_SEEDS: tuple[int, ...] = (20270101, 20270102, 20270103)

DEFAULT_SINGLE_VS_BATCH_TOL: float = 1e-5
DEFAULT_MAX_NODE_SUBTOKENS: int = 6
DEFAULT_MAX_EXPR_NODES: int = 512
DEFAULT_MAX_SEQ_LEN: int = 256

# Canonical node kinds (0 = pad)
ORDERED_NODE_KINDS: tuple[str, ...] = (
    "pad",
    "const",
    "app",
    "lam",
    "forallE",
    "letE",
    "bvar",
    "sort",
    "lit",
    "proj",
    "fvar",
    "mvar",
    "truncated",
)
NODE_KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ORDERED_NODE_KINDS)}

# Canonical 10 forward edge types + 10 paired reverse edge types = 20 relations
ORDERED_EDGE_TYPES: tuple[str, ...] = (
    "app_fn",
    "app_arg",
    "forall_dom",
    "forall_body",
    "lam_dom",
    "lam_body",
    "let_type",
    "let_val",
    "let_body",
    "proj_struct",
)
NUM_FORWARD_RELATIONS: int = len(ORDERED_EDGE_TYPES)
NUM_RELATIONS: int = NUM_FORWARD_RELATIONS * 2
EDGE_TYPE_TO_ID: dict[str, int] = {e: i for i, e in enumerate(ORDERED_EDGE_TYPES)}

ORDERED_BINDER_INFOS: tuple[str, ...] = (
    "none",
    "default",
    "implicit",
    "strictImplicit",
    "instImplicit",
)
BINDER_INFO_TO_ID: dict[str, int] = {b: i for i, b in enumerate(ORDERED_BINDER_INFOS)}

# Special vocabulary tokens (deterministic indices 0..4)
PAD_TOKEN: str = "<PAD>"
UNK_TOKEN: str = "<UNK>"
CLS_TOKEN: str = "<CLS>"
SEP_TOKEN: str = "<SEP>"
REF_TOKEN: str = "<REF>"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ANON_CONST_TOKEN_RE = re.compile(r"^(?:C_\d{6}|C_UNK)$")
_ANON_LIT_TOKEN_RE = re.compile(r"^(?:L_\d{6}|L_UNK)$")
_ANON_BINDER_TOKEN_RE = re.compile(r"^v\d+$")

# Static AST firewall denylists (plan M5: strictly zero pretrained weights or hubs)
FORBIDDEN_PRETRAINED_MODULES: frozenset[str] = frozenset(
    {
        "transformers",
        "huggingface_hub",
        "timm",
        "torchvision",
        "torchaudio",
        "sentence_transformers",
        "diffusers",
        "datasets",
        "peft",
        "accelerate",
        "vllm",
        "openai",
        "anthropic",
    }
)
FORBIDDEN_PRETRAINED_CALLS: frozenset[str] = frozenset(
    {
        "from_pretrained",
        "hf_hub_download",
        "snapshot_download",
        "load_state_dict_from_url",
        "download_url_to_file",
        "urlretrieve",
    }
)
FORBIDDEN_WEIGHT_URL_SUBSTRINGS: tuple[str, ...] = (
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "download.pytorch.org",
    "pytorch.org/models",
    "hf://",
    ".safetensors",
    ".gguf",
)
_GUARD_DENYLIST_ASSIGN_NAMES: frozenset[str] = frozenset(
    {
        "FORBIDDEN_PRETRAINED_MODULES",
        "FORBIDDEN_PRETRAINED_CALLS",
        "FORBIDDEN_WEIGHT_URL_SUBSTRINGS",
    }
)
_BATCHNORM_STATE_SUFFIXES: tuple[str, ...] = (
    ".running_mean",
    ".running_var",
    ".num_batches_tracked",
)


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class TeachModelsError(ValueError):
    """Base fail-closed error for Round 8 TEACH-3 neural premise finders."""


class FromScratchGuardError(TeachModelsError):
    """Raised when a checkpoint, model, or source violates from-scratch / <=10M invariants."""


class AnonymizedLeakageError(TeachModelsError):
    """Raised when non-anonymized surface identifiers leak into an anonymized vocab/run."""


class ParityGuardError(TeachModelsError):
    """Raised when G2_ctrl/G3_ctrl fails exact sample, step, or hyperparameter parity."""


class TorchUnavailableError(RuntimeError):
    """Raised cleanly when torch-dependent training/inference is invoked without PyTorch."""


# ---------------------------------------------------------------------------
# Lazy PyTorch Loader (Zero Top-Level Dependency)
# ---------------------------------------------------------------------------
def _require_torch() -> Any:
    """Lazily import `torch` only when training/inference code actually runs.

    Raises `TorchUnavailableError` (cleanly testable with `sys.modules['torch'] = None`)
    without ever affecting stdlib-only imports or guard checks.
    """
    try:
        mod = importlib.import_module("torch")
    except Exception as exc:  # noqa: BLE001
        raise TorchUnavailableError(
            "PyTorch (`torch`) is not available in this environment; "
            "pure-stdlib guards remain operational, install optional `[gpu]` extra for training."
        ) from exc
    if mod is None:
        raise TorchUnavailableError(
            "PyTorch (`torch`) is disabled (`None`) in this environment."
        )
    return mod


def is_torch_available() -> bool:
    """Return True iff PyTorch can be lazily imported."""
    try:
        _require_torch()
        return True
    except TorchUnavailableError:
        return False


# ---------------------------------------------------------------------------
# Pure-Stdlib Mechanical From-Scratch & Epistemic Guards (Plan M5)
# ---------------------------------------------------------------------------
def compute_vocab_sha256(vocab: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a serialized `SnapshotVocab` dictionary."""
    if not isinstance(vocab, Mapping):
        raise FromScratchGuardError("vocab must be a mapping")
    tok_map = vocab.get("token_to_id")
    if not isinstance(tok_map, Mapping) or len(tok_map) == 0:
        raise FromScratchGuardError("vocab must carry non-empty token_to_id mapping")
    canonical_obj = {
        "schema": str(vocab.get("schema", VOCAB_SCHEMA)),
        "anonymized": bool(vocab.get("anonymized", False)),
        "max_vocab_size": int(vocab.get("max_vocab_size", len(tok_map))),
        "token_to_id": {str(k): int(v) for k, v in sorted(tok_map.items())},
    }
    raw = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def assert_anonymized_vocab_clean(vocab: Mapping[str, Any], *, context: str = "vocab") -> None:
    """Fail-closed guard: an anonymized vocabulary may hold ONLY structural tags, primitives, and opaque IDs."""
    if not bool(vocab.get("anonymized", False)):
        return
    tok_map = vocab.get("token_to_id")
    if not isinstance(tok_map, Mapping):
        raise AnonymizedLeakageError(f"{context}: missing token_to_id")

    allowed_structural_prefixes = (
        "<PAD>",
        "<UNK>",
        "<CLS>",
        "<SEP>",
        "<REF>",
        "<NODE:",
        "<EDGE:",
        "<BI:",
        "<BVAR:",
        "<PROJ:",
        "<SORT:",
        "<NONDEP:",
    )
    leaked: list[str] = []
    for tok in tok_map.keys():
        t = str(tok)
        if any(t == p or t.startswith(p) for p in allowed_structural_prefixes):
            continue
        if t.startswith("const:"):
            inner = t[len("const:") :]
            if inner in DEFAULT_PRIMITIVE_CONSTANTS or _ANON_CONST_TOKEN_RE.match(inner):
                continue
            leaked.append(t)
            continue
        if t.startswith("lit:"):
            inner = t[len("lit:") :]
            if _ANON_LIT_TOKEN_RE.match(inner):
                continue
            leaked.append(t)
            continue
        if t in DEFAULT_PRIMITIVE_CONSTANTS:
            continue
        if _ANON_CONST_TOKEN_RE.match(t) or _ANON_LIT_TOKEN_RE.match(t) or _ANON_BINDER_TOKEN_RE.match(t):
            continue
        leaked.append(t)
    if leaked:
        raise AnonymizedLeakageError(
            f"{context}: raw non-anonymized tokens leaked into anonymized vocab: {leaked[:8]}"
        )


def assert_from_scratch_source_clean(
    source_text: str,
    *,
    context: str = "source",
) -> dict[str, Any]:
    """Static AST firewall banning pretrained model loaders, hub imports, and external weight URLs."""
    if not isinstance(source_text, str) or not source_text.strip():
        raise FromScratchGuardError(f"{context}: empty source text")
    try:
        tree = ast.parse(source_text)
    except SyntaxError as exc:
        raise FromScratchGuardError(f"{context}: source failed AST parse: {exc}") from exc

    violations: list[str] = []

    def _is_denylist_assign(node: ast.AST) -> bool:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in _GUARD_DENYLIST_ASSIGN_NAMES:
                    return True
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _GUARD_DENYLIST_ASSIGN_NAMES:
                return True
        return False

    def _walk(node: ast.AST) -> None:
        if _is_denylist_assign(node):
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_PRETRAINED_MODULES or alias.name == "torch.hub" or alias.name.startswith("torch.hub."):
                    violations.append(f"line {node.lineno}: forbidden import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root in FORBIDDEN_PRETRAINED_MODULES or mod == "torch.hub" or mod.startswith("torch.hub."):
                violations.append(f"line {node.lineno}: forbidden from-import `{mod}`")
            if mod == "torch":
                for alias in node.names:
                    if alias.name == "hub":
                        violations.append(f"line {node.lineno}: forbidden `from torch import hub`")
            for alias in node.names:
                if alias.name in FORBIDDEN_PRETRAINED_CALLS:
                    violations.append(f"line {node.lineno}: forbidden imported symbol `{alias.name}`")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_PRETRAINED_CALLS:
                violations.append(f"line {node.lineno}: forbidden attribute `.{node.attr}`")
            if node.attr == "hub" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                violations.append(f"line {node.lineno}: forbidden `torch.hub` access")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_PRETRAINED_CALLS:
                    violations.append(f"line {node.lineno}: forbidden call `{node.func.id}()`")
                if node.func.id == "__import__" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        r0 = arg0.value.split(".", 1)[0]
                        if r0 in FORBIDDEN_PRETRAINED_MODULES or arg0.value.startswith("torch.hub"):
                            violations.append(f"line {node.lineno}: forbidden dynamic import `{arg0.value}`")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    r0 = arg0.value.split(".", 1)[0]
                    if r0 in FORBIDDEN_PRETRAINED_MODULES or arg0.value.startswith("torch.hub"):
                        violations.append(f"line {node.lineno}: forbidden importlib `{arg0.value}`")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for bad_url in FORBIDDEN_WEIGHT_URL_SUBSTRINGS:
                if bad_url in low:
                    violations.append(f"line {node.lineno}: forbidden external weight URL marker `{bad_url}`")
                    break

        for child in ast.iter_child_nodes(node):
            _walk(child)

    _walk(tree)
    if violations:
        raise FromScratchGuardError(
            f"{context}: static from-scratch AST guard failed ({len(violations)} violation(s)): "
            f"{violations[:8]}"
        )
    return {"ok": True, "context": context, "violations": 0}


def count_model_trainable_params(model: Any) -> int:
    """Count exact trainable scalar weights in a PyTorch `nn.Module`."""
    return int(sum(int(p.numel()) for p in model.parameters() if p.requires_grad))


def count_batchnorm_layers(model: Any) -> int:
    """Count all BatchNorm layers inside a PyTorch `nn.Module` (must be strictly 0)."""
    torch = _require_torch()
    bn_base = torch.nn.modules.batchnorm._BatchNorm
    return int(sum(1 for m in model.modules() if isinstance(m, bn_base)))


def assert_from_scratch_checkpoint_guard(
    metadata: Mapping[str, Any],
    *,
    state_dict: Mapping[str, Any] | None = None,
    vocab: Mapping[str, Any] | None = None,
    model: Any | None = None,
    expected_snapshot_commit: str = SNAPSHOT_COMMIT,
    max_params: int = MAX_PARAMS,
    context: str = "checkpoint",
) -> dict[str, Any]:
    """Fail-closed mechanical guard (Plan M5) enforced pre-training, on save, and on load.

    Verifies:
      1. `0 < param_count <= MAX_PARAMS` (`10_000_000`) and matches `model` / `state_dict` if given.
      2. `pretrained is False` and `weight_origin == "from_scratch_random_init"`.
      3. Valid 64-hex `vocab_sha256` (matching `compute_vocab_sha256(vocab)` if `vocab` supplied).
      4. `corpus_snapshot_commit == SNAPSHOT_COMMIT` (fail-closed via `validate_snapshot_commit`).
      5. `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`,
         `autonomous_rsi_default_enabled is False`, `is_prover_model is False`.
      6. `arch in SUPPORTED_ARCHS` and strictly `0` BatchNorm layers / state buffers.
      7. Clean anonymized vocabulary when `anonymized is True`.
      8. Zero PII / local paths in serialized metadata.
    """
    if not isinstance(metadata, Mapping):
        raise FromScratchGuardError(f"{context}: checkpoint metadata must be a mapping")

    arch = str(metadata.get("arch", "")).strip().lower()
    if arch not in SUPPORTED_ARCHS:
        raise FromScratchGuardError(
            f"{context}: unsupported arch={arch!r}; expected one of {SUPPORTED_ARCHS}"
        )

    param_count = metadata.get("param_count")
    if isinstance(param_count, bool) or not isinstance(param_count, int) or param_count <= 0:
        raise FromScratchGuardError(
            f"{context}: param_count must be a positive int, got {param_count!r}"
        )
    if param_count > max_params:
        raise FromScratchGuardError(
            f"{context}: param_count={param_count:,} exceeds hard from-scratch budget MAX_PARAMS={max_params:,}"
        )

    if metadata.get("pretrained") is not False:
        raise FromScratchGuardError(
            f"{context}: pretrained must be strictly False (got {metadata.get('pretrained')!r})"
        )

    weight_origin = metadata.get("weight_origin")
    if weight_origin != FROM_SCRATCH_WEIGHT_ORIGIN:
        raise FromScratchGuardError(
            f"{context}: weight_origin must be {FROM_SCRATCH_WEIGHT_ORIGIN!r}, got {weight_origin!r}"
        )

    vocab_sha = metadata.get("vocab_sha256")
    if not isinstance(vocab_sha, str) or not _SHA256_HEX_RE.match(vocab_sha):
        raise FromScratchGuardError(
            f"{context}: invalid or missing 64-hex vocab_sha256={vocab_sha!r}"
        )
    if vocab is not None:
        actual_vocab_sha = compute_vocab_sha256(vocab)
        if actual_vocab_sha != vocab_sha:
            raise FromScratchGuardError(
                f"{context}: vocab_sha256 mismatch ({actual_vocab_sha} != {vocab_sha})"
            )
        if bool(metadata.get("anonymized", False)):
            assert_anonymized_vocab_clean(vocab, context=f"{context}:vocab")

    commit = str(metadata.get("corpus_snapshot_commit", ""))
    validate_snapshot_commit(commit, expected_snapshot=expected_snapshot_commit)

    ka = metadata.get("kernel_authority")
    if isinstance(ka, bool) or ka != KERNEL_AUTHORITY:
        raise FromScratchGuardError(
            f"{context}: kernel_authority must be 0, got {ka!r}"
        )
    if metadata.get("epistemic_label") != EPISTEMIC_LABEL:
        raise FromScratchGuardError(
            f"{context}: epistemic_label must be {EPISTEMIC_LABEL!r}, got {metadata.get('epistemic_label')!r}"
        )
    if metadata.get("autonomous_rsi_default_enabled") is not False:
        raise FromScratchGuardError(
            f"{context}: autonomous_rsi_default_enabled must be strictly False "
            f"(got {metadata.get('autonomous_rsi_default_enabled')!r})"
        )
    if metadata.get("is_prover_model") is not False:
        raise FromScratchGuardError(
            f"{context}: premise finder must have is_prover_model == False (never a proving model)"
        )

    bn_count = metadata.get("batchnorm_layer_count")
    if isinstance(bn_count, bool) or not isinstance(bn_count, int) or bn_count != 0:
        raise FromScratchGuardError(
            f"{context}: batchnorm_layer_count must be strictly 0 (got {bn_count!r})"
        )

    if state_dict is not None:
        bn_keys = [
            str(k)
            for k in state_dict.keys()
            if any(str(k).endswith(suf) for suf in _BATCHNORM_STATE_SUFFIXES)
        ]
        if bn_keys:
            raise FromScratchGuardError(
                f"{context}: BatchNorm buffers forbidden in state_dict: {bn_keys[:6]}"
            )
        sd_params = 0
        for val in state_dict.values():
            if hasattr(val, "numel"):
                sd_params += int(val.numel())
            elif isinstance(val, (list, tuple)):
                sd_params += len(val)
        if sd_params > max_params:
            raise FromScratchGuardError(
                f"{context}: state_dict tensor element count {sd_params:,} exceeds MAX_PARAMS={max_params:,}"
            )

    if model is not None:
        actual_params = count_model_trainable_params(model)
        if actual_params != param_count:
            raise FromScratchGuardError(
                f"{context}: live model param_count={actual_params:,} != metadata param_count={param_count:,}"
            )
        if actual_params > max_params:
            raise FromScratchGuardError(
                f"{context}: live model param_count={actual_params:,} exceeds MAX_PARAMS={max_params:,}"
            )
        live_bn = count_batchnorm_layers(model)
        if live_bn != 0:
            raise FromScratchGuardError(
                f"{context}: live model contains {live_bn} BatchNorm layer(s); strictly 0 allowed"
            )

    assert_zero_pii(json.dumps(dict(metadata), sort_keys=True), context=f"{context}_metadata")
    return {
        "ok": True,
        "arch": arch,
        "param_count": param_count,
        "vocab_sha256": vocab_sha,
        "corpus_snapshot_commit": commit,
    }


def assert_generation_parity(
    generation: str,
    *,
    added_theorems_count: int,
    added_haves_count: int,
    max_steps: int | None,
    batch_size: int,
    lr: float,
    hard_negatives: int,
    seed: int,
    reference_summary: Mapping[str, Any],
    context: str = "generation_parity",
) -> None:
    """Fail-closed parity guard ensuring `G2_ctrl` / `G3_ctrl` match `G2` / `G3` identically (Plan §3.3)."""
    if generation not in ("G2_ctrl", "G3_ctrl"):
        return
    expected_ref_gen = "G2" if generation == "G2_ctrl" else "G3"
    ref_gen = str(reference_summary.get("generation", ""))
    if ref_gen != expected_ref_gen:
        raise ParityGuardError(
            f"{context}: {generation} requires reference_summary from {expected_ref_gen!r}, got {ref_gen!r}"
        )
    checks = [
        ("extra_theorems_count", added_theorems_count, int(reference_summary.get("extra_theorems_count", -1))),
        ("extra_haves_count", added_haves_count, int(reference_summary.get("extra_haves_count", -1))),
        ("batch_size", int(batch_size), int(reference_summary.get("batch_size", -1))),
        ("hard_negatives", int(hard_negatives), int(reference_summary.get("hard_negatives", -1))),
        ("seed", int(seed), int(reference_summary.get("seed", -1))),
    ]
    for field, actual, expected in checks:
        if actual != expected:
            raise ParityGuardError(
                f"{context}: {generation} parity mismatch on `{field}` ({actual} != {expected})"
            )
    ref_steps = int(reference_summary.get("total_steps", -1))
    if max_steps is None or int(max_steps) != ref_steps:
        raise ParityGuardError(
            f"{context}: {generation} requires explicit max_steps == {ref_steps} (got {max_steps!r})"
        )
    ref_lr = float(reference_summary.get("lr", -1.0))
    if not math.isclose(float(lr), ref_lr, rel_tol=1e-9, abs_tol=1e-12):
        raise ParityGuardError(
            f"{context}: {generation} lr mismatch ({lr} != {ref_lr})"
        )


def check_t3_generation_floor(
    generation: str,
    *,
    added_theorems_count: int,
    cumulative_added_theorems: int | None = None,
    min_g2: int = T3_MIN_NEW_THEOREMS_G2,
    min_g3: int = T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
) -> dict[str, Any]:
    """Fail-closed T3 floor check before launching G2/G2_ctrl/G3/G3_ctrl GPU training.

    Requires `>= 50` newly proved theorems in `G2`/`G2_ctrl` and `>= 100` cumulative
    newly proved theorems by `G3`/`G3_ctrl`. When unmet, returns
    `status = "not_tested_insufficient_new_theorems"` and `skip_gpu_training = True`.
    """
    if generation == "G1":
        return {
            "generation": generation,
            "status": "not_applicable_g1",
            "meets_floor": True,
            "skip_gpu_training": False,
            "added_theorems_count": int(added_theorems_count),
            "required_floor": 0,
        }
    if generation in ("G2", "G2_ctrl"):
        meets = int(added_theorems_count) >= int(min_g2)
        return {
            "generation": generation,
            "status": "ok" if meets else "not_tested_insufficient_new_theorems",
            "meets_floor": meets,
            "skip_gpu_training": not meets,
            "added_theorems_count": int(added_theorems_count),
            "required_floor": int(min_g2),
        }
    if generation in ("G3", "G3_ctrl"):
        cum = int(cumulative_added_theorems) if cumulative_added_theorems is not None else int(added_theorems_count)
        meets = cum >= int(min_g3)
        return {
            "generation": generation,
            "status": "ok" if meets else "not_tested_insufficient_new_theorems",
            "meets_floor": meets,
            "skip_gpu_training": not meets,
            "added_theorems_count": int(added_theorems_count),
            "cumulative_added_theorems": cum,
            "required_floor": int(min_g3),
        }
    raise TeachModelsError(f"Unsupported generation={generation!r}")


# ---------------------------------------------------------------------------
# Pure-Stdlib Data Loading, Module-Grouped Splits & Fallback Expr Graph Builder
# ---------------------------------------------------------------------------
def build_fallback_expr_graph(
    statement: str,
    constants: Sequence[str] = (),
    *,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
) -> dict[str, Any]:
    """Deterministically build a valid `type_graph` when a record carries only statement/constants."""
    consts: list[str] = []
    seen: set[str] = set()
    for c in constants:
        clean = str(c).strip()
        if clean and clean not in seen:
            seen.add(clean)
            consts.append(clean)
    if not consts and statement:
        body = _strip_goal_decl_header(statement)
        for tok in tokenize_lean_text(body, include_full_idents=True, include_symbols=False):
            if tok and tok not in seen:
                seen.add(tok)
                consts.append(tok)
    if not consts:
        return {
            "root": 0,
            "node_count": 1,
            "edge_count": 0,
            "truncated": False,
            "nodes": [{"id": 0, "kind": "sort", "level": "Prop"}],
            "edges": [],
        }

    cap = max(2, min(max_nodes - 1, len(consts)))
    truncated = len(consts) > cap
    chosen = consts[:cap]
    nodes: list[dict[str, Any]] = [{"id": 0, "kind": "forallE", "binder_info": "default"}]
    edges: list[list[Any]] = []
    for idx, cname in enumerate(chosen, start=1):
        nodes.append({"id": idx, "kind": "const", "name": cname})
        etype = "forall_body" if idx == len(chosen) else "forall_dom"
        edges.append([0, idx, etype])
    return {
        "root": 0,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "truncated": truncated,
        "nodes": nodes,
        "edges": edges,
    }


def fuse_have_step_expr_graph(
    have_record: Mapping[str, Any],
    *,
    max_hyps: int = 4,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
) -> dict[str, Any]:
    """Fuse `have_goal_type_expr` and trailing `local_hyps_exprs` into one valid `Lean.Expr` graph."""
    goal_g = have_record.get("have_goal_type_expr")
    if not isinstance(goal_g, Mapping) or not goal_g.get("nodes"):
        return build_fallback_expr_graph(
            str(have_record.get("statement", "")),
            have_record.get("constants", ()),
            max_nodes=max_nodes,
        )
    validate_expr_graph(goal_g, context="fuse_have_step_goal")
    hyps = [
        h
        for h in (have_record.get("local_hyps_exprs") or ())
        if isinstance(h, Mapping) and isinstance(h.get("type_graph"), Mapping) and h["type_graph"].get("nodes")
    ]
    if not hyps:
        return dict(goal_g)

    selected_hyps = hyps[-max_hyps:]
    nodes: list[dict[str, Any]] = []
    edges: list[list[Any]] = []
    truncated = bool(goal_g.get("truncated", False))

    # Build a chain of `forallE` wrappers: H_1 -> H_2 -> ... -> Goal
    def _append_subgraph(sub: Mapping[str, Any], budget_left: int) -> int:
        nonlocal truncated
        base = len(nodes)
        sub_nodes = sub["nodes"]
        if len(sub_nodes) <= budget_left:
            id_map: dict[int, int] = {}
            for nd in sub_nodes:
                new_id = len(nodes)
                id_map[int(nd["id"])] = new_id
                cp = dict(nd)
                cp["id"] = new_id
                nodes.append(cp)
            for s, d, et in sub["edges"]:
                if int(s) in id_map and int(d) in id_map:
                    edges.append([id_map[int(s)], id_map[int(d)], et])
            return base
        truncated = True
        take = max(1, budget_left)
        id_map = {}
        for nd in sub_nodes[:take]:
            new_id = len(nodes)
            id_map[int(nd["id"])] = new_id
            cp = dict(nd)
            cp["id"] = new_id
            nodes.append(cp)
        for s, d, et in sub["edges"]:
            if int(s) in id_map and int(d) in id_map:
                edges.append([id_map[int(s)], id_map[int(d)], et])
        return base

    # Reserve spine forallE nodes: 0 .. len(selected_hyps)-1
    n_spine = len(selected_hyps)
    for i in range(n_spine):
        nodes.append({"id": i, "kind": "forallE", "binder_info": "default"})
    for i in range(n_spine - 1):
        edges.append([i, i + 1, "forall_body"])

    # Attach goal graph first to guarantee goal fits inside max_nodes
    goal_budget = max(16, max_nodes - n_spine - n_spine * 16)
    goal_root = _append_subgraph(goal_g, min(goal_budget, max_nodes - len(nodes)))
    edges.append([n_spine - 1, goal_root, "forall_body"])

    # Attach hypothesis subgraphs to remaining budget
    for i, hyp in enumerate(selected_hyps):
        rem = max_nodes - len(nodes)
        if rem <= 1:
            truncated = True
            tid = len(nodes)
            if rem == 1:
                nodes.append({"id": tid, "kind": "truncated"})
                edges.append([i, tid, "forall_dom"])
            else:
                edges.append([i, goal_root, "forall_dom"])
            continue
        per_hyp_cap = max(8, rem // max(1, n_spine - i))
        h_root = _append_subgraph(hyp["type_graph"], min(per_hyp_cap, rem))
        edges.append([i, h_root, "forall_dom"])

    return {
        "root": 0,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "truncated": truncated,
        "nodes": nodes,
        "edges": edges,
    }


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL lines deterministically."""
    if not path.is_file():
        raise TeachModelsError(f"JSONL file not found: {path.name}")
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise TeachModelsError(f"{path.name}:{ln}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise TeachModelsError(f"{path.name}:{ln}: expected JSON object")
            out.append(obj)
    return out


def load_tactic_meta_constants_from_dir(data_dir: Path) -> frozenset[str]:
    """Load locked `tactic_meta_constants` from `data_dir/ubiquitous_filter.json` when present."""
    uf_path = data_dir / "ubiquitous_filter.json"
    if not uf_path.is_file():
        return frozenset()
    uf_data, _sha = load_ubiquitous_filter(uf_path)
    return frozenset(
        str(c).strip() for c in (uf_data.get("tactic_meta_constants") or ()) if str(c).strip()
    )


def load_teach_dataset(
    data_dir: Path,
    *,
    include_haves: bool = True,
    validate_records: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `(theorems, defs, have_steps)` from a packaged TEACH-1 directory (fail-closed)."""
    thms_path = data_dir / "theorems.jsonl"
    defs_path = data_dir / "defs.jsonl"
    haves_path = data_dir / "have_steps.jsonl"

    theorems = load_jsonl_records(thms_path)
    defs = load_jsonl_records(defs_path) if defs_path.is_file() else []
    haves = load_jsonl_records(haves_path) if (include_haves and haves_path.is_file()) else []
    tactic_meta_set = load_tactic_meta_constants_from_dir(data_dir)

    if validate_records:
        for rec in theorems:
            mod = str(rec.get("module", ""))
            if mod:
                assert_module_allowed(mod, context=f"load_theorem:{rec.get('name', '?')}")
            used = rec.get("used_theorems", rec.get("used_theorems_raw", ()))
            assert_no_autogen_leakage(used, context=f"load_theorem:{rec.get('name', '?')}")
            assert_no_sorry_ax(
                used,
                uses_sorry_ax=bool(rec.get("uses_sorry_ax", False)),
                context=f"load_theorem:{rec.get('name', '?')}",
            )
            assert_no_tactic_meta_leakage(
                used,
                tactic_meta_constants=tactic_meta_set,
                context=f"load_theorem:{rec.get('name', '?')}",
            )
            if isinstance(rec.get("type_graph"), Mapping):
                validate_expr_graph(rec["type_graph"], context=f"load_theorem:{rec.get('name', '?')}")
            if "split" in rec:
                assert_no_test_split_leakage([rec], context="load_teach_dataset")
        for hrec in haves:
            mod = str(hrec.get("module", ""))
            if mod:
                assert_module_allowed(mod, context=f"load_have:{hrec.get('parent_theorem', '?')}")
            used_h = hrec.get("used_theorems_in_have_proof", ())
            assert_no_autogen_leakage(used_h, context=f"load_have:{hrec.get('parent_theorem', '?')}")
            assert_no_sorry_ax(
                used_h,
                uses_sorry_ax=bool(hrec.get("uses_sorry_ax", False)),
                context=f"load_have:{hrec.get('parent_theorem', '?')}",
            )
            assert_no_tactic_meta_leakage(
                used_h,
                tactic_meta_constants=tactic_meta_set,
                context=f"load_have:{hrec.get('parent_theorem', '?')}",
            )
            if isinstance(hrec.get("have_goal_type_expr"), Mapping):
                validate_expr_graph(
                    hrec["have_goal_type_expr"],
                    context=f"load_have:{hrec.get('parent_theorem', '?')}",
                )
    return theorems, defs, haves


def split_records_by_module(
    theorems: Sequence[Mapping[str, Any]],
    have_steps: Sequence[Mapping[str, Any]] = (),
    *,
    val_fraction: float = 0.1,
    seed: int = 20270101,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition theorems and `have` steps by FULL Lean module (Plan M3).

    Enforces fail-closed `assert_disjoint_modules` across combined train vs val records so
    sibling lemmas and intermediate `have` steps NEVER cross the train/val boundary.
    """
    if not (0.0 <= float(val_fraction) < 1.0):
        raise TeachModelsError(f"val_fraction must lie in [0, 1), got {val_fraction!r}")

    all_mods = sorted(
        {
            str(r.get("module", "")).strip()
            for r in (*theorems, *have_steps)
            if str(r.get("module", "")).strip()
        }
    )
    if val_fraction == 0.0 or len(all_mods) < 2:
        train_t = [dict(r) for r in theorems]
        train_h = [dict(r) for r in have_steps]
        return train_t, [], train_h, []

    rng = random.Random(int(seed))
    shuffled_mods = list(all_mods)
    rng.shuffle(shuffled_mods)
    n_val = max(1, int(round(len(shuffled_mods) * float(val_fraction))))
    if n_val >= len(shuffled_mods):
        n_val = len(shuffled_mods) - 1
    val_mods = set(shuffled_mods[:n_val])

    train_t = [dict(r) for r in theorems if str(r.get("module", "")).strip() not in val_mods]
    val_t = [dict(r) for r in theorems if str(r.get("module", "")).strip() in val_mods]
    train_h = [dict(r) for r in have_steps if str(r.get("module", "")).strip() not in val_mods]
    val_h = [dict(r) for r in have_steps if str(r.get("module", "")).strip() in val_mods]

    assert_disjoint_modules(train_t + train_h, val_t + val_h, context="r8_teach_models_split")
    return train_t, val_t, train_h, val_h


def prepare_training_splits(
    theorems: Sequence[Mapping[str, Any]],
    have_steps: Sequence[Mapping[str, Any]] = (),
    *,
    extra_train_records: Sequence[Mapping[str, Any]] = (),
    t3_eval_manifest: Mapping[str, Any] | None = None,
    max_extra_theorems: int | None = None,
    max_extra_haves: int | None = None,
    val_fraction: float = 0.1,
    seed: int = 20270101,
) -> dict[str, list[dict[str, Any]]]:
    """Pure-stdlib fail-closed split builder enforcing T3 firewall and train/val module disjointness."""
    extra_thms: list[dict[str, Any]] = []
    extra_haves: list[dict[str, Any]] = []
    if extra_train_records:
        if t3_eval_manifest is not None:
            assert_disjoint_from_t3_eval(
                extra_train_records,
                t3_eval_manifest,
                context="prepare_training_splits_extra",
            )
        for rec in extra_train_records:
            if "have_goal_type_expr" in rec or "used_theorems_in_have_proof" in rec:
                extra_haves.append(dict(rec))
            else:
                extra_thms.append(dict(rec))
        rng_extra = random.Random(int(seed) + 7919)
        if max_extra_theorems is not None and len(extra_thms) > max_extra_theorems:
            extra_thms.sort(key=lambda r: (str(r.get("module", "")), str(r.get("name", ""))))
            rng_extra.shuffle(extra_thms)
            extra_thms = extra_thms[:max_extra_theorems]
        if max_extra_haves is not None and len(extra_haves) > max_extra_haves:
            extra_haves.sort(
                key=lambda r: (
                    str(r.get("module", "")),
                    str(r.get("parent_theorem", "")),
                    int(r.get("step_index", 0)),
                )
            )
            rng_extra.shuffle(extra_haves)
            extra_haves = extra_haves[:max_extra_haves]

    train_t, val_t, train_h, val_h = split_records_by_module(
        theorems,
        have_steps,
        val_fraction=val_fraction,
        seed=seed,
    )
    train_t = list(train_t) + extra_thms
    train_h = list(train_h) + extra_haves
    if val_t or val_h:
        assert_disjoint_modules(
            train_t + train_h,
            val_t + val_h,
            context="prepare_training_splits_post_extra",
        )
    return {
        "train_theorems": train_t,
        "val_theorems": val_t,
        "train_haves": train_h,
        "val_haves": val_h,
        "extra_theorems": extra_thms,
        "extra_haves": extra_haves,
    }


# ---------------------------------------------------------------------------
# Deterministic Training-Split Vocabulary (`SnapshotVocab`, SHA-256 Locked)
# ---------------------------------------------------------------------------
def _extract_node_token_strings(
    node: Mapping[str, Any],
    *,
    anonymized: bool,
    max_subtokens: int = DEFAULT_MAX_NODE_SUBTOKENS,
) -> list[str]:
    """Extract deterministic token string(s) for a single `Lean.Expr` graph node."""
    kind = str(node.get("kind", "truncated"))
    if kind in ("const", "proj", "fvar"):
        raw = str(node.get("type_name" if kind == "proj" else "name", "")).strip()
        if not raw:
            return []
        if anonymized:
            if raw in DEFAULT_PRIMITIVE_CONSTANTS or _ANON_CONST_TOKEN_RE.match(raw):
                return [f"const:{raw}"]
            return ["const:C_UNK"]
        toks = [f"const:{raw}"]
        for sub in split_identifier_tokens(raw, include_full=False, drop_stopwords=True):
            st = f"sub:{sub}"
            if st not in toks:
                toks.append(st)
            if len(toks) >= max_subtokens:
                break
        return toks[:max_subtokens]
    if kind == "lit":
        val = str(node.get("value", "")).strip()
        if anonymized:
            if _ANON_LIT_TOKEN_RE.match(val):
                return [f"lit:{val}"]
            return ["lit:L_UNK"]
        lk = str(node.get("lit_kind", "unk")).strip()
        return [f"lit:{lk}:{val[:32]}"]
    if kind == "sort":
        lvl = str(node.get("level", "Prop")).strip()
        return [f"<SORT:{lvl[:24]}>"]
    return []


@dataclass
class SnapshotVocab:
    """Deterministic vocabulary built strictly from the training split (zero external tokenizers)."""

    token_to_id: dict[str, int]
    anonymized: bool
    max_vocab_size: int
    vocab_sha256: str

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def encode_token(self, tok: str) -> int:
        return self.token_to_id.get(tok, 1)  # 1 == <UNK>

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VOCAB_SCHEMA,
            "anonymized": self.anonymized,
            "max_vocab_size": self.max_vocab_size,
            "vocab_size": len(self.token_to_id),
            "vocab_sha256": self.vocab_sha256,
            "token_to_id": dict(self.token_to_id),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SnapshotVocab:
        tok_map = {str(k): int(v) for k, v in data["token_to_id"].items()}
        anon = bool(data.get("anonymized", False))
        max_v = int(data.get("max_vocab_size", len(tok_map)))
        computed = compute_vocab_sha256(
            {
                "schema": data.get("schema", VOCAB_SCHEMA),
                "anonymized": anon,
                "max_vocab_size": max_v,
                "token_to_id": tok_map,
            }
        )
        declared = str(data.get("vocab_sha256", computed))
        if declared != computed:
            raise FromScratchGuardError(
                f"SnapshotVocab SHA-256 mismatch ({computed} != {declared})"
            )
        vocab = cls(
            token_to_id=tok_map,
            anonymized=anon,
            max_vocab_size=max_v,
            vocab_sha256=computed,
        )
        if anon:
            assert_anonymized_vocab_clean(vocab.to_dict(), context="SnapshotVocab.from_dict")
        return vocab

    @classmethod
    def build_from_records(
        cls,
        records: Sequence[Mapping[str, Any]],
        *,
        anonymized: bool = False,
        max_vocab_size: int = 16_384,
        min_freq: int = 1,
    ) -> SnapshotVocab:
        """Build deterministic snapshot vocabulary strictly from training-split records."""
        if max_vocab_size < 64:
            raise TeachModelsError(f"max_vocab_size must be >= 64, got {max_vocab_size}")

        token_to_id: dict[str, int] = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            CLS_TOKEN: 2,
            SEP_TOKEN: 3,
            REF_TOKEN: 4,
        }
        # Fixed structural vocabulary entries (deterministic in both standard & anonymized modes)
        structural: list[str] = []
        for nk in ORDERED_NODE_KINDS[1:]:
            structural.append(f"<NODE:{nk}>")
        for et in ORDERED_EDGE_TYPES:
            structural.append(f"<EDGE:{et}>")
        for bi in ORDERED_BINDER_INFOS:
            structural.append(f"<BI:{bi}>")
        for b_idx in range(32):
            structural.append(f"<BVAR:{b_idx}>")
        for p_idx in range(8):
            structural.append(f"<PROJ:{p_idx}>")
        structural.extend(["<NONDEP:0>", "<NONDEP:1>", "<SORT:Prop>", "<SORT:Type 0>", "<SORT:Type 1>"])
        for prim in sorted(DEFAULT_PRIMITIVE_CONSTANTS):
            structural.append(f"const:{prim}")
        if anonymized:
            structural.extend(["const:C_UNK", "lit:L_UNK"])

        for tok in structural:
            if tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)

        # Count document frequency across training split
        doc_freq: Counter[str] = Counter()
        for rec in records:
            seen_doc: set[str] = set()
            graph = rec.get("type_graph") or rec.get("have_goal_type_expr")
            if isinstance(graph, Mapping) and graph.get("nodes"):
                for node in graph["nodes"]:
                    for tok in _extract_node_token_strings(node, anonymized=anonymized):
                        seen_doc.add(tok)
            if not anonymized:
                stmt = _strip_goal_decl_header(str(rec.get("statement", "")))
                for st in tokenize_lean_text(stmt, include_full_idents=False, include_symbols=True):
                    seen_doc.add(f"stmt:{st}")
                for c in rec.get("constants", ()):
                    clean = str(c).strip()
                    if clean:
                        seen_doc.add(f"const:{clean}")
                        for sub in split_identifier_tokens(clean, include_full=False):
                            seen_doc.add(f"sub:{sub}")
            for tok in seen_doc:
                if tok not in token_to_id:
                    doc_freq[tok] += 1

        ranked = sorted(
            ((cnt, tok) for tok, cnt in doc_freq.items() if cnt >= min_freq),
            key=lambda kv: (-kv[0], kv[1]),
        )
        for _cnt, tok in ranked:
            if len(token_to_id) >= max_vocab_size:
                break
            token_to_id[tok] = len(token_to_id)

        vocab_sha = compute_vocab_sha256(
            {
                "schema": VOCAB_SCHEMA,
                "anonymized": anonymized,
                "max_vocab_size": max_vocab_size,
                "token_to_id": token_to_id,
            }
        )
        vocab = cls(
            token_to_id=token_to_id,
            anonymized=anonymized,
            max_vocab_size=max_vocab_size,
            vocab_sha256=vocab_sha,
        )
        if anonymized:
            assert_anonymized_vocab_clean(vocab.to_dict(), context="SnapshotVocab.build_from_records")
        return vocab


# ---------------------------------------------------------------------------
# Pure-Stdlib Graph & Sequence Feature Encoders (Shared by Training & Inference)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EncodedGraph:
    """Pure-Python representation of one `Lean.Expr` DAG ready for `LeanExprTypedGNN`."""

    num_nodes: int
    node_kind_ids: tuple[int, ...]
    token_ids: tuple[tuple[int, ...], ...]  # [N, max_node_subtokens]
    bvar_buckets: tuple[int, ...]
    binder_info_ids: tuple[int, ...]
    depth_buckets: tuple[int, ...]
    in_deg_buckets: tuple[int, ...]
    out_deg_buckets: tuple[int, ...]
    is_root: tuple[int, ...]
    edge_src: tuple[int, ...]  # includes both forward (0..9) and reverse (10..19)
    edge_dst: tuple[int, ...]
    edge_rel: tuple[int, ...]


@dataclass(frozen=True)
class EncodedSequence:
    """Pure-Python linearized token+depth sequence ready for `LeanExprMiniTransformer`."""

    token_ids: tuple[int, ...]
    depth_ids: tuple[int, ...]
    role_ids: tuple[int, ...]  # 0=special, 1=expr_struct, 2=expr_const, 3=stmt_text


def _is_graph_already_anonymized(graph: Mapping[str, Any]) -> bool:
    """Return True if a `type_graph` already has only primitive/opaque `C_xxxxxx`/`L_xxxxxx` tokens."""
    if bool(graph.get("names_hidden", False)):
        return True
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return False
    saw_symbol = False
    for nd in nodes:
        if not isinstance(nd, Mapping):
            return False
        kind = str(nd.get("kind", ""))
        if kind in ("const", "fvar"):
            nm = str(nd.get("name", "")).strip()
            if not nm:
                continue
            if nm in DEFAULT_PRIMITIVE_CONSTANTS:
                continue
            if _ANON_CONST_TOKEN_RE.match(nm):
                saw_symbol = True
                continue
            return False
        if kind == "proj":
            tn = str(nd.get("type_name", "")).strip()
            if not tn or tn in DEFAULT_PRIMITIVE_CONSTANTS:
                continue
            if _ANON_CONST_TOKEN_RE.match(tn):
                saw_symbol = True
                continue
            return False
        if kind == "lit":
            val = str(nd.get("value", "")).strip()
            if _ANON_LIT_TOKEN_RE.match(val):
                saw_symbol = True
                continue
            return False
    return saw_symbol


def _get_record_expr_graph(
    rec: Mapping[str, Any] | PremiseRecord | GoalRecord,
    *,
    anonymized: bool = False,
    const_map: Mapping[str, str] | None = None,
    lit_map: Mapping[str, str] | None = None,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
) -> dict[str, Any]:
    """Extract or synthesize a `Lean.Expr` graph from any theorem, premise, goal, or have-step."""
    if isinstance(rec, PremiseRecord):
        raw_g = rec.expr_graph
        stmt = rec.statement
        consts: Sequence[str] = rec.constants
    elif isinstance(rec, GoalRecord):
        raw_g = rec.expr_graph
        stmt = rec.statement
        consts = rec.constants
    elif isinstance(rec, Mapping):
        if "have_goal_type_expr" in rec:
            raw_g = fuse_have_step_expr_graph(rec, max_nodes=max_nodes)
        else:
            raw_g = rec.get("type_graph") or rec.get("expr_graph")
        stmt = str(rec.get("statement", ""))
        consts = rec.get("constants", ()) or ()
    else:
        raise TeachModelsError(f"Unsupported record type: {type(rec).__name__}")

    if isinstance(raw_g, Mapping) and raw_g.get("nodes"):
        graph = dict(raw_g)
    else:
        graph = build_fallback_expr_graph(stmt, consts, max_nodes=max_nodes)

    if anonymized and not _is_graph_already_anonymized(graph):
        cmap = dict(const_map) if const_map is not None else {}
        lmap = dict(lit_map) if lit_map is not None else {}
        graph = anonymize_expr_graph(
            graph,
            const_map=cmap,
            lit_map=lmap,
            allow_extend=False,
            preserve_primitives=DEFAULT_PRIMITIVE_CONSTANTS,
        )
    return graph


def encode_expr_graph(
    graph: Mapping[str, Any],
    vocab: SnapshotVocab,
    *,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_node_subtokens: int = DEFAULT_MAX_NODE_SUBTOKENS,
) -> EncodedGraph:
    """Convert a `type_graph` into integer tensors for `LeanExprTypedGNN` (with paired reverse edges)."""
    raw_nodes = graph["nodes"][:max_nodes]
    n = len(raw_nodes)
    if n == 0:
        raise TeachModelsError("Cannot encode empty Expr graph")

    adj: list[list[int]] = [[] for _ in range(n)]
    in_deg = [0] * n
    out_deg = [0] * n
    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_rel: list[int] = []

    for edge in graph.get("edges", ()):
        src, dst, etype = int(edge[0]), int(edge[1]), str(edge[2])
        if not (0 <= src < n and 0 <= dst < n):
            continue
        rel_id = EDGE_TYPE_TO_ID.get(etype)
        if rel_id is None:
            continue
        adj[src].append(dst)
        out_deg[src] += 1
        in_deg[dst] += 1
        # Forward edge: src -> dst (rel_id)
        edge_src.append(src)
        edge_dst.append(dst)
        edge_rel.append(rel_id)
        # Paired reverse edge: dst -> src (rel_id + NUM_FORWARD_RELATIONS)
        edge_src.append(dst)
        edge_dst.append(src)
        edge_rel.append(rel_id + NUM_FORWARD_RELATIONS)

    # BFS depths from root=0
    depths = [31] * n
    root = int(graph.get("root", 0))
    if not (0 <= root < n):
        root = 0
    depths[root] = 0
    q = [root]
    head_q = 0
    while head_q < len(q):
        u = q[head_q]
        head_q += 1
        nd = min(31, depths[u] + 1)
        for v in adj[u]:
            if depths[v] > nd:
                depths[v] = nd
                q.append(v)

    node_kind_ids: list[int] = []
    token_ids: list[tuple[int, ...]] = []
    bvar_buckets: list[int] = []
    binder_info_ids: list[int] = []
    is_root_flags: list[int] = []

    for idx, nd in enumerate(raw_nodes):
        kind = str(nd.get("kind", "truncated"))
        node_kind_ids.append(NODE_KIND_TO_ID.get(kind, NODE_KIND_TO_ID["truncated"]))
        t_strs = _extract_node_token_strings(
            nd,
            anonymized=vocab.anonymized,
            max_subtokens=max_node_subtokens,
        )
        t_ids = [vocab.encode_token(t) for t in t_strs[:max_node_subtokens]]
        while len(t_ids) < max_node_subtokens:
            t_ids.append(0)
        token_ids.append(tuple(t_ids))

        if kind == "bvar":
            bvar_buckets.append(min(31, max(0, int(nd.get("idx", 0)))))
        else:
            bvar_buckets.append(32)
        bi = str(nd.get("binder_info", "none"))
        binder_info_ids.append(BINDER_INFO_TO_ID.get(bi, 0))
        is_root_flags.append(1 if idx == root else 0)

    return EncodedGraph(
        num_nodes=n,
        node_kind_ids=tuple(node_kind_ids),
        token_ids=tuple(token_ids),
        bvar_buckets=tuple(bvar_buckets),
        binder_info_ids=tuple(binder_info_ids),
        depth_buckets=tuple(depths),
        in_deg_buckets=tuple(min(15, d) for d in in_deg),
        out_deg_buckets=tuple(min(15, d) for d in out_deg),
        is_root=tuple(is_root_flags),
        edge_src=tuple(edge_src),
        edge_dst=tuple(edge_dst),
        edge_rel=tuple(edge_rel),
    )


def linearize_expr_graph(
    graph: Mapping[str, Any],
    vocab: SnapshotVocab,
    *,
    statement: str = "",
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> EncodedSequence:
    """Deterministically linearize a `Lean.Expr` DAG via preorder DFS for `LeanExprMiniTransformer`.

    In `vocab.anonymized == True` mode, strictly ignores `statement` and uses ONLY the
    anonymized `type_graph` so zero surface identifiers can leak.
    """
    raw_nodes = graph["nodes"]
    n = len(raw_nodes)
    children: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    for edge in graph.get("edges", ()):
        s, d, et = int(edge[0]), int(edge[1]), str(edge[2])
        if 0 <= s < n and 0 <= d < n:
            children[s].append((d, et))
    for u in range(n):
        children[u].sort(key=lambda item: (EDGE_TYPE_TO_ID.get(item[1], 99), item[0]))

    toks: list[int] = [vocab.encode_token(CLS_TOKEN)]
    depths: list[int] = [0]
    roles: list[int] = [0]

    visit_count = [0] * n
    root = int(graph.get("root", 0))
    if not (0 <= root < n):
        root = 0

    # Iterative preorder DFS stack: (node_id, depth, incoming_edge_type_or_empty)
    stack: list[tuple[int, int, str]] = [(root, 0, "")]
    while stack and len(toks) < max_seq_len:
        u, dep, in_edge = stack.pop()
        clamped_dep = min(31, dep)

        if in_edge:
            toks.append(vocab.encode_token(f"<EDGE:{in_edge}>"))
            depths.append(clamped_dep)
            roles.append(1)
            if len(toks) >= max_seq_len:
                break

        if visit_count[u] >= 2:
            toks.append(vocab.encode_token(REF_TOKEN))
            depths.append(clamped_dep)
            roles.append(1)
            continue
        visit_count[u] += 1

        nd = raw_nodes[u]
        kind = str(nd.get("kind", "truncated"))
        toks.append(vocab.encode_token(f"<NODE:{kind}>"))
        depths.append(clamped_dep)
        roles.append(1)
        if len(toks) >= max_seq_len:
            break

        if kind == "bvar":
            bidx = min(31, max(0, int(nd.get("idx", 0))))
            toks.append(vocab.encode_token(f"<BVAR:{bidx}>"))
            depths.append(clamped_dep)
            roles.append(1)
        elif kind == "proj":
            pidx = min(7, max(0, int(nd.get("idx", 0))))
            toks.append(vocab.encode_token(f"<PROJ:{pidx}>"))
            depths.append(clamped_dep)
            roles.append(1)
        elif kind in ("lam", "forallE"):
            bi = str(nd.get("binder_info", "default"))
            toks.append(vocab.encode_token(f"<BI:{bi}>"))
            depths.append(clamped_dep)
            roles.append(1)
        elif kind == "letE":
            nd_flag = 1 if nd.get("non_dep", False) else 0
            toks.append(vocab.encode_token(f"<NONDEP:{nd_flag}>"))
            depths.append(clamped_dep)
            roles.append(1)

        if len(toks) >= max_seq_len:
            break

        for t_str in _extract_node_token_strings(nd, anonymized=vocab.anonymized, max_subtokens=4):
            toks.append(vocab.encode_token(t_str))
            depths.append(clamped_dep)
            roles.append(2)
            if len(toks) >= max_seq_len:
                break

        if len(toks) >= max_seq_len:
            break

        # Push children in reverse so leftmost edge visits first
        for child_id, etype in reversed(children[u]):
            stack.append((child_id, dep + 1, etype))

    # In standard mode ONLY, append stripped statement tokens if room remains
    if not vocab.anonymized and statement and len(toks) + 2 < max_seq_len:
        body = _strip_goal_decl_header(statement)
        stmt_toks = tokenize_lean_text(body, include_full_idents=False, include_symbols=True)
        if stmt_toks:
            toks.append(vocab.encode_token(SEP_TOKEN))
            depths.append(0)
            roles.append(0)
            for st in stmt_toks:
                if len(toks) >= max_seq_len:
                    break
                toks.append(vocab.encode_token(f"stmt:{st}"))
                depths.append(0)
                roles.append(3)

    return EncodedSequence(
        token_ids=tuple(toks[:max_seq_len]),
        depth_ids=tuple(depths[:max_seq_len]),
        role_ids=tuple(roles[:max_seq_len]),
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Hard-Negative Miner (Same-Module Causal + Similar-Name + Baselines)
# ---------------------------------------------------------------------------
class HardNegativeMiner:
    """Mines 3 classes of causal hard negatives for contrastive premise training (Plan §3.2).

    1. Same-module earlier theorems (`cand.decl_index < goal.decl_index` in `goal.module`).
    2. Similar-name distractors (identifier/namespace overlap; disabled in `--anonymized` mode
       where structural opaque-constant overlap is used instead so zero names leak).
    3. High-scoring non-gold distractors from `TwoStepSearchFinder` & `BM25Finder` (or fast
       inverted-index scoring on very large corpora).
    """

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        anonymized: bool = False,
        use_baseline_finders: bool | None = None,
        max_postings_per_token: int = 512,
    ) -> None:
        self.corpus: tuple[PremiseRecord, ...] = tuple(coerce_premise_record(p) for p in corpus)
        self.anonymized: bool = bool(anonymized)
        self.name_to_idx: dict[str, int] = {rec.name: i for i, rec in enumerate(self.corpus)}

        # 1. Same-module index sorted by (decl_index, name)
        mod_map: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, rec in enumerate(self.corpus):
            if rec.module and not _is_forbidden_module(rec.module):
                d_idx = rec.decl_index if rec.decl_index is not None else i
                mod_map[rec.module].append((d_idx, i))
        self._by_module: dict[str, list[tuple[int, int]]] = {
            m: sorted(items) for m, items in mod_map.items()
        }

        # 2. Inverted index over name subtokens (standard mode) or opaque constants (anonymized mode)
        inv: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(self.corpus):
            if _is_forbidden_module(rec.module) or _is_forbidden_module(rec.name):
                continue
            if self.anonymized:
                toks = {c for c in rec.constants if c not in DEFAULT_PRIMITIVE_CONSTANTS}
            else:
                toks = set(split_identifier_tokens(rec.name, include_full=False, drop_stopwords=True))
                if rec.module:
                    toks.update(split_identifier_tokens(rec.module, include_full=False, drop_stopwords=True))
            for t in toks:
                if len(inv[t]) < max_postings_per_token:
                    inv[t].append(i)
        self._name_or_const_inv: dict[str, list[int]] = dict(inv)

        # 3. Baseline finders (`BM25Finder` + `TwoStepSearchFinder`) for distractor mining
        if use_baseline_finders is None:
            use_baseline_finders = len(self.corpus) <= 4000
        self.use_baseline_finders: bool = bool(use_baseline_finders)
        self.bm25_finder: BM25Finder | None = None
        self.two_step_finder: TwoStepSearchFinder | None = None
        if self.use_baseline_finders and self.corpus:
            self.bm25_finder = BM25Finder(self.corpus)
            if not self.anonymized:
                self.two_step_finder = TwoStepSearchFinder(self.corpus)

        # Fast statement/constant inverted index fallback for huge (>4k) corpora
        const_inv: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(self.corpus):
            if _is_forbidden_module(rec.module) or _is_forbidden_module(rec.name):
                continue
            for c in rec.constants:
                if c not in DEFAULT_PRIMITIVE_CONSTANTS and len(const_inv[c]) < max_postings_per_token:
                    const_inv[c].append(i)
        self._const_inv: dict[str, list[int]] = dict(const_inv)

    def _is_valid_negative(
        self,
        cand_idx: int,
        goal_name: str,
        goal_module: str,
        goal_decl_index: int | None,
        gold_set: frozenset[str],
    ) -> bool:
        cand = self.corpus[cand_idx]
        if cand.name in gold_set or cand.name == goal_name:
            return False
        if _is_forbidden_module(cand.module) or _is_forbidden_module(cand.name):
            return False
        if (
            goal_module
            and cand.module == goal_module
            and goal_decl_index is not None
            and cand.decl_index is not None
            and cand.decl_index >= goal_decl_index
        ):
            return False
        return True

    def mine_for_goal(
        self,
        goal_rec: Mapping[str, Any] | GoalRecord,
        *,
        gold_premises: Iterable[str],
        num_negatives: int = 8,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Mine up to `num_negatives` hard negatives with per-source provenance breakdown."""
        if num_negatives <= 0 or not self.corpus:
            return {
                "negatives": [],
                "same_module": [],
                "similar_name": [],
                "baseline_distractors": [],
            }
        gold_set = frozenset(str(x).strip() for x in gold_premises if str(x).strip())
        if isinstance(goal_rec, GoalRecord):
            g_name = goal_rec.full_name or goal_rec.theorem_name or goal_rec.goal_id
            g_mod = goal_rec.source_module
            g_didx = goal_rec.decl_index
            g_consts = goal_rec.constants
            g_obj = goal_rec
        else:
            g_name = str(goal_rec.get("name") or goal_rec.get("parent_theorem") or goal_rec.get("goal_id") or "")
            g_mod = str(goal_rec.get("module") or goal_rec.get("source_module") or "")
            raw_didx = goal_rec.get("decl_index", goal_rec.get("parent_decl_index"))
            g_didx = int(raw_didx) if isinstance(raw_didx, int) and not isinstance(raw_didx, bool) else None
            g_consts = tuple(str(c) for c in (goal_rec.get("constants") or ()))
            g_obj = coerce_goal_record(goal_rec)

        same_mod_negs: list[int] = []
        similar_name_negs: list[int] = []
        baseline_negs: list[int] = []
        chosen: set[int] = set()

        quota_mod = max(1, num_negatives // 3)
        quota_name = max(1, num_negatives // 3)
        quota_base = max(1, num_negatives - quota_mod - quota_name)

        # 1. Same-module earlier theorems (causal decl_index < goal.decl_index)
        if not self.anonymized and g_mod and g_mod in self._by_module:
            earlier: list[int] = []
            for d_idx, c_idx in self._by_module[g_mod]:
                if g_didx is not None and d_idx >= g_didx:
                    break
                if self._is_valid_negative(c_idx, g_name, g_mod, g_didx, gold_set):
                    earlier.append(c_idx)
            # Prefer nearest preceding lemmas in the same module
            for c_idx in reversed(earlier):
                if len(same_mod_negs) >= quota_mod:
                    break
                same_mod_negs.append(c_idx)
                chosen.add(c_idx)

        # 2. Similar-name (standard) or structural constant-overlap (anonymized) distractors
        overlap_counts: Counter[int] = Counter()
        if self.anonymized:
            query_toks = {c for c in g_consts if c not in DEFAULT_PRIMITIVE_CONSTANTS}
        else:
            query_toks = set(split_identifier_tokens(g_name, include_full=False, drop_stopwords=True))
            for c in g_consts[:16]:
                query_toks.update(split_identifier_tokens(c, include_full=False, drop_stopwords=True))
        for t in query_toks:
            for c_idx in self._name_or_const_inv.get(t, ()):
                if c_idx not in chosen:
                    overlap_counts[c_idx] += 1
        for c_idx, _cnt in overlap_counts.most_common(quota_name * 4 + 8):
            if len(similar_name_negs) >= quota_name:
                break
            if self._is_valid_negative(c_idx, g_name, g_mod, g_didx, gold_set):
                similar_name_negs.append(c_idx)
                chosen.add(c_idx)

        # 3. High-scoring non-gold distractors from TwoStepSearchFinder + BM25Finder (or const-overlap)
        distractor_names: list[str] = []
        if self.two_step_finder is not None:
            try:
                for cname, _sc in self.two_step_finder.rank(g_obj, k=quota_base * 3 + 4):
                    distractor_names.append(cname)
            except Exception:  # noqa: BLE001
                pass
        if self.bm25_finder is not None:
            for cname, _sc in self.bm25_finder.rank(g_obj, k=quota_base * 3 + 4):
                distractor_names.append(cname)
        if not distractor_names:
            c_counts: Counter[int] = Counter()
            for c in g_consts:
                for c_idx in self._const_inv.get(c, ()):
                    if c_idx not in chosen:
                        c_counts[c_idx] += 1
            for c_idx, _cnt in c_counts.most_common(quota_base * 4 + 8):
                distractor_names.append(self.corpus[c_idx].name)

        for cname in distractor_names:
            if len(baseline_negs) >= quota_base:
                break
            c_idx = self.name_to_idx.get(cname)
            if c_idx is None or c_idx in chosen:
                continue
            if self._is_valid_negative(c_idx, g_name, g_mod, g_didx, gold_set):
                baseline_negs.append(c_idx)
                chosen.add(c_idx)

        combined = same_mod_negs + similar_name_negs + baseline_negs

        # Fill any remaining slots with deterministic/random valid corpus negatives
        if len(combined) < num_negatives:
            r = rng or random.Random(20270101)
            n_c = len(self.corpus)
            attempts = 0
            max_attempts = min(n_c * 3, num_negatives * 12 + 32)
            while len(combined) < num_negatives and attempts < max_attempts:
                attempts += 1
                c_idx = r.randrange(n_c)
                if c_idx in chosen:
                    continue
                if self._is_valid_negative(c_idx, g_name, g_mod, g_didx, gold_set):
                    combined.append(c_idx)
                    chosen.add(c_idx)

        return {
            "negatives": combined[:num_negatives],
            "same_module": same_mod_negs,
            "similar_name": similar_name_negs,
            "baseline_distractors": baseline_negs,
        }


# ---------------------------------------------------------------------------
# Model Config Dataclasses (Pure-Stdlib)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GNNConfig:
    vocab_size: int
    emb_dim: int = 128
    d_model: int = 192
    num_layers: int = 4
    num_bases: int = 6
    num_relations: int = NUM_RELATIONS
    dropout: float = 0.1
    max_nodes: int = DEFAULT_MAX_EXPR_NODES
    max_node_subtokens: int = DEFAULT_MAX_NODE_SUBTOKENS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    emb_dim: int = 128
    d_model: int = 192
    num_layers: int = 5
    n_heads: int = 4
    d_ff: int = 576
    dropout: float = 0.1
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Lazily Constructed PyTorch Architectures (ZERO BatchNorm, <= 10M Params)
# ---------------------------------------------------------------------------
def _build_gnn_class(torch: Any) -> type:
    nn = torch.nn
    F = torch.nn.functional

    class TypedEdgeGraphLayer(nn.Module):
        """Basis-decomposed R-DGCN layer with typed-edge attention and LayerNorm (ZERO BatchNorm)."""

        def __init__(
            self,
            d_model: int,
            num_relations: int,
            num_bases: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.num_relations = num_relations
            self.num_bases = num_bases
            attn_dim = max(32, d_model // 4)
            self.attn_dim = attn_dim

            self.norm1 = nn.LayerNorm(d_model)
            self.bases = nn.Parameter(torch.empty(num_bases, d_model, d_model))
            self.rel_coeff = nn.Parameter(torch.empty(num_relations, num_bases))
            self.rel_bias = nn.Parameter(torch.zeros(num_relations, d_model))

            self.attn_q = nn.Linear(d_model, attn_dim, bias=False)
            self.attn_k = nn.Linear(d_model, attn_dim, bias=False)
            self.rel_attn_bias = nn.Parameter(torch.zeros(num_relations))

            self.self_proj = nn.Linear(d_model, d_model)
            self.drop = nn.Dropout(dropout)

            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
            )

            nn.init.xavier_uniform_(self.bases)
            nn.init.normal_(self.rel_coeff, mean=0.0, std=1.0 / math.sqrt(num_bases))

        def forward(
            self,
            h: Any,
            edge_src: Any,
            edge_dst: Any,
            edge_rel: Any,
        ) -> Any:
            x = self.norm1(h)
            num_nodes = x.size(0)
            if edge_src.numel() > 0:
                # Typed-edge attention weights normalized strictly per destination node
                q = self.attn_q(x)[edge_dst]
                k = self.attn_k(x)[edge_src]
                logits = (q * k).sum(dim=-1) / math.sqrt(float(self.attn_dim))
                logits = F.leaky_relu(logits + self.rel_attn_bias[edge_rel], negative_slope=0.2)

                # Numerically stable per-destination softmax (zero cross-graph coupling)
                max_per_dst = torch.full(
                    (num_nodes,),
                    -1e9,
                    dtype=logits.dtype,
                    device=logits.device,
                )
                max_per_dst.scatter_reduce_(0, edge_dst, logits, reduce="amax", include_self=False)
                exp_w = torch.exp((logits - max_per_dst[edge_dst]).clamp(min=-30.0, max=0.0))
                denom = torch.zeros((num_nodes,), dtype=exp_w.dtype, device=exp_w.device)
                denom.index_add_(0, edge_dst, exp_w)
                alpha = exp_w / denom[edge_dst].clamp(min=1e-9)

                # Basis-decomposed message passing accumulated in O(E * d) peak memory
                agg = torch.zeros_like(x)
                coeffs = self.rel_coeff[edge_rel]  # [E, num_bases]
                for b_idx in range(self.num_bases):
                    x_b = x @ self.bases[b_idx]  # [N, d]
                    w_b = (alpha * coeffs[:, b_idx]).unsqueeze(-1)
                    agg.index_add_(0, edge_dst, w_b * x_b[edge_src])
                agg.index_add_(0, edge_dst, alpha.unsqueeze(-1) * self.rel_bias[edge_rel])
            else:
                agg = torch.zeros_like(x)

            h = h + self.drop(self.self_proj(x) + agg)
            h = h + self.drop(self.ffn(self.norm2(h)))
            return h

    class LeanExprTypedGNN(nn.Module):
        """From-scratch typed-edge R-DGCN dual-encoder over `Lean.Expr` DAGs (`<= 10M` weights)."""

        arch: str = "gnn"

        def __init__(self, config: GNNConfig) -> None:
            super().__init__()
            self.config = config
            d = config.d_model

            self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=0)
            self.tok_proj = nn.Linear(config.emb_dim, d)

            self.kind_emb = nn.Embedding(len(ORDERED_NODE_KINDS), d)
            self.bvar_emb = nn.Embedding(33, d)
            self.bi_emb = nn.Embedding(len(ORDERED_BINDER_INFOS), d)
            self.depth_emb = nn.Embedding(32, d)
            self.in_deg_emb = nn.Embedding(16, d)
            self.out_deg_emb = nn.Embedding(16, d)
            self.root_emb = nn.Embedding(2, d)
            self.in_norm = nn.LayerNorm(d)
            self.in_drop = nn.Dropout(config.dropout)

            self.layers = nn.ModuleList(
                [
                    TypedEdgeGraphLayer(
                        d_model=d,
                        num_relations=config.num_relations,
                        num_bases=config.num_bases,
                        dropout=config.dropout,
                    )
                    for _ in range(config.num_layers)
                ]
            )
            self.out_norm = nn.LayerNorm(d)

            self.pool_attn = nn.Sequential(
                nn.Linear(d, max(32, d // 4)),
                nn.Tanh(),
                nn.Linear(max(32, d // 4), 1),
            )
            self.pool_fuse = nn.Sequential(
                nn.Linear(d * 4, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.goal_head = nn.Linear(d, d)
            self.premise_head = nn.Linear(d, d)
            self.log_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

        def encode_backbone(self, batch: Mapping[str, Any]) -> Any:
            tok_ids = batch["token_ids"]  # [N, S]
            tok_mask = (tok_ids != 0).to(dtype=torch.float32)
            tok_vecs = self.tok_emb(tok_ids) * tok_mask.unsqueeze(-1)
            tok_denom = tok_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            tok_mean = self.tok_proj(tok_vecs.sum(dim=-2) / tok_denom)

            h = (
                tok_mean
                + self.kind_emb(batch["node_kind_ids"])
                + self.bvar_emb(batch["bvar_buckets"])
                + self.bi_emb(batch["binder_info_ids"])
                + self.depth_emb(batch["depth_buckets"])
                + self.in_deg_emb(batch["in_deg_buckets"])
                + self.out_deg_emb(batch["out_deg_buckets"])
                + self.root_emb(batch["is_root"])
            )
            h = self.in_drop(self.in_norm(h))

            edge_src = batch["edge_src"]
            edge_dst = batch["edge_dst"]
            edge_rel = batch["edge_rel"]
            for layer in self.layers:
                h = layer(h, edge_src, edge_dst, edge_rel)
            h = self.out_norm(h)

            graph_ids = batch["graph_ids"]  # [N]
            root_indices = batch["root_indices"]  # [B]
            num_graphs = int(root_indices.size(0))
            d = h.size(-1)

            # 1. Root pooling
            h_root = h[root_indices]

            # 2. Per-graph masked attention pooling (zero cross-graph coupling)
            attn_logits = self.pool_attn(h).squeeze(-1)
            g_max = torch.full((num_graphs,), -1e9, dtype=attn_logits.dtype, device=attn_logits.device)
            g_max.scatter_reduce_(0, graph_ids, attn_logits, reduce="amax", include_self=False)
            exp_a = torch.exp((attn_logits - g_max[graph_ids]).clamp(min=-30.0, max=0.0))
            g_sum = torch.zeros((num_graphs,), dtype=exp_a.dtype, device=exp_a.device)
            g_sum.index_add_(0, graph_ids, exp_a)
            weights = exp_a / g_sum[graph_ids].clamp(min=1e-9)
            h_attn = torch.zeros((num_graphs, d), dtype=h.dtype, device=h.device)
            h_attn.index_add_(0, graph_ids, weights.unsqueeze(-1) * h)

            # 3. Per-graph mean pooling
            counts = torch.zeros((num_graphs,), dtype=h.dtype, device=h.device)
            counts.index_add_(0, graph_ids, torch.ones_like(graph_ids, dtype=h.dtype))
            h_mean = torch.zeros((num_graphs, d), dtype=h.dtype, device=h.device)
            h_mean.index_add_(0, graph_ids, h)
            h_mean = h_mean / counts.clamp(min=1.0).unsqueeze(-1)

            # 4. Per-graph max pooling
            h_max = torch.full((num_graphs, d), -1e9, dtype=h.dtype, device=h.device)
            h_max.scatter_reduce_(
                0,
                graph_ids.unsqueeze(-1).expand(-1, d),
                h,
                reduce="amax",
                include_self=False,
            )

            fused = self.pool_fuse(torch.cat([h_root, h_attn, h_mean, h_max], dim=-1))
            return fused

        def encode_goal(self, batch: Mapping[str, Any]) -> Any:
            z = self.goal_head(self.encode_backbone(batch))
            return F.normalize(z, p=2, dim=-1, eps=1e-8)

        def encode_premise(self, batch: Mapping[str, Any]) -> Any:
            z = self.premise_head(self.encode_backbone(batch))
            return F.normalize(z, p=2, dim=-1, eps=1e-8)

        def logit_scale(self) -> Any:
            return self.log_scale.clamp(min=0.0, max=math.log(50.0)).exp()

    return LeanExprTypedGNN


def _build_transformer_class(torch: Any) -> type:
    nn = torch.nn
    F = torch.nn.functional

    class RMSNorm(nn.Module):
        """Zero-BatchNorm RMS normalization."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: Any) -> Any:
            norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return x * norm * self.weight

    def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
        # x: [B, H, T, D], cos/sin: [1, 1, T, D//2]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)

    class RoPETransformerBlock(nn.Module):
        """Pre-LN Transformer block with Rotary Position Embeddings (ZERO BatchNorm)."""

        def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
            super().__init__()
            if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
                raise TeachModelsError(
                    f"d_model={d_model} must be divisible by n_heads={n_heads} with even head_dim"
                )
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads

            self.norm1 = RMSNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.attn_drop = nn.Dropout(dropout)
            self.resid_drop = nn.Dropout(dropout)

            self.norm2 = RMSNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            )

        def forward(self, x: Any, pad_mask: Any, cos: Any, sin: Any) -> Any:
            # pad_mask: [B, T] boolean, True for valid tokens
            b, t, d = x.shape
            xn = self.norm1(x)
            qkv = self.qkv(xn).view(b, t, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
            key_mask = pad_mask[:, None, None, :]  # [B, 1, 1, T]
            scores = scores.masked_fill(~key_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)

            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.resid_drop(self.out_proj(out))
            x = x + self.resid_drop(self.ffn(self.norm2(x)))
            return x

    class LeanExprMiniTransformer(nn.Module):
        """From-scratch Pre-LN RoPE Transformer dual-encoder (`<= 10M` weights, ZERO BatchNorm)."""

        arch: str = "transformer"

        def __init__(self, config: TransformerConfig) -> None:
            super().__init__()
            self.config = config
            d = config.d_model
            self.head_dim = d // config.n_heads

            self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=0)
            self.tok_proj = nn.Linear(config.emb_dim, d)
            self.depth_emb = nn.Embedding(32, d)
            self.role_emb = nn.Embedding(4, d)
            self.in_norm = RMSNorm(d)
            self.in_drop = nn.Dropout(config.dropout)

            self.blocks = nn.ModuleList(
                [
                    RoPETransformerBlock(
                        d_model=d,
                        n_heads=config.n_heads,
                        d_ff=config.d_ff,
                        dropout=config.dropout,
                    )
                    for _ in range(config.num_layers)
                ]
            )
            self.out_norm = RMSNorm(d)

            self.pool_attn = nn.Sequential(
                nn.Linear(d, max(32, d // 4)),
                nn.Tanh(),
                nn.Linear(max(32, d // 4), 1),
            )
            self.pool_fuse = nn.Sequential(
                nn.Linear(d * 3, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.goal_head = nn.Linear(d, d)
            self.premise_head = nn.Linear(d, d)
            self.log_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

            # Precompute RoPE frequencies as non-parameter buffers
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
            )
            self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        def _rope_cos_sin(self, seq_len: int, device: Any, dtype: Any) -> tuple[Any, Any]:
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, self.rope_inv_freq.to(device=device))
            cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
            sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
            return cos, sin

        def encode_backbone(self, batch: Mapping[str, Any]) -> Any:
            tok_ids = batch["token_ids"]  # [B, T]
            pad_mask = batch["attention_mask"]  # [B, T] bool
            x = (
                self.tok_proj(self.tok_emb(tok_ids))
                + self.depth_emb(batch["depth_ids"])
                + self.role_emb(batch["role_ids"])
            )
            x = self.in_drop(self.in_norm(x))
            cos, sin = self._rope_cos_sin(tok_ids.size(1), x.device, x.dtype)

            for blk in self.blocks:
                x = blk(x, pad_mask, cos, sin)
            x = self.out_norm(x)

            # 1. CLS token (position 0)
            h_cls = x[:, 0, :]

            # 2. Masked attention pooling
            logits = self.pool_attn(x).squeeze(-1).masked_fill(~pad_mask, -1e9)
            weights = torch.softmax(logits, dim=-1)
            h_attn = (weights.unsqueeze(-1) * x).sum(dim=1)

            # 3. Masked mean pooling
            mask_f = pad_mask.to(dtype=x.dtype).unsqueeze(-1)
            h_mean = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

            fused = self.pool_fuse(torch.cat([h_cls, h_attn, h_mean], dim=-1))
            return fused

        def encode_goal(self, batch: Mapping[str, Any]) -> Any:
            z = self.goal_head(self.encode_backbone(batch))
            return F.normalize(z, p=2, dim=-1, eps=1e-8)

        def encode_premise(self, batch: Mapping[str, Any]) -> Any:
            z = self.premise_head(self.encode_backbone(batch))
            return F.normalize(z, p=2, dim=-1, eps=1e-8)

        def logit_scale(self) -> Any:
            return self.log_scale.clamp(min=0.0, max=math.log(50.0)).exp()

    return LeanExprMiniTransformer


def build_model(
    arch: str,
    config: GNNConfig | TransformerConfig | Mapping[str, Any],
) -> Any:
    """Instantiate `LeanExprTypedGNN` or `LeanExprMiniTransformer` strictly from random init."""
    torch = _require_torch()
    arch_norm = str(arch).strip().lower()
    if arch_norm == "gnn":
        cfg = config if isinstance(config, GNNConfig) else GNNConfig(**dict(config))
        cls = _build_gnn_class(torch)
        return cls(cfg)
    if arch_norm == "transformer":
        cfg = config if isinstance(config, TransformerConfig) else TransformerConfig(**dict(config))
        cls = _build_transformer_class(torch)
        return cls(cfg)
    raise TeachModelsError(f"Unsupported arch={arch!r}; expected one of {SUPPORTED_ARCHS}")


# ---------------------------------------------------------------------------
# Collation Helpers (Disjoint Supergraph for GNN, Padded Sequences for Transformer)
# ---------------------------------------------------------------------------
def collate_encoded_graphs(graphs: Sequence[EncodedGraph], device: Any) -> dict[str, Any]:
    """Collate `EncodedGraph`s into a disjoint supergraph tensor batch (zero cross-graph edges)."""
    torch = _require_torch()
    node_kinds: list[int] = []
    tok_ids: list[tuple[int, ...]] = []
    bvars: list[int] = []
    bis: list[int] = []
    depths: list[int] = []
    in_degs: list[int] = []
    out_degs: list[int] = []
    is_roots: list[int] = []
    graph_ids: list[int] = []
    root_indices: list[int] = []
    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_rel: list[int] = []

    offset = 0
    for g_idx, g in enumerate(graphs):
        n = g.num_nodes
        node_kinds.extend(g.node_kind_ids)
        tok_ids.extend(g.token_ids)
        bvars.extend(g.bvar_buckets)
        bis.extend(g.binder_info_ids)
        depths.extend(g.depth_buckets)
        in_degs.extend(g.in_deg_buckets)
        out_degs.extend(g.out_deg_buckets)
        is_roots.extend(g.is_root)
        graph_ids.extend([g_idx] * n)
        root_pos = 0
        for local_i, flag in enumerate(g.is_root):
            if flag:
                root_pos = local_i
                break
        root_indices.append(offset + root_pos)
        for s, d, r in zip(g.edge_src, g.edge_dst, g.edge_rel):
            edge_src.append(offset + s)
            edge_dst.append(offset + d)
            edge_rel.append(r)
        offset += n

    return {
        "node_kind_ids": torch.tensor(node_kinds, dtype=torch.long, device=device),
        "token_ids": torch.tensor(tok_ids, dtype=torch.long, device=device),
        "bvar_buckets": torch.tensor(bvars, dtype=torch.long, device=device),
        "binder_info_ids": torch.tensor(bis, dtype=torch.long, device=device),
        "depth_buckets": torch.tensor(depths, dtype=torch.long, device=device),
        "in_deg_buckets": torch.tensor(in_degs, dtype=torch.long, device=device),
        "out_deg_buckets": torch.tensor(out_degs, dtype=torch.long, device=device),
        "is_root": torch.tensor(is_roots, dtype=torch.long, device=device),
        "graph_ids": torch.tensor(graph_ids, dtype=torch.long, device=device),
        "root_indices": torch.tensor(root_indices, dtype=torch.long, device=device),
        "edge_src": torch.tensor(edge_src, dtype=torch.long, device=device),
        "edge_dst": torch.tensor(edge_dst, dtype=torch.long, device=device),
        "edge_rel": torch.tensor(edge_rel, dtype=torch.long, device=device),
    }


def collate_encoded_sequences(seqs: Sequence[EncodedSequence], device: Any) -> dict[str, Any]:
    """Collate `EncodedSequence`s into masked padded tensors for `LeanExprMiniTransformer`."""
    torch = _require_torch()
    max_len = max(len(s.token_ids) for s in seqs)
    tok_rows: list[list[int]] = []
    dep_rows: list[list[int]] = []
    role_rows: list[list[int]] = []
    mask_rows: list[list[bool]] = []

    for s in seqs:
        ln = len(s.token_ids)
        pad = max_len - ln
        tok_rows.append(list(s.token_ids) + [0] * pad)
        dep_rows.append(list(s.depth_ids) + [0] * pad)
        role_rows.append(list(s.role_ids) + [0] * pad)
        mask_rows.append([True] * ln + [False] * pad)

    return {
        "token_ids": torch.tensor(tok_rows, dtype=torch.long, device=device),
        "depth_ids": torch.tensor(dep_rows, dtype=torch.long, device=device),
        "role_ids": torch.tensor(role_rows, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.bool, device=device),
    }


def encode_record_for_arch(
    arch: str,
    rec: Mapping[str, Any] | PremiseRecord | GoalRecord,
    vocab: SnapshotVocab,
    *,
    config: GNNConfig | TransformerConfig | Mapping[str, Any],
    const_map: Mapping[str, str] | None = None,
    lit_map: Mapping[str, str] | None = None,
) -> EncodedGraph | EncodedSequence:
    """Encode any record into the exact input structure required by `arch`."""
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    max_nodes = int(cfg_dict.get("max_nodes", DEFAULT_MAX_EXPR_NODES))
    graph = _get_record_expr_graph(
        rec,
        anonymized=vocab.anonymized,
        const_map=const_map,
        lit_map=lit_map,
        max_nodes=max_nodes,
    )
    if arch == "gnn":
        return encode_expr_graph(
            graph,
            vocab,
            max_nodes=max_nodes,
            max_node_subtokens=int(cfg_dict.get("max_node_subtokens", DEFAULT_MAX_NODE_SUBTOKENS)),
        )
    if arch == "transformer":
        stmt = ""
        if not vocab.anonymized:
            if isinstance(rec, (PremiseRecord, GoalRecord)):
                stmt = rec.statement
            elif isinstance(rec, Mapping):
                stmt = str(rec.get("statement", ""))
        return linearize_expr_graph(
            graph,
            vocab,
            statement=stmt,
            max_seq_len=int(cfg_dict.get("max_seq_len", DEFAULT_MAX_SEQ_LEN)),
        )
    raise TeachModelsError(f"Unsupported arch={arch!r}")


def collate_for_arch(arch: str, items: Sequence[Any], device: Any) -> dict[str, Any]:
    if arch == "gnn":
        return collate_encoded_graphs(items, device)
    if arch == "transformer":
        return collate_encoded_sequences(items, device)
    raise TeachModelsError(f"Unsupported arch={arch!r}")


# ---------------------------------------------------------------------------
# Multi-Positive Contrastive + Hard-Negative BCE Loss
# ---------------------------------------------------------------------------
def multi_positive_contrastive_loss(
    goal_embs: Any,
    cand_embs: Any,
    pos_mask: Any,
    valid_neg_mask: Any,
    logit_scale: Any,
    *,
    bce_weight: float = 0.25,
) -> Any:
    """Multi-positive InfoNCE with false-negative masking + calibrated hard-negative BCE.

    Args:
      goal_embs: `[B, d]` L2-normalized goal embeddings.
      cand_embs: `[C, d]` L2-normalized candidate premise embeddings (in-batch + mined hard negs).
      pos_mask: `[B, C]` bool tensor marking ALL gold premises of goal `i` in the batch pool.
      valid_neg_mask: `[B, C]` bool tensor marking true negatives (excludes all golds of goal `i`).
      logit_scale: scalar positive temperature multiplier.
    """
    torch = _require_torch()
    F = torch.nn.functional

    logits = logit_scale * torch.matmul(goal_embs, cand_embs.transpose(0, 1))  # [B, C]
    neg_logits = logits.masked_fill(~valid_neg_mask, -1e9)
    # Log-sum-exp over all valid negatives for each row: [B, 1]
    has_neg = valid_neg_mask.any(dim=-1, keepdim=True)
    neg_lse = torch.where(
        has_neg,
        torch.logsumexp(neg_logits, dim=-1, keepdim=True),
        torch.full((logits.size(0), 1), -1e9, dtype=logits.dtype, device=logits.device),
    )

    # For each positive (i, j): -log( exp(s_ij) / (exp(s_ij) + sum_{k in Neg(i)} exp(s_ik)) )
    # = softplus(neg_lse_i - s_ij)
    pair_nce = F.softplus(neg_lse - logits)
    pos_f = pos_mask.to(dtype=logits.dtype)
    pos_counts = pos_f.sum(dim=-1).clamp(min=1.0)
    nce_loss = ((pair_nce * pos_f).sum(dim=-1) / pos_counts).mean()

    if bce_weight <= 0.0:
        return nce_loss

    # Calibrated BCE on positives + hardest valid negatives (helps AbstentionGate score separation)
    # Center cosine margin at 0.35 so positives push toward >0.5 and negatives push toward <0.1
    margin_logits = (logits - logit_scale * 0.35).clamp(min=-30.0, max=30.0)
    pos_bce = (F.softplus(-margin_logits) * pos_f).sum(dim=-1) / pos_counts
    neg_f = valid_neg_mask.to(dtype=logits.dtype)
    # Weight harder negatives higher via detached softmax attention over negatives
    hard_w = torch.softmax(neg_logits.detach(), dim=-1) * neg_f
    hard_w = hard_w / hard_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    neg_bce = (F.softplus(margin_logits) * hard_w).sum(dim=-1)
    bce_loss = 0.5 * (pos_bce + neg_bce).mean()

    return (1.0 - bce_weight) * nce_loss + bce_weight * bce_loss


# ---------------------------------------------------------------------------
# Single-Query vs Batched-Query Invariance Verification (< 1e-5)
# ---------------------------------------------------------------------------
def verify_single_vs_batch_invariance(
    model: Any,
    encoded_items: Sequence[EncodedGraph | EncodedSequence],
    *,
    device: Any,
    tol: float = DEFAULT_SINGLE_VS_BATCH_TOL,
) -> dict[str, Any]:
    """Verify single-query inference equals batched-query inference to `< tol` (`1e-5`)."""
    torch = _require_torch()
    if len(encoded_items) < 2:
        raise TeachModelsError("verify_single_vs_batch_invariance requires at least 2 items")

    arch = str(getattr(model, "arch", ""))
    was_training = bool(model.training)
    prev_tf32_mm = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
    prev_tf32_cudnn = getattr(torch.backends.cudnn, "allow_tf32", False)
    try:
        model.eval()
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            batch_in = collate_for_arch(arch, encoded_items, device)
            g_batched = model.encode_goal(batch_in).cpu()
            p_batched = model.encode_premise(batch_in).cpu()

            g_singles = []
            p_singles = []
            for item in encoded_items:
                one_in = collate_for_arch(arch, [item], device)
                g_singles.append(model.encode_goal(one_in).cpu())
                p_singles.append(model.encode_premise(one_in).cpu())
            g_cat = torch.cat(g_singles, dim=0)
            p_cat = torch.cat(p_singles, dim=0)

            goal_max_diff = float((g_batched - g_cat).abs().max().item())
            prem_max_diff = float((p_batched - p_cat).abs().max().item())
            max_diff = max(goal_max_diff, prem_max_diff)
    finally:
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if was_training:
            model.train()

    ok = math.isfinite(max_diff) and max_diff < float(tol)
    if not ok:
        raise FromScratchGuardError(
            f"Single-vs-batch invariance FAILED for arch={arch}: max_diff={max_diff:.3e} >= tol={tol:.3e}"
        )
    return {
        "ok": True,
        "arch": arch,
        "n_items": len(encoded_items),
        "goal_max_diff": goal_max_diff,
        "premise_max_diff": prem_max_diff,
        "max_diff": max_diff,
        "tol": float(tol),
    }


# ---------------------------------------------------------------------------
# Checkpoint Save / Load (Compact <= 35 MB, Atomic Writes, Guarded)
# ---------------------------------------------------------------------------
def _pack_optimizer_state(opt_state: dict[str, Any], *, compress_moments_bf16: bool = True) -> dict[str, Any]:
    """Pack AdamW optimizer state, optionally storing momentum tensors in bfloat16 (half size, full exponent)."""
    torch = _require_torch()
    if not compress_moments_bf16:
        return opt_state
    packed_state: dict[Any, dict[str, Any]] = {}
    for pid, st in opt_state.get("state", {}).items():
        new_st: dict[str, Any] = {}
        for k, v in st.items():
            if (
                k in ("exp_avg", "exp_avg_sq")
                and isinstance(v, torch.Tensor)
                and v.is_floating_point()
            ):
                new_st[k] = v.detach().to(device="cpu", dtype=torch.bfloat16)
            elif isinstance(v, torch.Tensor):
                new_st[k] = v.detach().cpu()
            else:
                new_st[k] = v
        packed_state[pid] = new_st
    return {
        "state": packed_state,
        "param_groups": opt_state.get("param_groups", []),
        "_moments_bf16": True,
    }


def _unpack_optimizer_state(opt_state: dict[str, Any], device: Any) -> dict[str, Any]:
    """Restore packed optimizer state back to float32 on `device`."""
    torch = _require_torch()
    unpacked: dict[Any, dict[str, Any]] = {}
    for pid, st in opt_state.get("state", {}).items():
        new_st: dict[str, Any] = {}
        for k, v in st.items():
            if (
                k in ("exp_avg", "exp_avg_sq")
                and isinstance(v, torch.Tensor)
                and v.is_floating_point()
            ):
                new_st[k] = v.to(device=device, dtype=torch.float32)
            elif isinstance(v, torch.Tensor):
                new_st[k] = v.to(device=device)
            else:
                new_st[k] = v
        unpacked[pid] = new_st
    return {
        "state": unpacked,
        "param_groups": opt_state.get("param_groups", []),
    }


def _atomic_write_text(out_path: Path, content: str) -> int:
    """Write UTF-8 text to a `.tmp` sibling, fsync, and atomically `os.replace` into place."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    data = content.encode("utf-8")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(out_path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return len(data)


def _atomic_torch_save(payload: dict[str, Any], out_path: Path) -> int:
    """Save a PyTorch checkpoint to a `.tmp` sibling, fsync, and atomically `os.replace` into place."""
    torch = _require_torch()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with tmp_path.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(out_path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return int(out_path.stat().st_size)


def build_checkpoint_metadata(
    *,
    arch: str,
    model: Any,
    vocab: SnapshotVocab,
    config: GNNConfig | TransformerConfig,
    snapshot_commit: str = SNAPSHOT_COMMIT,
    generation: str = "G1",
    seed: int = 20270101,
    global_step: int = 0,
    epoch: int = 0,
    best_val_recall10: float = 0.0,
    init_checkpoint_sha256: str = "",
) -> dict[str, Any]:
    """Construct canonical, zero-PII checkpoint metadata passing Plan M5 guards."""
    param_count = count_model_trainable_params(model)
    bn_count = count_batchnorm_layers(model)
    meta: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "arch": str(arch).strip().lower(),
        "param_count": param_count,
        "max_params": MAX_PARAMS,
        "pretrained": False,
        "weight_origin": FROM_SCRATCH_WEIGHT_ORIGIN,
        "vocab_sha256": vocab.vocab_sha256,
        "vocab_size": vocab.size,
        "corpus_snapshot_commit": snapshot_commit,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "is_prover_model": IS_PROVER_MODEL,
        "role": MODEL_ROLE,
        "anonymized": bool(vocab.anonymized),
        "generation": str(generation),
        "seed": int(seed),
        "batchnorm_layer_count": bn_count,
        "global_step": int(global_step),
        "epoch": int(epoch),
        "best_val_recall10": round(float(best_val_recall10), 6),
        "config": config.to_dict(),
    }
    if init_checkpoint_sha256:
        meta["init_checkpoint_sha256"] = str(init_checkpoint_sha256)
    return meta


def save_checkpoint(
    out_path: Path,
    *,
    arch: str,
    model: Any,
    vocab: SnapshotVocab,
    config: GNNConfig | TransformerConfig,
    metadata: Mapping[str, Any],
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    anon_const_map: Mapping[str, str] | None = None,
    anon_lit_map: Mapping[str, str] | None = None,
    rng_state: Mapping[str, Any] | None = None,
    compress_optimizer_bf16: bool = True,
) -> dict[str, Any]:
    """Validate via `assert_from_scratch_checkpoint_guard` and atomically save checkpoint."""
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    vocab_dict = vocab.to_dict()
    assert_from_scratch_checkpoint_guard(
        metadata,
        state_dict=sd_cpu,
        vocab=vocab_dict,
        model=model,
        context=f"save_checkpoint:{out_path.name}",
    )

    payload: dict[str, Any] = {
        "metadata": dict(metadata),
        "config": config.to_dict(),
        "vocab": vocab_dict,
        "model_state_dict": sd_cpu,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = _pack_optimizer_state(
            optimizer.state_dict(),
            compress_moments_bf16=compress_optimizer_bf16,
        )
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if anon_const_map is not None:
        payload["anon_const_map"] = dict(anon_const_map)
    if anon_lit_map is not None:
        payload["anon_lit_map"] = dict(anon_lit_map)
    if rng_state is not None:
        payload["rng_state"] = dict(rng_state)

    size_bytes = _atomic_torch_save(payload, out_path)
    return {
        "filename": out_path.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "sha256": _sha256_file(out_path),
    }


def load_checkpoint(
    ckpt_path: Path,
    *,
    device: Any = "cpu",
    expected_snapshot_commit: str = SNAPSHOT_COMMIT,
) -> dict[str, Any]:
    """Load a checkpoint and verify every Plan M5 from-scratch invariant fail-closed."""
    torch = _require_torch()
    if not ckpt_path.is_file():
        raise TeachModelsError(f"Checkpoint not found: {ckpt_path.name}")
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise FromScratchGuardError(f"Invalid checkpoint payload type: {type(payload).__name__}")
    metadata = payload.get("metadata")
    vocab_dict = payload.get("vocab")
    sd = payload.get("model_state_dict")
    cfg_dict = payload.get("config")
    if not isinstance(metadata, Mapping) or not isinstance(vocab_dict, Mapping) or not isinstance(sd, Mapping):
        raise FromScratchGuardError("Checkpoint missing required metadata, vocab, or model_state_dict")

    assert_from_scratch_checkpoint_guard(
        metadata,
        state_dict=sd,
        vocab=vocab_dict,
        expected_snapshot_commit=expected_snapshot_commit,
        context=f"load_checkpoint:{ckpt_path.name}",
    )
    vocab = SnapshotVocab.from_dict(vocab_dict)
    arch = str(metadata["arch"])
    cfg = GNNConfig(**cfg_dict) if arch == "gnn" else TransformerConfig(**cfg_dict)
    model = build_model(arch, cfg)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    assert_from_scratch_checkpoint_guard(
        metadata,
        state_dict=sd,
        vocab=vocab_dict,
        model=model,
        expected_snapshot_commit=expected_snapshot_commit,
        context=f"load_checkpoint_live:{ckpt_path.name}",
    )

    return {
        "metadata": dict(metadata),
        "config": cfg,
        "vocab": vocab,
        "model": model,
        "optimizer_state_dict": payload.get("optimizer_state_dict"),
        "scheduler_state_dict": payload.get("scheduler_state_dict"),
        "anon_const_map": payload.get("anon_const_map"),
        "anon_lit_map": payload.get("anon_lit_map"),
        "rng_state": payload.get("rng_state"),
        "checkpoint_sha256": _sha256_file(ckpt_path),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# `NeuralPremiseFinder(BasePremiseFinder)` — Fast Dual-Encoder Retrieval Interface
# ---------------------------------------------------------------------------
class NeuralPremiseFinder(BasePremiseFinder):
    """Dual-encoder neural premise finder compatible 1:1 with `r8_teach_baselines.py` & `AbstentionGate`.

    Caches L2-normalized premise embeddings for fast full-corpus Top-K retrieval via exact
    cosine dot product, while enforcing identical causal `decl_index`, self-exclusion,
    `PhysProof.Validation.*` exclusion, and `allowed_candidates` semantics as all 5 baselines.
    """

    name: str = "neural_premise_finder"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        model: Any,
        vocab: SnapshotVocab,
        config: GNNConfig | TransformerConfig,
        device: Any | None = None,
        encode_batch_size: int = 256,
        anon_const_map: Mapping[str, str] | None = None,
        anon_lit_map: Mapping[str, str] | None = None,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        torch = _require_torch()
        self.model = model
        self.vocab = vocab
        self.config = config
        self.arch: str = str(getattr(model, "arch", "gnn"))
        self.name = f"neural_{self.arch}"
        self.device = device if device is not None else next(model.parameters()).device
        self.encode_batch_size: int = max(1, int(encode_batch_size))
        self.anon_const_map: dict[str, str] | None = dict(anon_const_map) if anon_const_map is not None else None
        self.anon_lit_map: dict[str, str] | None = dict(anon_lit_map) if anon_lit_map is not None else None
        self.checkpoint_metadata: dict[str, Any] = dict(checkpoint_metadata or {})

        self.model.to(self.device)
        self.model.eval()
        self._premise_embs: Any = self.encode_premises(self.corpus)
        self._torch = torch

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        device: Any | None = None,
        encode_batch_size: int = 256,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
        expected_snapshot_commit: str = SNAPSHOT_COMMIT,
    ) -> NeuralPremiseFinder:
        torch = _require_torch()
        resolved_dev = _resolve_device(device or "auto", torch)
        loaded = load_checkpoint(
            ckpt_path,
            device=resolved_dev,
            expected_snapshot_commit=expected_snapshot_commit,
        )
        return cls(
            corpus,
            model=loaded["model"],
            vocab=loaded["vocab"],
            config=loaded["config"],
            device=resolved_dev,
            encode_batch_size=encode_batch_size,
            anon_const_map=loaded.get("anon_const_map"),
            anon_lit_map=loaded.get("anon_lit_map"),
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
            checkpoint_metadata=loaded["metadata"],
        )

    def encode_premises(self, records: Sequence[PremiseRecord | Mapping[str, Any]]) -> Any:
        torch = _require_torch()
        if not records:
            d = int(self.config.d_model)
            return torch.empty((0, d), dtype=torch.float32, device=self.device)

        encoded = [
            encode_record_for_arch(
                self.arch,
                rec,
                self.vocab,
                config=self.config,
                const_map=self.anon_const_map,
                lit_map=self.anon_lit_map,
            )
            for rec in records
        ]
        chunks: list[Any] = []
        self.model.eval()
        prev_tf32_mm = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
        prev_tf32_cudnn = getattr(torch.backends.cudnn, "allow_tf32", False)
        try:
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = False
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                for start in range(0, len(encoded), self.encode_batch_size):
                    batch_in = collate_for_arch(
                        self.arch,
                        encoded[start : start + self.encode_batch_size],
                        self.device,
                    )
                    z = self.model.encode_premise(batch_in).to(dtype=torch.float32)
                    chunks.append(z)
        finally:
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        return torch.cat(chunks, dim=0)

    def encode_goals(self, goals: Sequence[GoalRecord | Mapping[str, Any]]) -> Any:
        torch = _require_torch()
        if not goals:
            d = int(self.config.d_model)
            return torch.empty((0, d), dtype=torch.float32, device=self.device)

        encoded = [
            encode_record_for_arch(
                self.arch,
                coerce_goal_record(g),
                self.vocab,
                config=self.config,
                const_map=self.anon_const_map,
                lit_map=self.anon_lit_map,
            )
            for g in goals
        ]
        chunks: list[Any] = []
        self.model.eval()
        prev_tf32_mm = getattr(torch.backends.cuda.matmul, "allow_tf32", False)
        prev_tf32_cudnn = getattr(torch.backends.cudnn, "allow_tf32", False)
        try:
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = False
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                for start in range(0, len(encoded), self.encode_batch_size):
                    batch_in = collate_for_arch(
                        self.arch,
                        encoded[start : start + self.encode_batch_size],
                        self.device,
                    )
                    z = self.model.encode_goal(batch_in).to(dtype=torch.float32)
                    chunks.append(z)
        finally:
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        return torch.cat(chunks, dim=0)

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        goal = coerce_goal_record(goal_record)
        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        z_g = self.encode_goals([goal])[0]  # [d]
        with self._torch.no_grad():
            scores_t = torch.matmul(self._premise_embs, z_g) if (torch := self._torch) else None
            # Pull top candidates quickly when corpus is huge
            n_c = len(self.corpus)
            if n_c > max(k * 16, 512) and allowed_pool is None:
                top_n = min(n_c, max(k * 16, 512))
                vals, idxs = torch.topk(scores_t, k=top_n, largest=True, sorted=True)
                cand_pairs = [(float(v), int(i)) for v, i in zip(vals.cpu().tolist(), idxs.cpu().tolist())]
            else:
                vals_list = scores_t.cpu().tolist()
                cand_pairs = [(float(sc), i) for i, sc in enumerate(vals_list)]
                cand_pairs.sort(key=lambda item: (-item[0], self.corpus[item[1]].name))

        out: list[tuple[str, float]] = []
        for sc, idx in cand_pairs:
            cand = self.corpus[idx]
            if self._is_excluded(cand, goal, allowed_pool):
                continue
            out.append((cand.name, round(sc, 8)))
            if len(out) >= k:
                break
        return out


# ---------------------------------------------------------------------------
# Training Pipeline (Resumable, Wall-Time Safe, Anonymized & Parity Controls)
# ---------------------------------------------------------------------------
def _resolve_device(device_spec: str, torch: Any) -> Any:
    spec = str(device_spec or "auto").strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        raise TeachModelsError("--device cuda requested but CUDA is not available")
    return torch.device(spec)


def _seed_everything(seed: int, torch: Any) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state(py_rng: random.Random, torch: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "py_global": random.getstate(),
        "py_local": py_rng.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(rng_state: Mapping[str, Any] | None, py_rng: random.Random, torch: Any) -> None:
    if not rng_state:
        return
    if "py_global" in rng_state:
        random.setstate(rng_state["py_global"])
    if "py_local" in rng_state:
        py_rng.setstate(rng_state["py_local"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(rng_state["torch_cpu"])
    if "torch_cuda" in rng_state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state(rng_state["torch_cuda"])
        except Exception:  # noqa: BLE001
            pass


def _prepare_anonymized_records(
    theorems: Sequence[Mapping[str, Any]],
    have_steps: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20270101,
    const_map: dict[str, str] | None = None,
    lit_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """Apply `r8_teach_extract.py`'s shared global bijective anonymizer across theorems & haves."""
    graphs: list[dict[str, Any]] = []
    for rec in theorems:
        g = rec.get("type_graph")
        if isinstance(g, Mapping) and g.get("nodes"):
            graphs.append(dict(g))
        else:
            graphs.append(build_fallback_expr_graph(str(rec.get("statement", "")), rec.get("constants", ())))
    for hrec in have_steps:
        graphs.append(fuse_have_step_expr_graph(hrec))

    if const_map is None or lit_map is None:
        cmap, lmap = build_global_anonymization_map(
            graphs,
            seed=seed,
            preserve_primitives=DEFAULT_PRIMITIVE_CONSTANTS,
        )
    else:
        cmap = dict(const_map)
        lmap = dict(lit_map)

    # Also ensure every theorem name & gold premise maps consistently into `C_000001..` if needed for graph constants
    anon_thms: list[dict[str, Any]] = []
    for rec, raw_g in zip(theorems, graphs[: len(theorems)]):
        ag = anonymize_expr_graph(
            raw_g,
            const_map=cmap,
            lit_map=lmap,
            allow_extend=False,
            preserve_primitives=DEFAULT_PRIMITIVE_CONSTANTS,
        )
        anon_consts = sorted(
            {
                str(nd["name"])
                for nd in ag["nodes"]
                if nd.get("kind") in ("const", "fvar") and nd.get("name")
            }
            | {
                str(nd["type_name"])
                for nd in ag["nodes"]
                if nd.get("kind") == "proj" and nd.get("type_name")
            }
        )
        cp = dict(rec)
        cp["type_graph"] = ag
        cp["constants"] = anon_consts
        cp["statement"] = ""
        cp["names_hidden"] = True
        anon_thms.append(cp)

    anon_haves: list[dict[str, Any]] = []
    for hrec, raw_g in zip(have_steps, graphs[len(theorems) :]):
        ag = anonymize_expr_graph(
            raw_g,
            const_map=cmap,
            lit_map=lmap,
            allow_extend=False,
            preserve_primitives=DEFAULT_PRIMITIVE_CONSTANTS,
        )
        anon_consts = sorted(
            {
                str(nd["name"])
                for nd in ag["nodes"]
                if nd.get("kind") in ("const", "fvar") and nd.get("name")
            }
            | {
                str(nd["type_name"])
                for nd in ag["nodes"]
                if nd.get("kind") == "proj" and nd.get("type_name")
            }
        )
        cp = dict(hrec)
        cp["have_goal_type_expr"] = ag
        cp["local_hyps_exprs"] = []
        cp["constants"] = anon_consts
        cp["statement"] = ""
        cp["names_hidden"] = True
        anon_haves.append(cp)

    return anon_thms, anon_haves, cmap, lmap


def _build_training_examples(
    train_theorems: Sequence[Mapping[str, Any]],
    train_haves: Sequence[Mapping[str, Any]],
    premise_name_to_idx: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Collect training examples whose gold premise set intersects the candidate corpus."""
    examples: list[dict[str, Any]] = []
    for rec in train_theorems:
        golds = [
            p
            for p in rec.get("used_theorems", rec.get("used_theorems_raw", ()))
            if p in premise_name_to_idx and p != rec.get("name")
        ]
        if golds:
            examples.append({"kind": "theorem", "record": rec, "gold_names": sorted(set(golds))})
    for hrec in train_haves:
        golds = [
            p
            for p in hrec.get("used_theorems_in_have_proof", ())
            if p in premise_name_to_idx and p != hrec.get("parent_theorem")
        ]
        if golds:
            examples.append({"kind": "have_step", "record": hrec, "gold_names": sorted(set(golds))})
    return examples


def train_premise_finder(
    *,
    arch: str,
    theorems: Sequence[Mapping[str, Any]],
    out_dir: Path,
    have_steps: Sequence[Mapping[str, Any]] = (),
    extra_train_records: Sequence[Mapping[str, Any]] = (),
    t3_eval_manifest: Mapping[str, Any] | None = None,
    parity_reference_summary: Mapping[str, Any] | None = None,
    max_extra_theorems: int | None = None,
    max_extra_haves: int | None = None,
    cumulative_added_theorems: int | None = None,
    allow_small_smoke_generation: bool = False,
    generation: str = "G1",
    snapshot_commit: str = SNAPSHOT_COMMIT,
    anonymized: bool = False,
    epochs: int = 20,
    max_steps: int | None = None,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    hard_negatives: int = 4,
    bce_weight: float = 0.25,
    val_fraction: float = 0.1,
    seed: int = 20270101,
    ckpt_every: int = 200,
    max_minutes: float | None = None,
    device: str = "auto",
    resume_path: Path | None = None,
    init_from_path: Path | None = None,
    d_model: int = 192,
    emb_dim: int = 128,
    num_layers: int | None = None,
    num_bases: int = 6,
    n_heads: int = 4,
    d_ff: int = 576,
    dropout: float = 0.1,
    max_vocab_size: int = 16_384,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    overfit_train: bool = False,
) -> dict[str, Any]:
    """Train a from-scratch `LeanExprTypedGNN` or `LeanExprMiniTransformer` with full guards & resume."""
    t_wall_start = time.perf_counter()
    torch = _require_torch()

    # 1. Static self-check: verify `campaigns/r8_teach_models.py` itself is 100% from-scratch clean
    self_src = Path(__file__).read_text(encoding="utf-8")
    assert_from_scratch_source_clean(self_src, context="campaigns/r8_teach_models.py")

    if arch not in SUPPORTED_ARCHS:
        raise TeachModelsError(f"Unsupported arch={arch!r}; expected one of {SUPPORTED_ARCHS}")
    if generation not in SUPPORTED_GENERATIONS:
        raise TeachModelsError(
            f"Unsupported generation={generation!r}; expected one of {SUPPORTED_GENERATIONS}"
        )
    validate_snapshot_commit(snapshot_commit)

    # 2. Build module-grouped train/val splits + T3 firewall + generation parity check
    eff_val_frac = 0.0 if overfit_train else float(val_fraction)
    splits = prepare_training_splits(
        theorems,
        have_steps,
        extra_train_records=extra_train_records,
        t3_eval_manifest=t3_eval_manifest,
        max_extra_theorems=max_extra_theorems,
        max_extra_haves=max_extra_haves,
        val_fraction=eff_val_frac,
        seed=seed,
    )
    train_thms_raw = splits["train_theorems"]
    val_thms_raw = splits["val_theorems"]
    train_haves_raw = splits["train_haves"]
    val_haves_raw = splits["val_haves"]
    extra_thms = splits["extra_theorems"]
    extra_haves = splits["extra_haves"]

    # Fail-closed T3 minimum added-theorem floor (`>= 50` in G2, `>= 100` cumulative by G3).
    if generation in ("G2", "G2_ctrl", "G3", "G3_ctrl") and not allow_small_smoke_generation:
        t3_floor = check_t3_generation_floor(
            generation,
            added_theorems_count=len(extra_thms),
            cumulative_added_theorems=cumulative_added_theorems,
        )
        if not t3_floor["meets_floor"]:
            skipped_summary: dict[str, Any] = {
                "schema": TRAIN_SUMMARY_SCHEMA,
                "status": "not_tested_insufficient_new_theorems",
                "skipped_gpu_training": True,
                "epistemic_label": EPISTEMIC_LABEL,
                "kernel_authority": KERNEL_AUTHORITY,
                "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
                "is_prover_model": IS_PROVER_MODEL,
                "role": MODEL_ROLE,
                "arch": arch,
                "generation": generation,
                "anonymized": bool(anonymized),
                "corpus_snapshot_commit": snapshot_commit,
                "extra_theorems_count": len(extra_thms),
                "extra_haves_count": len(extra_haves),
                "t3_floor": t3_floor,
            }
            skipped_text = json.dumps(skipped_summary, indent=2, sort_keys=True) + "\n"
            assert_zero_pii(skipped_text, context="r8_teach_models_t3_skipped_summary")
            _atomic_write_text(out_dir / "train_summary.json", skipped_text)
            return skipped_summary

    if parity_reference_summary is not None:
        assert_generation_parity(
            generation,
            added_theorems_count=len(extra_thms),
            added_haves_count=len(extra_haves),
            max_steps=max_steps,
            batch_size=batch_size,
            lr=lr,
            hard_negatives=hard_negatives,
            seed=seed,
            reference_summary=parity_reference_summary,
            context=f"train_{generation}_parity",
        )

    # Candidate premise corpus for training/eval (full snapshot theorems; causal exclusion applied per query)
    all_theorems_raw = list(theorems) + extra_thms

    # 4. Handle resume or prior-gen init
    dev = _resolve_device(device, torch)
    _seed_everything(seed, torch)
    py_rng = random.Random(int(seed))

    resumed_payload: dict[str, Any] | None = None
    init_ckpt_sha: str = ""
    anon_const_map: dict[str, str] | None = None
    anon_lit_map: dict[str, str] | None = None

    if resume_path is not None and resume_path.is_file():
        resumed_payload = load_checkpoint(
            resume_path,
            device=dev,
            expected_snapshot_commit=snapshot_commit,
        )
        if resumed_payload["metadata"]["arch"] != arch:
            raise TeachModelsError(
                f"Resume checkpoint arch={resumed_payload['metadata']['arch']!r} != requested arch={arch!r}"
            )
        if bool(resumed_payload["metadata"].get("anonymized", False)) != bool(anonymized):
            raise TeachModelsError("Resume checkpoint anonymized mode disagrees with requested --anonymized")
        anon_const_map = resumed_payload.get("anon_const_map")
        anon_lit_map = resumed_payload.get("anon_lit_map")
    elif init_from_path is not None:
        init_loaded = load_checkpoint(
            init_from_path,
            device=dev,
            expected_snapshot_commit=snapshot_commit,
        )
        if init_loaded["metadata"]["arch"] != arch:
            raise TeachModelsError(
                f"Init checkpoint arch={init_loaded['metadata']['arch']!r} != requested arch={arch!r}"
            )
        init_ckpt_sha = str(init_loaded["checkpoint_sha256"])
        anon_const_map = init_loaded.get("anon_const_map")
        anon_lit_map = init_loaded.get("anon_lit_map")
        resumed_payload = {"_init_only": True, **init_loaded}

    # 5. Apply matched global bijective anonymization if `--anonymized`
    if anonymized:
        all_theorems, all_haves_combined, anon_const_map, anon_lit_map = _prepare_anonymized_records(
            all_theorems_raw,
            list(train_haves_raw) + list(val_haves_raw),
            seed=seed,
            const_map=anon_const_map,
            lit_map=anon_lit_map,
        )
        n_tr_t = len(train_thms_raw)
        n_va_t = len(val_thms_raw)
        # Re-map train/val theorems using exact original split membership
        by_name_anon = {r["name"]: r for r in all_theorems}
        train_thms = [by_name_anon[r["name"]] for r in train_thms_raw if r["name"] in by_name_anon]
        val_thms = [by_name_anon[r["name"]] for r in val_thms_raw if r["name"] in by_name_anon]
        train_haves = all_haves_combined[: len(train_haves_raw)]
        val_haves = all_haves_combined[len(train_haves_raw) :]
        _ = (n_tr_t, n_va_t)
    else:
        all_theorems = all_theorems_raw
        train_thms = train_thms_raw
        val_thms = val_thms_raw
        train_haves = train_haves_raw
        val_haves = val_haves_raw

    # 6. Build or restore deterministic training-split vocabulary
    if resumed_payload is not None:
        vocab: SnapshotVocab = resumed_payload["vocab"]
        config: GNNConfig | TransformerConfig = resumed_payload["config"]
        model = resumed_payload["model"]
    else:
        vocab = SnapshotVocab.build_from_records(
            train_thms + train_haves,
            anonymized=anonymized,
            max_vocab_size=max_vocab_size,
        )
        if arch == "gnn":
            config = GNNConfig(
                vocab_size=vocab.size,
                emb_dim=emb_dim,
                d_model=d_model,
                num_layers=4 if num_layers is None else int(num_layers),
                num_bases=num_bases,
                dropout=dropout,
                max_nodes=max_nodes,
            )
        else:
            config = TransformerConfig(
                vocab_size=vocab.size,
                emb_dim=emb_dim,
                d_model=d_model,
                num_layers=5 if num_layers is None else int(num_layers),
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                max_seq_len=max_seq_len,
            )
        model = build_model(arch, config).to(dev)

    # 7. Pre-training mechanical guard check (Plan M5)
    pre_meta = build_checkpoint_metadata(
        arch=arch,
        model=model,
        vocab=vocab,
        config=config,
        snapshot_commit=snapshot_commit,
        generation=generation,
        seed=seed,
        global_step=0,
        epoch=0,
        init_checkpoint_sha256=init_ckpt_sha,
    )
    assert_from_scratch_checkpoint_guard(
        pre_meta,
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        vocab=vocab.to_dict(),
        model=model,
        expected_snapshot_commit=snapshot_commit,
        context="pre_training_guard",
    )

    # 8. Pre-encode corpus premises & training examples
    corpus_records = [coerce_premise_record(r) for r in all_theorems]
    premise_name_to_idx = {rec.name: i for i, rec in enumerate(corpus_records)}
    encoded_premises = [
        encode_record_for_arch(
            arch,
            r,
            vocab,
            config=config,
            const_map=anon_const_map,
            lit_map=anon_lit_map,
        )
        for r in all_theorems
    ]

    train_examples = _build_training_examples(train_thms, train_haves, premise_name_to_idx)
    if not train_examples:
        raise TeachModelsError("No trainable examples with non-empty in-corpus gold premises found")

    encoded_train_goals = [
        encode_record_for_arch(
            arch,
            ex["record"],
            vocab,
            config=config,
            const_map=anon_const_map,
            lit_map=anon_lit_map,
        )
        for ex in train_examples
    ]

    # 9. Hard-negative mining across training examples
    miner = HardNegativeMiner(corpus_records, anonymized=anonymized)
    mined_negs_per_ex: list[list[int]] = []
    mine_stats = Counter()
    for ex in train_examples:
        mined = miner.mine_for_goal(
            ex["record"],
            gold_premises=ex["gold_names"],
            num_negatives=max(hard_negatives * 2, 4) if hard_negatives > 0 else 0,
            rng=py_rng,
        )
        mined_negs_per_ex.append(mined["negatives"])
        mine_stats["same_module"] += len(mined["same_module"])
        mine_stats["similar_name"] += len(mined["similar_name"])
        mine_stats["baseline_distractors"] += len(mined["baseline_distractors"])

    # 10. Optimizer, LR schedule & exact resume state restoration
    steps_per_epoch = max(1, math.ceil(len(train_examples) / float(max(1, batch_size))))
    target_total_steps = int(max_steps) if max_steps is not None else int(epochs) * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    warmup_steps = min(max(1, target_total_steps // 10), 200)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        progress = float(step_idx - warmup_steps) / float(max(1, target_total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    global_step = 0
    start_epoch = 0
    best_val_recall10 = -1.0
    if resumed_payload is not None and not resumed_payload.get("_init_only", False):
        global_step = int(resumed_payload["metadata"].get("global_step", 0))
        start_epoch = int(resumed_payload["metadata"].get("epoch", 0))
        best_val_recall10 = float(resumed_payload["metadata"].get("best_val_recall10", -1.0))
        if resumed_payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(
                _unpack_optimizer_state(resumed_payload["optimizer_state_dict"], dev)
            )
        if resumed_payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resumed_payload["scheduler_state_dict"])
        _restore_rng_state(resumed_payload.get("rng_state"), py_rng, torch)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest_path = out_dir / "ckpt_latest.pt"
    ckpt_best_path = out_dir / "ckpt_best.pt"
    eval_goals = val_thms if (val_thms and not overfit_train) else train_thms

    def _quick_eval_recall(k_val: int = 10) -> tuple[float, float]:
        finder = NeuralPremiseFinder(
            all_theorems,
            model=model,
            vocab=vocab,
            config=config,
            device=dev,
            anon_const_map=anon_const_map,
            anon_lit_map=anon_lit_map,
        )
        eligible = [g for g in eval_goals if g.get("used_theorems")]
        if not eligible:
            return 0.0, 0.0
        sample = eligible[: min(len(eligible), 256)]
        res = evaluate_finder(finder, sample, k=k_val)
        return float(res["mean_recall_at_k"]), float(res["mean_mrr"])

    # 11. Training loop with wall-clock cutoff and periodic atomic checkpointing
    loss_history: list[float] = []
    stopped_early_wall_limit = False
    max_seconds = (float(max_minutes) * 60.0) if max_minutes is not None else None
    n_ex = len(train_examples)
    max_epochs = max(start_epoch + 1, int(epochs))
    if max_steps is not None:
        needed_epochs = math.ceil(max(1, target_total_steps - global_step) / float(steps_per_epoch))
        max_epochs = max(max_epochs, start_epoch + needed_epochs + 1)

    last_epoch = start_epoch
    for epoch in range(start_epoch, max_epochs):
        if global_step >= target_total_steps:
            break
        last_epoch = epoch
        order = list(range(n_ex))
        py_rng.shuffle(order)
        model.train()

        for b_start in range(0, n_ex, batch_size):
            if global_step >= target_total_steps:
                break
            if max_seconds is not None and (time.perf_counter() - t_wall_start) >= max_seconds:
                stopped_early_wall_limit = True
                break

            batch_indices = order[b_start : b_start + batch_size]
            goal_batch_items = [encoded_train_goals[i] for i in batch_indices]

            # Build deduplicated candidate premise pool for this mini-batch:
            # 1 sampled positive per goal + up to `hard_negatives` mined hard negatives per goal
            cand_corpus_indices: list[int] = []
            cand_seen: set[int] = set()
            for i in batch_indices:
                ex = train_examples[i]
                pos_name = py_rng.choice(ex["gold_names"])
                p_idx = premise_name_to_idx[pos_name]
                if p_idx not in cand_seen:
                    cand_seen.add(p_idx)
                    cand_corpus_indices.append(p_idx)
                negs = mined_negs_per_ex[i]
                if hard_negatives > 0 and negs:
                    pick = negs if len(negs) <= hard_negatives else py_rng.sample(negs, hard_negatives)
                    for n_idx in pick:
                        if n_idx not in cand_seen:
                            cand_seen.add(n_idx)
                            cand_corpus_indices.append(n_idx)

            cand_items = [encoded_premises[idx] for idx in cand_corpus_indices]
            cand_names = [corpus_records[idx].name for idx in cand_corpus_indices]

            pos_rows: list[list[bool]] = []
            neg_rows: list[list[bool]] = []
            for i in batch_indices:
                golds_set = set(train_examples[i]["gold_names"])
                self_name = str(
                    train_examples[i]["record"].get("name")
                    or train_examples[i]["record"].get("parent_theorem")
                    or ""
                )
                pos_rows.append([cn in golds_set for cn in cand_names])
                neg_rows.append([(cn not in golds_set) and (cn != self_name) for cn in cand_names])

            goal_in = collate_for_arch(arch, goal_batch_items, dev)
            cand_in = collate_for_arch(arch, cand_items, dev)
            pos_mask_t = torch.tensor(pos_rows, dtype=torch.bool, device=dev)
            neg_mask_t = torch.tensor(neg_rows, dtype=torch.bool, device=dev)

            optimizer.zero_grad(set_to_none=True)
            z_g = model.encode_goal(goal_in)
            z_c = model.encode_premise(cand_in)
            loss = multi_positive_contrastive_loss(
                z_g,
                z_c,
                pos_mask_t,
                neg_mask_t,
                model.logit_scale(),
                bce_weight=bce_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            loss_val = float(loss.detach().cpu().item())
            loss_history.append(loss_val)

            if ckpt_every > 0 and (global_step % ckpt_every == 0):
                latest_meta = build_checkpoint_metadata(
                    arch=arch,
                    model=model,
                    vocab=vocab,
                    config=config,
                    snapshot_commit=snapshot_commit,
                    generation=generation,
                    seed=seed,
                    global_step=global_step,
                    epoch=epoch,
                    best_val_recall10=max(0.0, best_val_recall10),
                    init_checkpoint_sha256=init_ckpt_sha,
                )
                save_checkpoint(
                    ckpt_latest_path,
                    arch=arch,
                    model=model,
                    vocab=vocab,
                    config=config,
                    metadata=latest_meta,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    anon_const_map=anon_const_map,
                    anon_lit_map=anon_lit_map,
                    rng_state=_capture_rng_state(py_rng, torch),
                )

        if stopped_early_wall_limit:
            break

        # End-of-epoch validation & ckpt_best update
        val_r10, _val_mrr = _quick_eval_recall(k_val=10)
        if val_r10 >= best_val_recall10:
            best_val_recall10 = val_r10
            best_meta = build_checkpoint_metadata(
                arch=arch,
                model=model,
                vocab=vocab,
                config=config,
                snapshot_commit=snapshot_commit,
                generation=generation,
                seed=seed,
                global_step=global_step,
                epoch=epoch + 1,
                best_val_recall10=best_val_recall10,
                init_checkpoint_sha256=init_ckpt_sha,
            )
            save_checkpoint(
                ckpt_best_path,
                arch=arch,
                model=model,
                vocab=vocab,
                config=config,
                metadata=best_meta,
                optimizer=None,  # inference-only compact checkpoint <= 35 MB
                scheduler=None,
                anon_const_map=anon_const_map,
                anon_lit_map=anon_lit_map,
            )

    # 12. Always save final `ckpt_latest.pt` (and `ckpt_best.pt` if never written e.g. early wall stop)
    final_val_r10, final_val_mrr = _quick_eval_recall(k_val=10)
    final_val_r5, _ = _quick_eval_recall(k_val=5)
    if final_val_r10 >= best_val_recall10 or not ckpt_best_path.is_file():
        best_val_recall10 = max(best_val_recall10, final_val_r10)
        best_meta = build_checkpoint_metadata(
            arch=arch,
            model=model,
            vocab=vocab,
            config=config,
            snapshot_commit=snapshot_commit,
            generation=generation,
            seed=seed,
            global_step=global_step,
            epoch=last_epoch + 1,
            best_val_recall10=best_val_recall10,
            init_checkpoint_sha256=init_ckpt_sha,
        )
        best_info = save_checkpoint(
            ckpt_best_path,
            arch=arch,
            model=model,
            vocab=vocab,
            config=config,
            metadata=best_meta,
            optimizer=None,
            scheduler=None,
            anon_const_map=anon_const_map,
            anon_lit_map=anon_lit_map,
        )
    else:
        best_info = {
            "filename": ckpt_best_path.name,
            "size_bytes": int(ckpt_best_path.stat().st_size),
            "size_mb": round(ckpt_best_path.stat().st_size / (1024.0 * 1024.0), 3),
            "sha256": _sha256_file(ckpt_best_path),
        }

    latest_meta = build_checkpoint_metadata(
        arch=arch,
        model=model,
        vocab=vocab,
        config=config,
        snapshot_commit=snapshot_commit,
        generation=generation,
        seed=seed,
        global_step=global_step,
        epoch=last_epoch + 1,
        best_val_recall10=best_val_recall10,
        init_checkpoint_sha256=init_ckpt_sha,
    )
    latest_info = save_checkpoint(
        ckpt_latest_path,
        arch=arch,
        model=model,
        vocab=vocab,
        config=config,
        metadata=latest_meta,
        optimizer=optimizer,
        scheduler=scheduler,
        anon_const_map=anon_const_map,
        anon_lit_map=anon_lit_map,
        rng_state=_capture_rng_state(py_rng, torch),
    )

    # 13. Post-training single-vs-batch invariance check (< 1e-5)
    sample_inv = encoded_premises[: min(8, len(encoded_premises))]
    invariance = (
        verify_single_vs_batch_invariance(model, sample_inv, device=dev)
        if len(sample_inv) >= 2
        else {"ok": True, "n_items": len(sample_inv), "max_diff": 0.0, "tol": DEFAULT_SINGLE_VS_BATCH_TOL}
    )

    wall_s = round(time.perf_counter() - t_wall_start, 3)
    summary: dict[str, Any] = {
        "schema": TRAIN_SUMMARY_SCHEMA,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "is_prover_model": IS_PROVER_MODEL,
        "role": MODEL_ROLE,
        "arch": arch,
        "generation": generation,
        "anonymized": bool(anonymized),
        "pretrained": False,
        "weight_origin": FROM_SCRATCH_WEIGHT_ORIGIN,
        "corpus_snapshot_commit": snapshot_commit,
        "param_count": count_model_trainable_params(model),
        "max_params": MAX_PARAMS,
        "batchnorm_layer_count": count_batchnorm_layers(model),
        "vocab_size": vocab.size,
        "vocab_sha256": vocab.vocab_sha256,
        "seed": int(seed),
        "device": str(dev.type),
        "epochs_requested": int(epochs),
        "total_steps": int(global_step),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "hard_negatives": int(hard_negatives),
        "n_corpus_theorems": len(all_theorems),
        "n_train_theorems": len(train_thms),
        "n_val_theorems": len(val_thms),
        "n_train_haves": len(train_haves),
        "n_val_haves": len(val_haves),
        "extra_theorems_count": len(extra_thms),
        "extra_haves_count": len(extra_haves),
        "n_train_examples": len(train_examples),
        "hard_negative_mining_totals": dict(sorted(mine_stats.items())),
        "initial_loss": round(loss_history[0], 6) if loss_history else None,
        "final_loss": round(loss_history[-1], 6) if loss_history else None,
        "eval_recall_at_5": round(final_val_r5, 6),
        "eval_recall_at_10": round(final_val_r10, 6),
        "eval_mrr": round(final_val_mrr, 6),
        "best_val_recall10": round(best_val_recall10, 6),
        "single_vs_batch_invariance": invariance,
        "stopped_early_wall_limit": stopped_early_wall_limit,
        "wall_seconds": wall_s,
        "ckpt_best": best_info,
        "ckpt_latest": latest_info,
        "config": config.to_dict(),
    }
    if init_ckpt_sha:
        summary["init_checkpoint_sha256"] = init_ckpt_sha

    summary_text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(summary_text, context="r8_teach_models_train_summary")
    _atomic_write_text(out_dir / "train_summary.json", summary_text)
    _atomic_write_text(
        out_dir / "vocab.json",
        json.dumps(vocab.to_dict(), indent=2, sort_keys=True) + "\n",
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint (`python3 -m campaigns.r8_teach_models train|eval|score|check-guards`)
# ---------------------------------------------------------------------------
def _cmd_train(args: argparse.Namespace) -> int:
    theorems, _defs, haves = load_teach_dataset(
        args.data_dir,
        include_haves=args.include_haves,
        validate_records=True,
    )
    extra_records: list[dict[str, Any]] = []
    for p in args.extra_train_jsonl:
        extra_records.extend(load_jsonl_records(p))
    t3_manifest = (
        json.loads(args.t3_eval_manifest.read_text(encoding="utf-8"))
        if args.t3_eval_manifest is not None
        else None
    )
    parity_ref = (
        json.loads(args.parity_reference_summary.read_text(encoding="utf-8"))
        if args.parity_reference_summary is not None
        else None
    )

    summary = train_premise_finder(
        arch=args.arch,
        theorems=theorems,
        have_steps=haves,
        extra_train_records=extra_records,
        t3_eval_manifest=t3_manifest,
        parity_reference_summary=parity_ref,
        max_extra_theorems=args.max_extra_theorems,
        max_extra_haves=args.max_extra_haves,
        cumulative_added_theorems=args.cumulative_added_theorems,
        allow_small_smoke_generation=args.allow_small_smoke_generation,
        generation=args.generation,
        snapshot_commit=args.snapshot_commit,
        out_dir=args.out_dir,
        anonymized=args.anonymized,
        epochs=args.epochs,
        max_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hard_negatives=args.hard_negatives,
        val_fraction=args.val_fraction,
        seed=args.seed,
        ckpt_every=args.ckpt_every,
        max_minutes=args.max_minutes,
        device=args.device,
        resume_path=args.resume,
        init_from_path=args.init_from,
        d_model=args.d_model,
        emb_dim=args.emb_dim,
        num_layers=args.num_layers,
        num_bases=args.num_bases,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_vocab_size=args.max_vocab_size,
        max_nodes=args.max_nodes,
        max_seq_len=args.max_seq_len,
        overfit_train=args.overfit_train,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    theorems, defs, _haves = load_teach_dataset(
        args.data_dir,
        include_haves=False,
        validate_records=True,
    )
    tactic_meta_set = load_tactic_meta_constants_from_dir(args.data_dir)
    goals = load_jsonl_records(args.goals_jsonl) if args.goals_jsonl else theorems
    finder = NeuralPremiseFinder.from_checkpoint(
        args.checkpoint,
        theorems,
        device=args.device,
        tactic_meta_constants=tactic_meta_set,
        expected_snapshot_commit=args.snapshot_commit,
    )
    if args.abstention_practice_jsonl is not None:
        practice = load_jsonl_records(args.abstention_practice_jsonl)
        gate = AbstentionGate(finder)
        gate_cal = gate.calibrate(practice, k=args.k)
        active_finder: Any = gate
    else:
        gate_cal = None
        active_finder = finder

    neural_res = evaluate_finder(
        active_finder,
        goals,
        k=args.k,
        tactic_meta_constants=tactic_meta_set,
    )
    report: dict[str, Any] = {
        "schema": EVAL_SUMMARY_SCHEMA,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "arch": finder.arch,
        "anonymized": bool(finder.vocab.anonymized),
        "checkpoint_filename": args.checkpoint.name,
        "k": int(args.k),
        "tactic_meta_filtered": True,
        "required_baselines": list(ALL_BASELINE_NAMES),
        "neural": neural_res,
    }
    if gate_cal is not None:
        report["abstention_calibration"] = gate_cal

    if args.compare_baselines:
        full_corpus = list(theorems) + list(defs)
        baselines = {
            "bm25": BM25Finder(full_corpus, tactic_meta_constants=tactic_meta_set),
            "name_match": NameMatchFinder(full_corpus, tactic_meta_constants=tactic_meta_set),
            "hybrid_bm25_name": HybridBM25NameFinder(full_corpus, tactic_meta_constants=tactic_meta_set),
            "two_step_search": TwoStepSearchFinder(full_corpus, tactic_meta_constants=tactic_meta_set),
            "most_used": MostUsedFinder(full_corpus, tactic_meta_constants=tactic_meta_set),
            "same_file_top10": SameFileTop10Finder(
                full_corpus,
                earlier_theorems=goals,
                tactic_meta_constants=tactic_meta_set,
            ),
        }
        base_reports: dict[str, Any] = {}
        mods = neural_res["evaluated_modules"]
        distinct_mods = len(set(mods))
        for bname, bfinder in baselines.items():
            bres = evaluate_finder(
                bfinder,
                goals,
                k=args.k,
                tactic_meta_constants=tactic_meta_set,
            )
            entry: dict[str, Any] = {
                "mean_recall_at_k": bres["mean_recall_at_k"],
                "mean_mrr": bres["mean_mrr"],
                "legacy_unfiltered_mean_recall_at_k": bres["legacy_unfiltered_mean_recall_at_k"],
                "legacy_unfiltered_n_goals": bres["legacy_unfiltered_n_goals"],
            }
            if neural_res["n_goals"] > 0 and len(bres["per_goal_recall"]) == len(neural_res["per_goal_recall"]):
                entry["paired_bootstrap_ci"] = paired_bootstrap_ci(
                    neural_res["per_goal_recall"],
                    bres["per_goal_recall"],
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
                if distinct_mods >= 2:
                    entry["module_clustered_ci"] = module_clustered_bootstrap_ci(
                        neural_res["per_goal_recall"],
                        bres["per_goal_recall"],
                        mods,
                        n_boot=args.n_boot,
                        seed=args.seed + 100,
                    )
            base_reports[bname] = entry
        report["baselines"] = base_reports

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(text, context="r8_teach_models_eval_report")
    if args.out_json is not None:
        _atomic_write_text(args.out_json, text)
    print(text)
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    theorems, _defs, _haves = load_teach_dataset(
        args.data_dir,
        include_haves=False,
        validate_records=True,
    )
    tactic_meta_set = load_tactic_meta_constants_from_dir(args.data_dir)
    goals = load_jsonl_records(args.goals_jsonl)
    finder = NeuralPremiseFinder.from_checkpoint(
        args.checkpoint,
        theorems,
        device=args.device,
        tactic_meta_constants=tactic_meta_set,
        expected_snapshot_commit=args.snapshot_commit,
    )
    gate: AbstentionGate | None = None
    if args.abstention_thresholds_json is not None:
        t_raw = json.loads(args.abstention_thresholds_json.read_text(encoding="utf-8"))
        thr = AbstentionThresholds(
            min_physproof_or_tauceti_const_fraction=float(
                t_raw.get("min_physproof_or_tauceti_const_fraction", 0.05)
            ),
            min_confidence=float(t_raw.get("min_confidence", 0.10)),
        )
        gate = AbstentionGate(finder, thresholds=thr)

    rows: list[str] = []
    for g_raw in goals:
        g = coerce_goal_record(g_raw)
        if gate is not None:
            dec = gate.decide(g, k=args.k)
            obj = {
                "goal_id": g.goal_id,
                "abstained": dec.abstained,
                "reasons": list(dec.reasons),
                "ranked": [[n, s] for n, s in dec.ranked],
            }
        else:
            ranked = finder.rank(g, k=args.k)
            obj = {
                "goal_id": g.goal_id,
                "abstained": len(ranked) == 0,
                "reasons": [] if ranked else ["no_candidates"],
                "ranked": [[n, s] for n, s in ranked],
            }
        line = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        assert_zero_pii(line, context=f"score:{g.goal_id}")
        rows.append(line)

    out_text = "\n".join(rows) + ("\n" if rows else "")
    if args.out_jsonl is not None:
        _atomic_write_text(args.out_jsonl, out_text)
    else:
        sys.stdout.write(out_text)
    return 0


def _cmd_check_guards(args: argparse.Namespace) -> int:
    src_report = assert_from_scratch_source_clean(
        Path(__file__).read_text(encoding="utf-8"),
        context="campaigns/r8_teach_models.py",
    )
    out: dict[str, Any] = {
        "schema": SCHEMA_R8_TEACH_MODELS,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "is_prover_model": IS_PROVER_MODEL,
        "max_params": MAX_PARAMS,
        "torch_available": is_torch_available(),
        "source_ast_guard": src_report,
    }
    if args.checkpoint is not None:
        if args.checkpoint.suffix == ".json":
            meta = json.loads(args.checkpoint.read_text(encoding="utf-8"))
            out["checkpoint_guard"] = assert_from_scratch_checkpoint_guard(meta)
        else:
            loaded = load_checkpoint(args.checkpoint, device="cpu")
            out["checkpoint_guard"] = {
                "ok": True,
                "arch": loaded["metadata"]["arch"],
                "param_count": loaded["metadata"]["param_count"],
                "vocab_sha256": loaded["metadata"]["vocab_sha256"],
            }
    text = json.dumps(out, indent=2, sort_keys=True)
    assert_zero_pii(text, context="check_guards")
    print(text)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 8 TEACH-3 from-scratch <=10M neural premise finders (GNN + Transformer)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train from-scratch GNN or Transformer premise finder")
    p_tr.add_argument("--arch", required=True, choices=SUPPORTED_ARCHS)
    p_tr.add_argument("--data-dir", type=Path, required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--steps", type=int, default=None, help="Optional exact optimizer step cap")
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-2)
    p_tr.add_argument("--hard-negatives", type=int, default=4)
    p_tr.add_argument("--val-fraction", type=float, default=0.1)
    p_tr.add_argument("--seed", type=int, default=20270101)
    p_tr.add_argument("--anonymized", action="store_true")
    p_tr.add_argument("--generation", default="G1", choices=SUPPORTED_GENERATIONS)
    p_tr.add_argument("--extra-train-jsonl", type=Path, action="append", default=[])
    p_tr.add_argument("--t3-eval-manifest", type=Path, default=None)
    p_tr.add_argument("--parity-reference-summary", type=Path, default=None)
    p_tr.add_argument("--max-extra-theorems", type=int, default=None)
    p_tr.add_argument("--max-extra-haves", type=int, default=None)
    p_tr.add_argument("--cumulative-added-theorems", type=int, default=None)
    p_tr.add_argument("--allow-small-smoke-generation", action="store_true")
    p_tr.add_argument("--resume", type=Path, default=None)
    p_tr.add_argument("--init-from", type=Path, default=None)
    p_tr.add_argument("--ckpt-every", type=int, default=200)
    p_tr.add_argument("--max-minutes", type=float, default=None)
    p_tr.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p_tr.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_tr.add_argument("--include-haves", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--overfit-train", action="store_true")
    p_tr.add_argument("--d-model", type=int, default=192)
    p_tr.add_argument("--emb-dim", type=int, default=128)
    p_tr.add_argument("--num-layers", type=int, default=None)
    p_tr.add_argument("--num-bases", type=int, default=6)
    p_tr.add_argument("--n-heads", type=int, default=4)
    p_tr.add_argument("--d-ff", type=int, default=576)
    p_tr.add_argument("--dropout", type=float, default=0.1)
    p_tr.add_argument("--max-vocab-size", type=int, default=16_384)
    p_tr.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_EXPR_NODES)
    p_tr.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)

    p_ev = sub.add_parser("eval", help="Evaluate a trained checkpoint on goals (+ optional baselines)")
    p_ev.add_argument("--checkpoint", type=Path, required=True)
    p_ev.add_argument("--data-dir", type=Path, required=True)
    p_ev.add_argument("--goals-jsonl", type=Path, default=None)
    p_ev.add_argument("--k", type=int, default=10)
    p_ev.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p_ev.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_ev.add_argument("--compare-baselines", action="store_true")
    p_ev.add_argument("--abstention-practice-jsonl", type=Path, default=None)
    p_ev.add_argument("--n-boot", type=int, default=10000)
    p_ev.add_argument("--seed", type=int, default=20270101)
    p_ev.add_argument("--out-json", type=Path, default=None)

    p_sc = sub.add_parser("score", help="Score goals JSONL for downstream blind proving exam")
    p_sc.add_argument("--checkpoint", type=Path, required=True)
    p_sc.add_argument("--data-dir", type=Path, required=True)
    p_sc.add_argument("--goals-jsonl", type=Path, required=True)
    p_sc.add_argument("--k", type=int, default=10)
    p_sc.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p_sc.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_sc.add_argument("--abstention-thresholds-json", type=Path, default=None)
    p_sc.add_argument("--out-jsonl", type=Path, default=None)

    p_cg = sub.add_parser("check-guards", help="Run pure-stdlib AST and checkpoint M5 guards")
    p_cg.add_argument("--checkpoint", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd == "train":
        return _cmd_train(args)
    if args.cmd == "eval":
        return _cmd_eval(args)
    if args.cmd == "score":
        return _cmd_score(args)
    if args.cmd == "check-guards":
        return _cmd_check_guards(args)
    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
