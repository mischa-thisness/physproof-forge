#!/usr/bin/env python3
"""Fail-Closed Gate-0 Guard for FORGE-3 40-Goal Hash-Locked Benchmark (`guards/benchmark40_guard.py`).

Pure Python >= 3.10 standard-library module (`dependencies = []`, `KERNEL_AUTHORITY == 0`).

Enforces anti-Goodhart and split-isolation invariants on the 40-goal graded unseen
Lean 4 benchmark mined from individually written (not script-generated) `PhysProof` lemmas committed after 2026-12-01:
  1. Exact cardinality (`len(goals) == 40`), distinct source files (`40/40`), and
     balanced graded difficulty tiers (`10 easy / 10 medium / 10 hard / 10 frontier`);
  2. Verified post-2026-12-01 provenance (`source_commit_date` and `first_proved_date`
     strictly within `2026-12-01..2026-12-30`, valid 40-hex commit SHAs, non-ThirdParty
     individually written `PhysProof/**/*.lean` paths);
  3. Zero proof leakage (`proof_stripped == True`, top-level proof body strictly `sorry`
     with zero leaked tactics, no forbidden proof/hint fields, no self-module import,
     no definitions/proofs smuggled in `context_lines`, no escape hatches or vacuity);
  4. Zero overlap with existing `physproof-forge` benchmarks (24 `BENCHMARK_TARGETS`,
     8 `WAVE2_FRONTIER_TARGETS`, 8 FORGE-1 unseen H2H targets, 5 canonical closed-loop
     / Wave-1 targets);
  5. Deterministic hash-locked `20 practice / 20 held_out_test` split via
     `SHA-256(f"{SPLIT_SALT}:{goal_id}")` stratified `5/5` per difficulty tier, plus
     frozen `MANIFEST_SHA256`, `PRACTICE_SPLIT_SHA256`, and `HELD_OUT_SPLIT_SHA256`;
  6. Fail-closed `HeldOutSplitLeakageError` blocking any write of `held_out_test`
     goal IDs, theorem names, or split hashes into `SimLedger`, training data,
     rule-mining caches, or prompt-tuning caches.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

SCHEMA_BENCHMARK40: str = "physproof-forge3-benchmark40/v1"
KERNEL_AUTHORITY: int = 0

SPLIT_SALT: str = "physproof-forge3-benchmark40-split/v1"
REQUIRED_GOAL_COUNT: int = 40
REQUIRED_PRACTICE_COUNT: int = 20
REQUIRED_HELD_OUT_COUNT: int = 20
ALLOWED_DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard", "frontier")
REQUIRED_PER_DIFFICULTY: int = 10
REQUIRED_PER_DIFFICULTY_SPLIT: int = 5
ALLOWED_TIERS: frozenset[str] = frozenset({"zero_axiom", "standard"})

MIN_COMMIT_DATE: str = "2026-12-01"
MAX_COMMIT_DATE: str = "2026-12-30"
SOURCE_CORPUS_COMMIT_SHA: str = "724be9e45420b96b355e26889b26f1f7dc8df1ee"

# Frozen digests for `forge/benchmark40_manifest.json` (40/40 verified in stock Lean v4.37.0).
MANIFEST_SHA256: str = "217995625affc18635f81d5501c26c412cb444fb8ef17db404f53e8839c28571"
PRACTICE_SPLIT_SHA256: str = "18e021f367c740d7f2c8edcfd6d6f019ae118ed45ca54356912e962c49a83a60"
HELD_OUT_SPLIT_SHA256: str = "376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7"

# Existing benchmark IDs across `physproof-forge` (must remain strictly disjoint from FORGE-3).
EXCLUDED_EXISTING_BENCHMARK_IDS: frozenset[str] = frozenset(
    {
        # 24 `forge.prover_swarm.BENCHMARK_TARGETS`
        "p15_gram_3x3_sylvester_cert",
        "p15_gram_bilinear_monotone",
        "p15_gram_2x2_cauchy_eq_nat",
        "p15_gram_diag_dom_nat",
        "q411_crown_interval_sound",
        "q411_crown_affine_compose",
        "q411_crown_relu_quad_bound",
        "q411_fixed_point_scale_cert",
        "p5_symplectic_shear_add",
        "p5_symplectic_area_bilinear",
        "p5_harmonic_energy_expand",
        "p61_mersenne_fold_step",
        "mlkem_q3329_ntt_root",
        "p82_pilab_mediant_left",
        "qi_hilbert_parallelogram_law",
        "qi_hilbert_cauchy_schwarz_sq",
        "qi_hilbert_polarization_real",
        "qi_gibbs_kl_scalar_ineq",
        "qi_binary_entropy_term_nonneg",
        "analysis_exp_linear_lower",
        "analysis_am_gm_sqrt_bound",
        "analysis_sin_cos_half_bound",
        "qi_matrix_commutator_trace_zero",
        "analysis_peter_paul_young",
        # 8 `campaigns.physproof_bench_arena.WAVE2_FRONTIER_TARGETS`
        "frontier_soundness_cantor_diag_sep",
        "frontier_grid_cauchy_schwarz_2d_nat",
        "frontier_causet_diamond_vol_nat",
        "frontier_ym_plaquette_chebyshev_nat",
        "frontier_rg_uv_stability_step",
        "frontier_thermo_exp_tail_cauchy",
        "frontier_os_semigroup_decay_bound",
        "frontier_wightman_os_spectral_decay",
        # 8 FORGE-1 unseen head-to-head targets (`r6-forge1-h2h-unseen-v1`)
        "unseen_cic0_weighted_am_gm_nat",
        "unseen_cic0_cube_sum_bound_nat",
        "unseen_cic0_lagrange_3d_cross_nat",
        "unseen_cic0_chebyshev_3term_nat",
        "unseen_std_spectral_exp_conv_bound",
        "unseen_std_kl_pinsker_log_sum_two",
        "unseen_std_hilbert_bergstrom_norm_sq",
        "unseen_std_matrix_frobenius_cauchy_sq",
        # 5 canonical lifted closed-loop & Wave-1/2 control test cases
        "duffing2d",
        "quadrotor6d",
        "cartpole4d",
        "maglev16d",
        "orbital20d",
    }
)

FORBIDDEN_GOAL_KEYS: frozenset[str] = frozenset(
    {
        "proof_body",
        "proof_code",
        "proof_hint",
        "proof_hints",
        "tactic_hints",
        "solution",
        "original_proof",
        "reference_proof",
    }
)

_EXCLUDED_SOURCE_PREFIXES: tuple[str, ...] = (
    "PhysProof/ThirdParty/",
    "PhysProof/Validation/",
    "PhysProof/Util/",
    "PhysProof/Axioms/",
    "PhysProof/Targets/NeuralControl/",
    "PhysProof/Targets/TheoryCerts/",
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DECL_START_RE = re.compile(r"^(?:noncomputable\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b")
_SAFE_CONTEXT_LINE_RE = re.compile(
    r"^(?:namespace\s+[A-Za-z_][A-Za-z0-9_.]*|open(?:\s+scoped)?\s+[A-Za-z0-9_.()\s]+)$"
)
_FORBIDDEN_ESCAPE_HATCH_RE = re.compile(
    r"\b(?:axiom|admit|native_decide|bv_decide|unsafe|implemented_by|csimp|prelude|debug\.skipKernelTC)\b"
    r"|@\[extern\]"
)
_VACUOUS_HYP_OR_CONCL_RE = re.compile(
    r"[\(\{]\s*[A-Za-z0-9_']+\s*:\s*(?:False|0\s*<\s*0|1\s*=\s*0|0\s*=\s*1)\s*[\)\}]"
    r"|:\s*True\s*$"
)
_BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")


class Benchmark40GuardError(ValueError):
    """Base fail-closed exception for FORGE-3 benchmark integrity violations."""


class HeldOutSplitLeakageError(Benchmark40GuardError):
    """Fail-closed exception raised when any held-out test goal leaks into SIM/training/tuning caches."""


class ProofLeakageError(Benchmark40GuardError):
    """Fail-closed exception raised when proof bodies, hints, or self-imports leak into a benchmark goal."""


class ManifestIntegrityError(Benchmark40GuardError):
    """Fail-closed exception raised on manifest hash, split hash, count, or provenance mismatch."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_lean_comments(code: str) -> str:
    no_block = _BLOCK_COMMENT_RE.sub("", code)
    return _LINE_COMMENT_RE.sub("", no_block)


def _find_top_level_assign(text: str) -> int:
    """Locate the top-level `:=` of a Lean theorem/lemma, skipping `let ... :=` and nested delimiters."""
    depth = 0
    in_let = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if text[i : i + 4] == "let " and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                in_let += 1
                i += 4
                continue
            if text[i : i + 2] == ":=":
                if in_let > 0:
                    in_let -= 1
                    i += 2
                    continue
                return i
        i += 1
    return -1


def compute_goal_split_hash(goal_id: str, *, split_salt: str = SPLIT_SALT) -> str:
    """Compute the deterministic split hash `SHA-256(f"{split_salt}:{goal_id}")`."""
    if not isinstance(goal_id, str) or not goal_id.strip():
        raise ManifestIntegrityError(f"goal_id must be a non-empty string, got {goal_id!r}")
    if not isinstance(split_salt, str) or not split_salt.strip():
        raise ManifestIntegrityError(f"split_salt must be a non-empty string, got {split_salt!r}")
    return _sha256_text(f"{split_salt.strip()}:{goal_id.strip()}")


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over the manifest payload excluding `manifest_sha256`."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return _sha256_text(canonical)


def assign_hash_locked_split(
    goals: Sequence[Mapping[str, Any]],
    *,
    split_salt: str = SPLIT_SALT,
) -> dict[str, Any]:
    """Deterministically partition 40 goals into `20 practice / 20 held_out_test` via `SHA-256(salt:goal_id)`.

    Stratified across the 4 difficulty tiers (`5 practice / 5 held_out_test` per tier),
    ordered within each tier strictly by `(SHA-256(f"{split_salt}:{goal_id}"), goal_id)`.
    """
    if len(goals) != REQUIRED_GOAL_COUNT:
        raise ManifestIntegrityError(
            f"Expected exactly {REQUIRED_GOAL_COUNT} goals for hash-locked split, got {len(goals)}."
        )

    by_diff: dict[str, list[tuple[str, str]]] = {d: [] for d in ALLOWED_DIFFICULTIES}
    seen_ids: set[str] = set()
    hash_by_id: dict[str, str] = {}

    for g in goals:
        gid = str(g.get("goal_id", "")).strip()
        diff = str(g.get("difficulty", "")).strip()
        if not gid:
            raise ManifestIntegrityError("Goal missing non-empty goal_id.")
        if gid in seen_ids:
            raise ManifestIntegrityError(f"Duplicate goal_id {gid!r} in benchmark40.")
        if diff not in by_diff:
            raise ManifestIntegrityError(f"Invalid difficulty {diff!r} for goal {gid!r}.")
        seen_ids.add(gid)
        h = compute_goal_split_hash(gid, split_salt=split_salt)
        hash_by_id[gid] = h
        by_diff[diff].append((h, gid))

    split_by_id: dict[str, str] = {}
    practice_ids: list[str] = []
    held_out_ids: list[str] = []
    per_difficulty_counts: dict[str, dict[str, int]] = {}

    for diff in ALLOWED_DIFFICULTIES:
        items = sorted(by_diff[diff], key=lambda pair: (pair[0], pair[1]))
        if len(items) != REQUIRED_PER_DIFFICULTY:
            raise ManifestIntegrityError(
                f"Difficulty tier {diff!r} requires exactly {REQUIRED_PER_DIFFICULTY} goals, got {len(items)}."
            )
        p_tier = [gid for _, gid in items[:REQUIRED_PER_DIFFICULTY_SPLIT]]
        h_tier = [gid for _, gid in items[REQUIRED_PER_DIFFICULTY_SPLIT:]]
        for gid in p_tier:
            split_by_id[gid] = "practice"
            practice_ids.append(gid)
        for gid in h_tier:
            split_by_id[gid] = "held_out_test"
            held_out_ids.append(gid)
        per_difficulty_counts[diff] = {
            "practice": len(p_tier),
            "held_out_test": len(h_tier),
            "total": len(items),
        }

    practice_sorted = tuple(sorted(practice_ids))
    held_out_sorted = tuple(sorted(held_out_ids))
    practice_sha = _sha256_text(json.dumps(list(practice_sorted), separators=(",", ":")))
    heldout_sha = _sha256_text(json.dumps(list(held_out_sorted), separators=(",", ":")))

    return {
        "split_salt": split_salt,
        "practice_ids": practice_sorted,
        "held_out_test_ids": held_out_sorted,
        "split_by_id": split_by_id,
        "hash_by_id": hash_by_id,
        "practice_split_sha256": practice_sha,
        "heldout_split_sha256": heldout_sha,
        "per_difficulty_counts": per_difficulty_counts,
    }


def assert_proof_stripped_and_clean(goal: Mapping[str, Any]) -> None:
    """Fail-closed check ensuring zero proof leakage, zero self-imports, and non-vacuous statement."""
    gid = str(goal.get("goal_id", "<unknown>"))

    if goal.get("proof_stripped") is not True:
        raise ProofLeakageError(
            f"Goal {gid!r} failed proof-stripping check: proof_stripped must be True."
        )

    leaked_keys = sorted(k for k in goal.keys() if k in FORBIDDEN_GOAL_KEYS)
    if leaked_keys:
        raise ProofLeakageError(
            f"Goal {gid!r} contains forbidden proof/hint field(s): {leaked_keys}."
        )

    stmt = goal.get("statement_code")
    if not isinstance(stmt, str) or not stmt.strip():
        raise ProofLeakageError(f"Goal {gid!r} has missing or empty statement_code.")

    cleaned = _strip_lean_comments(stmt).strip()
    m_decl = _DECL_START_RE.match(cleaned)
    if not m_decl:
        raise ProofLeakageError(
            f"Goal {gid!r} statement_code must begin with a theorem/lemma declaration."
        )

    expected_thm = str(goal.get("theorem_name", "")).strip()
    if expected_thm and m_decl.group(1) != expected_thm:
        raise ProofLeakageError(
            f"Goal {gid!r} theorem_name mismatch: declared {m_decl.group(1)!r} vs recorded {expected_thm!r}."
        )

    if _FORBIDDEN_ESCAPE_HATCH_RE.search(cleaned):
        raise ProofLeakageError(
            f"Goal {gid!r} contains forbidden Lean escape hatch or axiom keyword in statement_code."
        )

    assign_idx = _find_top_level_assign(cleaned)
    if assign_idx < 0:
        raise ProofLeakageError(
            f"Goal {gid!r} statement_code must terminate with stripped `:= by sorry`."
        )

    header = cleaned[:assign_idx].strip()
    body_tokens = cleaned[assign_idx + 2 :].split()
    if body_tokens not in (["by", "sorry"], ["sorry"]):
        raise ProofLeakageError(
            f"Goal {gid!r} leaks non-sorry proof body tokens after ':=': {body_tokens[:8]!r}."
        )

    if _VACUOUS_HYP_OR_CONCL_RE.search(header):
        raise ProofLeakageError(
            f"Goal {gid!r} failed non-vacuity check: degenerate premise or `: True` conclusion detected."
        )

    source_module = str(goal.get("source_module", "")).strip()
    imports = goal.get("imports")
    if not isinstance(imports, Sequence) or isinstance(imports, (str, bytes)):
        raise ProofLeakageError(f"Goal {gid!r} imports must be a sequence of module names.")
    for imp in imports:
        imp_s = str(imp).strip()
        if not imp_s:
            raise ProofLeakageError(f"Goal {gid!r} contains empty import entry.")
        if source_module and imp_s == source_module:
            raise ProofLeakageError(
                f"Goal {gid!r} imports its own source_module {source_module!r} (trivial proof leakage)."
            )
        if imp_s.startswith("PhysProof.Validation."):
            raise ProofLeakageError(
                f"Goal {gid!r} imports forbidden validation module {imp_s!r}."
            )

    context_lines = goal.get("context_lines", ())
    if not isinstance(context_lines, Sequence) or isinstance(context_lines, (str, bytes)):
        raise ProofLeakageError(f"Goal {gid!r} context_lines must be a sequence of safe directives.")
    for cl in context_lines:
        cl_s = str(cl).strip()
        if ":=" in cl_s or not _SAFE_CONTEXT_LINE_RE.match(cl_s):
            raise ProofLeakageError(
                f"Goal {gid!r} context_lines contains unsafe or proof-carrying directive: {cl_s!r}."
            )


def assert_post_dec1_provenance(goal: Mapping[str, Any]) -> None:
    """Fail-closed provenance check: individually written in PhysProof with commit dates in 2026-12-01..2026-12-30."""
    gid = str(goal.get("goal_id", "<unknown>"))

    for sha_field in ("source_commit_sha", "first_proved_commit_sha"):
        sha_val = str(goal.get(sha_field, "")).strip()
        if not _HEX40_RE.match(sha_val):
            raise ManifestIntegrityError(
                f"Goal {gid!r} has invalid 40-hex {sha_field}: {sha_val!r}."
            )

    for date_field in ("source_commit_date", "first_proved_date"):
        d_val = str(goal.get(date_field, "")).strip()
        if not _ISO_DATE_RE.match(d_val) or d_val < MIN_COMMIT_DATE or d_val > MAX_COMMIT_DATE:
            raise ManifestIntegrityError(
                f"Goal {gid!r} {date_field}={d_val!r} outside required window "
                f"[{MIN_COMMIT_DATE}, {MAX_COMMIT_DATE}]."
            )

    src_file = str(goal.get("source_file", "")).strip()
    if (
        not src_file.startswith("PhysProof/")
        or not src_file.endswith(".lean")
        or ".." in src_file.split("/")
        or src_file.startswith(_EXCLUDED_SOURCE_PREFIXES)
    ):
        raise ManifestIntegrityError(
            f"Goal {gid!r} source_file {src_file!r} is outside allowed hand-proved PhysProof paths."
        )

    pl = goal.get("original_proof_lines")
    if isinstance(pl, bool) or not isinstance(pl, int) or pl < 2:
        raise ManifestIntegrityError(
            f"Goal {gid!r} original_proof_lines must be an integer >= 2, got {pl!r}."
        )

    rationale = str(goal.get("difficulty_rationale", "")).strip()
    if not rationale:
        raise ManifestIntegrityError(f"Goal {gid!r} missing non-empty difficulty_rationale.")

    tier = str(goal.get("tier", "")).strip()
    if tier not in ALLOWED_TIERS:
        raise ManifestIntegrityError(f"Goal {gid!r} has invalid tier {tier!r}.")


def assert_no_existing_benchmark_overlap(
    goals: Sequence[Mapping[str, Any]],
    *,
    excluded_ids: frozenset[str] = EXCLUDED_EXISTING_BENCHMARK_IDS,
) -> None:
    """Reject any overlap between FORGE-3 goals and existing `physproof-forge` benchmarks."""
    overlaps: list[str] = []
    for g in goals:
        gid = str(g.get("goal_id", "")).strip()
        thm = str(g.get("theorem_name", "")).strip()
        if gid in excluded_ids:
            overlaps.append(gid)
        if thm in excluded_ids:
            overlaps.append(thm)
    if overlaps:
        raise ManifestIntegrityError(
            f"FORGE-3 benchmark overlaps existing benchmark ID(s): {sorted(set(overlaps))}."
        )


def assert_benchmark40_manifest_valid(
    manifest: Mapping[str, Any],
    *,
    expected_manifest_sha256: str | None = MANIFEST_SHA256,
    expected_practice_sha256: str | None = PRACTICE_SPLIT_SHA256,
    expected_heldout_sha256: str | None = HELD_OUT_SPLIT_SHA256,
) -> dict[str, Any]:
    """Run all fail-closed Gate-0 integrity checks on a FORGE-3 benchmark manifest."""
    if not isinstance(manifest, Mapping):
        raise ManifestIntegrityError("Manifest must be a mapping.")
    if manifest.get("schema") != SCHEMA_BENCHMARK40:
        raise ManifestIntegrityError(
            f"Invalid benchmark40 schema: expected {SCHEMA_BENCHMARK40!r}, got {manifest.get('schema')!r}."
        )
    if manifest.get("kernel_authority") != KERNEL_AUTHORITY:
        raise ManifestIntegrityError(
            f"Constitutional invariant violated: kernel_authority must remain {KERNEL_AUTHORITY}."
        )

    split_salt = str(manifest.get("split_salt", "")).strip()
    if split_salt != SPLIT_SALT:
        raise ManifestIntegrityError(
            f"Split salt mismatch: expected {SPLIT_SALT!r}, got {split_salt!r}."
        )

    goals = manifest.get("goals")
    if not isinstance(goals, Sequence) or isinstance(goals, (str, bytes)):
        raise ManifestIntegrityError("Manifest goals must be a sequence.")
    if len(goals) != REQUIRED_GOAL_COUNT:
        raise ManifestIntegrityError(
            f"Manifest must contain exactly {REQUIRED_GOAL_COUNT} goals, got {len(goals)}."
        )

    seen_files: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for g in goals:
        if not isinstance(g, Mapping):
            raise ManifestIntegrityError("Each goal entry must be a mapping.")
        assert_proof_stripped_and_clean(g)
        assert_post_dec1_provenance(g)
        sf = str(g["source_file"])
        tn = str(g["theorem_name"])
        if sf in seen_files:
            raise ManifestIntegrityError(f"Duplicate source_file {sf!r} (40 distinct files required).")
        seen_files.add(sf)
        if (sf, tn) in seen_pairs:
            raise ManifestIntegrityError(f"Duplicate (source_file, theorem_name) pair {(sf, tn)!r}.")
        seen_pairs.add((sf, tn))

    assert_no_existing_benchmark_overlap(goals)

    recomputed = assign_hash_locked_split(goals, split_salt=split_salt)

    for g in goals:
        gid = str(g["goal_id"])
        expected_hash = recomputed["hash_by_id"][gid]
        if str(g.get("split_hash", "")) != expected_hash:
            raise ManifestIntegrityError(
                f"Goal {gid!r} split_hash mismatch: expected {expected_hash}, got {g.get('split_hash')!r}."
            )
        expected_split = recomputed["split_by_id"][gid]
        if str(g.get("split", "")) != expected_split:
            raise ManifestIntegrityError(
                f"Goal {gid!r} split mismatch: hash-locked split is {expected_split!r}, got {g.get('split')!r}."
            )

    if tuple(sorted(manifest.get("practice_ids") or ())) != recomputed["practice_ids"]:
        raise ManifestIntegrityError("Manifest practice_ids do not match deterministic hash-locked split.")
    if tuple(sorted(manifest.get("held_out_test_ids") or ())) != recomputed["held_out_test_ids"]:
        raise ManifestIntegrityError("Manifest held_out_test_ids do not match deterministic hash-locked split.")
    if len(recomputed["practice_ids"]) != REQUIRED_PRACTICE_COUNT:
        raise ManifestIntegrityError("Practice split must have exactly 20 goals.")
    if len(recomputed["held_out_test_ids"]) != REQUIRED_HELD_OUT_COUNT:
        raise ManifestIntegrityError("Held-out test split must have exactly 20 goals.")

    if str(manifest.get("practice_split_sha256", "")) != recomputed["practice_split_sha256"]:
        raise ManifestIntegrityError("Manifest practice_split_sha256 does not match recomputed digest.")
    if str(manifest.get("heldout_split_sha256", "")) != recomputed["heldout_split_sha256"]:
        raise ManifestIntegrityError("Manifest heldout_split_sha256 does not match recomputed digest.")

    if expected_practice_sha256 is not None and recomputed["practice_split_sha256"] != expected_practice_sha256:
        raise ManifestIntegrityError(
            f"Frozen PRACTICE_SPLIT_SHA256 mismatch: expected {expected_practice_sha256}, "
            f"got {recomputed['practice_split_sha256']}."
        )
    if expected_heldout_sha256 is not None and recomputed["heldout_split_sha256"] != expected_heldout_sha256:
        raise ManifestIntegrityError(
            f"Frozen HELD_OUT_SPLIT_SHA256 mismatch: expected {expected_heldout_sha256}, "
            f"got {recomputed['heldout_split_sha256']}."
        )

    recomputed_manifest_sha = compute_manifest_sha256(manifest)
    recorded_manifest_sha = str(manifest.get("manifest_sha256", ""))
    if not _HEX64_RE.match(recorded_manifest_sha) or recorded_manifest_sha != recomputed_manifest_sha:
        raise ManifestIntegrityError(
            f"Manifest SHA-256 mismatch: recorded={recorded_manifest_sha!r}, "
            f"recomputed={recomputed_manifest_sha!r}."
        )
    if expected_manifest_sha256 is not None and recomputed_manifest_sha != expected_manifest_sha256:
        raise ManifestIntegrityError(
            f"Frozen MANIFEST_SHA256 mismatch: expected {expected_manifest_sha256}, "
            f"got {recomputed_manifest_sha}."
        )

    serialized = json.dumps(dict(manifest), sort_keys=True, ensure_ascii=False)
    assert_zero_pii(serialized, context="benchmark40_manifest")

    return {
        "ok": True,
        "kernel_authority": KERNEL_AUTHORITY,
        "total_goals": len(goals),
        "practice_count": len(recomputed["practice_ids"]),
        "held_out_test_count": len(recomputed["held_out_test_ids"]),
        "manifest_sha256": recomputed_manifest_sha,
        "practice_split_sha256": recomputed["practice_split_sha256"],
        "heldout_split_sha256": recomputed["heldout_split_sha256"],
        "per_difficulty_counts": recomputed["per_difficulty_counts"],
    }


def _collect_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _collect_strings(k, out)
            _collect_strings(v, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_strings(item, out)


def assert_no_held_out_split_leakage(
    payload: Any,
    *,
    held_out_ids: Iterable[str],
    held_out_theorem_names: Iterable[str] = (),
    held_out_split_hashes: Iterable[str] = (),
    sink_name: str = "sim_ledger_or_tuning_cache",
) -> None:
    """Fail closed with `HeldOutSplitLeakageError` if ANY held-out test goal leaks into a cache/SIM payload."""
    ho_ids = sorted({str(x).strip() for x in held_out_ids if str(x).strip()})
    ho_thms = sorted({str(x).strip() for x in held_out_theorem_names if str(x).strip()})
    ho_hashes = sorted({str(x).strip().lower() for x in held_out_split_hashes if str(x).strip()})

    if not ho_ids:
        raise HeldOutSplitLeakageError(
            f"Refusing unguarded write to {sink_name}: held_out_ids set must be non-empty."
        )

    strings: list[str] = []
    _collect_strings(payload, strings)
    joined = "\n".join(strings)

    for hid in ho_ids:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(hid)}(?![A-Za-z0-9_])", joined):
            raise HeldOutSplitLeakageError(
                f"Held-out test goal ID {hid!r} BLOCKED from entering {sink_name}."
            )

    for thm in ho_thms:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(thm)}(?![A-Za-z0-9_])", joined):
            raise HeldOutSplitLeakageError(
                f"Held-out test theorem {thm!r} BLOCKED from entering {sink_name}."
            )

    joined_lower = joined.lower()
    for hval in ho_hashes:
        if hval in joined_lower:
            raise HeldOutSplitLeakageError(
                f"Held-out test split hash {hval[:16]}... BLOCKED from entering {sink_name}."
            )


def guard_practice_cache_write(
    payload: Any,
    *,
    manifest: Mapping[str, Any],
    sink_name: str = "tuning_cache",
) -> None:
    """Validate manifest integrity, block any held-out test leakage, and scrub PII before a cache/SIM write."""
    assert_benchmark40_manifest_valid(manifest)
    ho_ids: list[str] = []
    ho_thms: list[str] = []
    ho_hashes: list[str] = []
    for g in manifest["goals"]:
        if g["split"] == "held_out_test":
            ho_ids.append(str(g["goal_id"]))
            ho_thms.append(str(g["theorem_name"]))
            ho_hashes.append(str(g["split_hash"]))
    assert_no_held_out_split_leakage(
        payload,
        held_out_ids=ho_ids,
        held_out_theorem_names=ho_thms,
        held_out_split_hashes=ho_hashes,
        sink_name=sink_name,
    )
    assert_zero_pii(json.dumps(payload, sort_keys=True, default=str), context=f"benchmark40_write:{sink_name}")
