#!/usr/bin/env python3
"""FORGE-3 40-Goal Graded Unseen Benchmark & Closed Test-Split Loader (`forge/benchmark40.py`).

Pure Python >= 3.10 standard-library module (`dependencies = []`, `KERNEL_AUTHORITY == 0`).

Provides:
  1. Verified loading of `forge/benchmark40_manifest.json` (40 individually written
     post-2026-12-01 `PhysProof` lemmas across 40 distinct files and 19 areas,
     graded 10 Easy / 10 Medium / 10 Hard / 10 Frontier, 100% proof-stripped and
     typechecked in stock Lean v4.37.0);
  2. Closed-by-default held-out test split access (`get_practice_goals()` returns only
     the 20 practice goals; `get_held_out_test_goals()` raises `HeldOutSplitLeakageError`
     unless called with explicit `sealed_eval_ack=True` for blind read-only evaluation);
  3. Native `ProverTarget` conversion (`Benchmark40Goal.to_prover_target()`) and
     `SimLedger` firewall integration (`create_benchmark40_sim_ledger`,
     `safe_stage_practice_attempt`, `assert_sim_ledger_benchmark40_clean`) ensuring
     none of the 20 `held_out_test` goals can ever enter `SimLedger`, training data,
     rule-mining caches, or tuning prompts;
  4. Zero-PII CLI (`verify`, `summary`, `render-stub`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from forge.prover_swarm import ProverTarget, make_prover_target
from forge.sim_ledger import (
    SimLedger,
    StagedAttempt,
    StratifiedSplit,
    render_sim_for_optimizer,
)
from guards.benchmark40_guard import (
    ALLOWED_DIFFICULTIES,
    HELD_OUT_SPLIT_SHA256,
    KERNEL_AUTHORITY,
    MANIFEST_SHA256,
    PRACTICE_SPLIT_SHA256,
    SCHEMA_BENCHMARK40,
    SPLIT_SALT,
    HeldOutSplitLeakageError,
    assert_benchmark40_manifest_valid,
    assert_no_held_out_split_leakage,
    guard_practice_cache_write,
)
from guards.pple_receipt import assert_zero_pii

DEFAULT_MANIFEST_PATH: Path = Path(__file__).resolve().parent / "benchmark40_manifest.json"


@dataclass(frozen=True)
class Benchmark40Goal:
    """One proof-stripped post-Dec-1 `PhysProof` goal in the FORGE-3 40-goal benchmark."""

    goal_id: str
    split: str
    split_hash: str
    difficulty: str
    difficulty_rationale: str
    area: str
    tier: str
    source_commit_sha: str
    source_commit_date: str
    first_proved_commit_sha: str
    first_proved_date: str
    source_file: str
    source_module: str
    theorem_name: str
    original_proof_lines: int
    imports: tuple[str, ...]
    context_lines: tuple[str, ...]
    close_namespaces: tuple[str, ...]
    statement_code: str
    statement_header_sha256: str
    proof_stripped: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["imports"] = list(self.imports)
        d["context_lines"] = list(self.context_lines)
        d["close_namespaces"] = list(self.close_namespaces)
        return d

    def render_lean_stub(self) -> str:
        """Render the complete self-contained proof-stripped Lean 4 stub (`:= by sorry`)."""
        lines = [f"import {mod}" for mod in self.imports]
        if self.context_lines:
            lines.append("")
            lines.extend(self.context_lines)
        lines.append("")
        lines.append(self.statement_code)
        for ns in self.close_namespaces:
            lines.append(f"end {ns}")
        return "\n".join(lines) + "\n"

    def to_prover_target(self) -> ProverTarget:
        """Convert to a `forge.prover_swarm.ProverTarget` with matching pinned statement SHA-256."""
        return make_prover_target(
            target_id=self.goal_id,
            niche=self.area.lower().replace("/", "_"),
            tier=self.tier,
            imports=self.imports,
            statement_code=self.statement_code,
            frontier_cone=self.source_module,
            difficulty=self.difficulty,
        )


def _goal_from_mapping(row: Mapping[str, Any]) -> Benchmark40Goal:
    return Benchmark40Goal(
        goal_id=str(row["goal_id"]),
        split=str(row["split"]),
        split_hash=str(row["split_hash"]),
        difficulty=str(row["difficulty"]),
        difficulty_rationale=str(row["difficulty_rationale"]),
        area=str(row["area"]),
        tier=str(row["tier"]),
        source_commit_sha=str(row["source_commit_sha"]),
        source_commit_date=str(row["source_commit_date"]),
        first_proved_commit_sha=str(row["first_proved_commit_sha"]),
        first_proved_date=str(row["first_proved_date"]),
        source_file=str(row["source_file"]),
        source_module=str(row["source_module"]),
        theorem_name=str(row["theorem_name"]),
        original_proof_lines=int(row["original_proof_lines"]),
        imports=tuple(str(x) for x in row["imports"]),
        context_lines=tuple(str(x) for x in row.get("context_lines", ())),
        close_namespaces=tuple(str(x) for x in row.get("close_namespaces", ())),
        statement_code=str(row["statement_code"]),
        statement_header_sha256=str(row["statement_header_sha256"]),
        proof_stripped=bool(row["proof_stripped"]),
    )


def load_benchmark40_manifest(
    path: Path = DEFAULT_MANIFEST_PATH,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Load `forge/benchmark40_manifest.json` and enforce Gate-0 validation fail-closed."""
    raw = path.read_text(encoding="utf-8")
    doc = json.loads(raw)
    if verify:
        assert_benchmark40_manifest_valid(doc)
    return doc


def load_benchmark40_goals(
    path: Path = DEFAULT_MANIFEST_PATH,
    *,
    verify: bool = True,
) -> tuple[Benchmark40Goal, ...]:
    """Load all 40 verified `Benchmark40Goal` records."""
    manifest = load_benchmark40_manifest(path, verify=verify)
    return tuple(_goal_from_mapping(row) for row in manifest["goals"])


def get_practice_goals(
    *,
    path: Path = DEFAULT_MANIFEST_PATH,
    difficulty: str | None = None,
) -> tuple[Benchmark40Goal, ...]:
    """Return ONLY the 20 `practice` goals (safe default for engine tuning, prompts, and SIM)."""
    if difficulty is not None and difficulty not in ALLOWED_DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r}; expected one of {ALLOWED_DIFFICULTIES}.")
    goals = load_benchmark40_goals(path, verify=True)
    return tuple(
        g
        for g in goals
        if g.split == "practice" and (difficulty is None or g.difficulty == difficulty)
    )


def get_held_out_test_goals(
    *,
    sealed_eval_ack: bool = False,
    path: Path = DEFAULT_MANIFEST_PATH,
    difficulty: str | None = None,
) -> tuple[Benchmark40Goal, ...]:
    """Return the 20 closed `held_out_test` goals ONLY when `sealed_eval_ack=True` is explicitly passed.

    Fails closed with `HeldOutSplitLeakageError` by default so training, rule-mining,
    or prompt-tuning code cannot accidentally read the held-out half.
    """
    if sealed_eval_ack is not True:
        raise HeldOutSplitLeakageError(
            "Held-out test split is CLOSED by default (FORGE-3 anti-leakage gate). "
            "Pass sealed_eval_ack=True ONLY for blind read-only final evaluation (NEVER tuning/SIM)."
        )
    if difficulty is not None and difficulty not in ALLOWED_DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r}; expected one of {ALLOWED_DIFFICULTIES}.")
    goals = load_benchmark40_goals(path, verify=True)
    return tuple(
        g
        for g in goals
        if g.split == "held_out_test" and (difficulty is None or g.difficulty == difficulty)
    )


def create_benchmark40_sim_ledger(
    *,
    path: Path = DEFAULT_MANIFEST_PATH,
    carried_from: dict[str, Any] | None = None,
) -> tuple[SimLedger, StratifiedSplit]:
    """Create a `ForgeSIM` `SimLedger` hard-wired to the hash-locked `20 practice / 20 held_out_test` split.

    Registers BOTH the 20 held-out `goal_id`s AND their 20 `theorem_name`s as held-out
    inside `SimLedger` so neither identifier can leak into any SIM attempt or prompt.
    """
    manifest = load_benchmark40_manifest(path, verify=True)
    goals = tuple(_goal_from_mapping(row) for row in manifest["goals"])

    practice_ids = tuple(sorted(g.goal_id for g in goals if g.split == "practice"))
    held_out_ids = tuple(sorted(g.goal_id for g in goals if g.split == "held_out_test"))
    held_out_names = tuple(sorted(g.theorem_name for g in goals if g.split == "held_out_test"))

    stratum_counts: dict[str, dict[str, int]] = {}
    for diff in ALLOWED_DIFFICULTIES:
        p_cnt = sum(1 for g in goals if g.difficulty == diff and g.split == "practice")
        h_cnt = sum(1 for g in goals if g.difficulty == diff and g.split == "held_out_test")
        stratum_counts[diff] = {"evolve": p_cnt, "held_out": h_cnt, "total": p_cnt + h_cnt}

    split = StratifiedSplit(
        seed=SPLIT_SALT,
        evolve_ids=practice_ids,
        held_out_ids=held_out_ids,
        evolve_split_sha256=str(manifest["practice_split_sha256"]),
        heldout_split_sha256=str(manifest["heldout_split_sha256"]),
        stratum_counts=stratum_counts,
    )
    ledger = SimLedger(
        evolve_split_sha256=split.evolve_split_sha256,
        heldout_split_sha256=split.heldout_split_sha256,
        evolve_ids=practice_ids,
        held_out_ids=tuple(sorted(set(held_out_ids) | set(held_out_names))),
        carried_from=carried_from,
    )
    return ledger, split


def safe_stage_practice_attempt(
    ledger: SimLedger,
    *,
    root_cause: str,
    action_summary: str,
    predicted_targets: Sequence[str],
    touched_components: Sequence[str],
    table4_category: str,
    provenance: Mapping[str, Any],
    stratum: str = "medium",
    problem_id: str | None = None,
    baseline_passed_targets: Sequence[str] = (),
    attempt_mode: str = "additive",
    manifest: Mapping[str, Any] | None = None,
) -> StagedAttempt:
    """Guard a `SimLedger.stage_attempt` write against ANY FORGE-3 held-out test leakage."""
    mf = manifest if manifest is not None else load_benchmark40_manifest(verify=True)
    guard_practice_cache_write(
        {
            "root_cause": root_cause,
            "action_summary": action_summary,
            "predicted_targets": list(predicted_targets),
            "baseline_passed_targets": list(baseline_passed_targets),
            "provenance": dict(provenance),
        },
        manifest=mf,
        sink_name="SimLedger.stage_attempt",
    )
    return ledger.stage_attempt(
        root_cause=root_cause,
        action_summary=action_summary,
        predicted_targets=predicted_targets,
        touched_components=touched_components,
        table4_category=table4_category,
        provenance=provenance,
        stratum=stratum,
        problem_id=problem_id,
        baseline_passed_targets=baseline_passed_targets,
        attempt_mode=attempt_mode,
    )


def assert_sim_ledger_benchmark40_clean(
    ledger: SimLedger,
    *,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed with `HeldOutSplitLeakageError` if a `SimLedger` or its rendered prompt leaks any held-out goal."""
    mf = manifest if manifest is not None else load_benchmark40_manifest(verify=True)
    assert_benchmark40_manifest_valid(mf)
    ho_ids = [str(g["goal_id"]) for g in mf["goals"] if g["split"] == "held_out_test"]
    ho_thms = [str(g["theorem_name"]) for g in mf["goals"] if g["split"] == "held_out_test"]
    ho_hashes = [str(g["split_hash"]) for g in mf["goals"] if g["split"] == "held_out_test"]

    doc = ledger.to_dict()
    # Strip the intentionally stored one-way held_out_id_hashes field before scanning
    scan_payload = {k: v for k, v in doc.items() if k != "held_out_id_hashes"}
    assert_no_held_out_split_leakage(
        scan_payload,
        held_out_ids=ho_ids,
        held_out_theorem_names=ho_thms,
        held_out_split_hashes=ho_hashes,
        sink_name="SimLedger.state",
    )
    rendered = render_sim_for_optimizer(ledger, held_out_ids=ho_ids)
    assert_no_held_out_split_leakage(
        rendered,
        held_out_ids=ho_ids,
        held_out_theorem_names=ho_thms,
        held_out_split_hashes=ho_hashes,
        sink_name="SimLedger.optimizer_prompt",
    )


def build_public_summary(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Return a zero-PII public summary that keeps held-out test goal IDs sealed."""
    manifest = load_benchmark40_manifest(path, verify=True)
    verdict = assert_benchmark40_manifest_valid(manifest)
    goals = tuple(_goal_from_mapping(row) for row in manifest["goals"])
    areas = sorted({g.area for g in goals})
    tier_counts = {
        "zero_axiom": sum(1 for g in goals if g.tier == "zero_axiom"),
        "standard": sum(1 for g in goals if g.tier == "standard"),
    }
    summary = {
        "schema": SCHEMA_BENCHMARK40,
        "kernel_authority": KERNEL_AUTHORITY,
        "source_corpus_commit_sha": manifest["source_corpus_commit_sha"],
        "split_salt": SPLIT_SALT,
        "manifest_sha256": MANIFEST_SHA256,
        "practice_split_sha256": PRACTICE_SPLIT_SHA256,
        "heldout_split_sha256": HELD_OUT_SPLIT_SHA256,
        "total_goals": verdict["total_goals"],
        "practice_count": verdict["practice_count"],
        "held_out_test_count": verdict["held_out_test_count"],
        "held_out_test_closed": True,
        "distinct_source_files": len({g.source_file for g in goals}),
        "distinct_areas": len(areas),
        "areas": areas,
        "tier_counts": tier_counts,
        "per_difficulty_counts": verdict["per_difficulty_counts"],
        "practice_goal_ids": sorted(g.goal_id for g in goals if g.split == "practice"),
    }
    assert_zero_pii(json.dumps(summary, sort_keys=True), context="benchmark40_public_summary")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="FORGE-3 40-goal hash-locked unseen benchmark inspector (zero kernel authority, pure stdlib)."
    )
    ap.add_argument(
        "command",
        choices=("verify", "summary", "render-stub"),
        help="Command to execute",
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--goal-id", default="", help="Goal ID for render-stub")
    ap.add_argument(
        "--sealed-eval-ack",
        action="store_true",
        help="Explicit acknowledgement required to render a held_out_test goal stub",
    )
    args = ap.parse_args(argv)

    if args.command == "verify":
        manifest = load_benchmark40_manifest(args.manifest, verify=True)
        verdict = assert_benchmark40_manifest_valid(manifest)
        sys.stdout.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
        return 0

    if args.command == "summary":
        sys.stdout.write(json.dumps(build_public_summary(args.manifest), indent=2, sort_keys=True) + "\n")
        return 0

    if args.command == "render-stub":
        gid = args.goal_id.strip()
        if not gid:
            raise SystemExit("ERROR: --goal-id is required for render-stub")
        practice = {g.goal_id: g for g in get_practice_goals(path=args.manifest)}
        if gid in practice:
            sys.stdout.write(practice[gid].render_lean_stub())
            return 0
        held = {
            g.goal_id: g
            for g in get_held_out_test_goals(
                sealed_eval_ack=bool(args.sealed_eval_ack),
                path=args.manifest,
            )
        }
        if gid not in held:
            raise SystemExit(f"ERROR: unknown goal_id={gid!r}")
        sys.stdout.write(held[gid].render_lean_stub())
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
