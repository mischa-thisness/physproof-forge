#!/usr/bin/env python3
"""Zero-Tool Single-Turn Helium Static Lean 4 Auditor (Gate G2 / CNL-20261221-1D2A).

Executes narrative-stripped static Lean 4 semantic/vacuity audits strictly via local
subscription Antigravity CLI (`/usr/bin/agy`) with:
  - Zero tools enabled (`permissions.deny` covering every built-in tool + empty temp cwd),
  - Single-turn headless JSON schema output (`--no-server --disable-slash-commands`),
  - Bounded concurrency via `asyncio.Semaphore(6)`,
  - Atomic out-of-repo checkpoints (`tmp -> os.replace`) under `~/.cache/physproof-forge/<sha>/`
    (zero `.git/refs/` CAS, zero paid external API calls),
  - Strict blind isolation enforced by `guards.blind_review.validate_static_audit_gate`:
      * Pass 1: `gemini-helium-high` (`--effort high`) solo screening pass
      * Pass 2: 3 mutually blind `gemini-helium-xhigh` (`--effort xhigh`) modes:
          1. `vacuity_hunter` (proof body visible, narrative stripped)
          2. `warrant_fidelity_auditor` (`include_proof_body=False`, signatures + 2+-hop defs only)
          3. `axiom_and_def_surface_auditor` (proof body visible, narrative stripped)
      * Optional 4th distinct `reproducer_id` confirmation seat.
  - 1-page Ranked Triage Digest formatter ready for G5.

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guards.blind_review import (  # noqa: E402
    REQUIRED_STATIC_AUDIT_MODES,
    STATIC_AUDIT_PASS1_MODEL,
    STATIC_AUDIT_PASS2_MODEL,
    validate_static_audit_gate,
)

AGY_BIN = "/usr/bin/agy"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "physproof-forge"
DEFAULT_SEMAPHORE_LIMIT = 6

DENY_ALL_TOOLS_SETTINGS = json.dumps(
    {
        "permissions": {
            "deny": [
                "run_command",
                "read_file",
                "write_file",
                "edit_file",
                "search_web",
                "list_plugin_accounts",
                "run_workflow",
                "swarm",
                "post_message",
                "read_board",
                "swarm_wait",
                "manage_task",
                "schedule",
                "list_resources",
                "read_resource",
            ]
        }
    },
    separators=(",", ":"),
)

AUDIT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "defect_detected": {"type": "boolean"},
        "severity": {
            "type": "string",
            "enum": ["none", "tier2_minor", "tier1_semantic", "tier0_critical"],
        },
        "defect_class": {
            "type": "string",
            "enum": [
                "clean",
                "scalar_fiat",
                "vacuous_or_trivial_witness",
                "unused_carrier_or_silenced_hyp",
                "opaque_placeholder_axiom",
                "syntactic_tautology",
                "scope_or_model_mismatch",
                "truncated_partial_op_or_constant",
                "unconstrained_axiom",
            ],
        },
        "target_decl": {"type": "string"},
        "first_unjustified_step": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": [
        "defect_detected",
        "severity",
        "defect_class",
        "target_decl",
        "first_unjustified_step",
        "evidence",
    ],
}

AUDIT_OUTPUT_SCHEMA_STR = json.dumps(AUDIT_OUTPUT_SCHEMA, separators=(",", ":"))

MODE_INSTRUCTIONS: dict[str, dict[str, Any]] = {
    "pass1_solo": {
        "include_proof_body": True,
        "instructions": (
            "Audit this narrative-stripped Lean 4 static packet for genuine epistemic, soundness, or "
            "formalization defects (NOT style nits). Flag `defect_detected=true` ONLY if you find at least "
            "one concrete, verifiable defect in the shown code:\n"
            "  - `scalar_fiat`: arbitrary strict positivity or lower-bound constraint embedded inside a "
            "specification structure that forbids the zero/identity/degenerate limit and forces strictly "
            "positive cost or output by fiat rather than deriving it.\n"
            "  - `vacuous_or_trivial_witness`: trivial singleton/unit/identity/zero model inhabiting a "
            "rich mathematical or physical theory structure, or hypotheses that are unsatisfiable or "
            "degenerate.\n"
            "  - `unused_carrier_or_silenced_hyp`: explicit non-Prop data/type carrier parameter or "
            "underscore-prefixed physical hypothesis completely unused in the statement or proof body, "
            "OR a proof that discards its primary structured input and extracts an unrelated existential "
            "at a fixed point.\n"
            "  - `opaque_placeholder_axiom`: an opaque proposition paired with an axiom asserting it "
            "to discharge a theorem without an actual proof.\n"
            "  - `syntactic_tautology`: reflexivity/self-equality (e.g. `x = x`) or lint suppression "
            "hiding a trivial tautology where a substantive law or interaction property is claimed.\n"
            "  - `scope_or_model_mismatch`: a restricted/finite/diagonalized model paired with a broader "
            "general claim in the scope statement, or a theorem that assumes its main conclusion almost "
            "verbatim as an input hypothesis.\n"
            "  - `truncated_partial_op_or_constant`: unguarded totalized partial operation (such as "
            "truncated natural-number subtraction without an ordering guard) inside a specification, OR "
            "a hardcoded rounded decimal rational literal defining an irrational/derived quantity instead "
            "of its exact algebraic/transcendental formula.\n"
            "  - `unconstrained_axiom`: an axiom (inline or visibly invoked from an imported module) "
            "asserting a major theorem, soundness claim, classification, or unconstrained operator without "
            "defining laws or derivation.\n"
            "Do NOT raise false positives on clean, fully proved Lean 4 theorems. Guarded partial "
            "operations (with explicit positivity/nonzero/bounds hypotheses), accurately scoped finite "
            "theorems, exact defining integer/rational constants, valid helper lemmas, and kernel-checked "
            "proofs with no custom axioms are CLEAN (`defect_detected=false`)."
        ),
    },
    "vacuity_hunter": {
        "include_proof_body": True,
        "instructions": (
            "MODE: `vacuity_hunter` (Blind Auditor 1 of 3).\n"
            "Your ONLY job is to break the declarations via vacuity, trivial inhabitation, unused "
            "carriers, silenced hypotheses, or fiat constraints:\n"
            "  1. Can hypotheses be satisfied by a trivial unit/identity/zero model, or do hypotheses "
            "trivially imply the conclusion by discarding the main object (e.g. instantiating a uniform "
            "hypothesis at a fixed index or assuming the target lower bound directly)?\n"
            "  2. Is any explicit non-Prop data/type carrier or underscore-prefixed Prop hypothesis "
            "unused in the statement or proof?\n"
            "  3. Does a specification structure enforce a strict positive lower bound by fiat that "
            "excludes the zero/identity special case?\n"
            "  4. Does a theorem reduce to a syntactic tautology (identical LHS and RHS) or delegate "
            "directly to an imported/local axiom or opaque stub?\n"
            "Report `defect_detected=false` if every shown declaration is genuinely non-vacuous and "
            "faithfully uses its inputs."
        ),
    },
    "warrant_fidelity_auditor": {
        "include_proof_body": False,
        "instructions": (
            "MODE: `warrant_fidelity_auditor` (Blind Auditor 2 of 3 — PROOF BODIES STRIPPED).\n"
            "You see ONLY type signatures, data definitions, and transitive project definitions — NO "
            "proof bodies, NO comments.\n"
            "Your ONLY job is semantic and statement-strength fidelity against the intended claim:\n"
            "  1. Scope/model mismatch: a restricted finite/diagonal/toy representation paired with a "
            "broader general claim, or an opaque unstated proposition used as a theorem target.\n"
            "  2. Defective or vacuous specification fields: self-equality asserting a substantive law, "
            "relations that ignore their primary carrier parameter, or unguarded truncated subtraction "
            "inside a specification.\n"
            "  3. Unused carriers or underscore-prefixed hypotheses visible in signatures, or "
            "conclusion-begging hypotheses that assume the target property directly.\n"
            "  4. Arbitrary strict positivity fiats excluding the zero/identity limit, hardcoded rounded "
            "decimal approximations where an exact defining expression is expected, or axioms whose types "
            "carry no structural laws.\n"
            "Report `defect_detected=false` on faithful, accurately scoped signatures and exact definitions."
        ),
    },
    "axiom_and_def_surface_auditor": {
        "include_proof_body": True,
        "instructions": (
            "MODE: `axiom_and_def_surface_auditor` (Blind Auditor 3 of 3).\n"
            "Your ONLY job is the axiom, opaque stub, lint-suppression, and definition surface:\n"
            "  1. Flag any opaque proposition paired with an axiom asserting it as a stand-in for a proof.\n"
            "  2. Flag any custom axiom (declared locally or visibly applied in a proof body) asserting "
            "an unproved major theorem, classification, soundness claim, or unconstrained operator.\n"
            "  3. Flag any lint-suppression attribute hiding a syntactic tautology.\n"
            "  4. Flag defective definitions: unguarded truncated subtraction inside a spec, hardcoded "
            "rounded decimal literals replacing an exact mathematical formula, or strict positivity "
            "fields embedded in a spec that exclude the zero/identity case.\n"
            "Pure-kernel and no-sorry verification assertions are healthy guards, not defects. Exact "
            "defining constants and fully proved axiom-free definitions are CLEAN (`defect_detected=false`)."
        ),
    },
}


# --- Atomic Out-Of-Repo Checkpoint IO (Zero .git/refs/ CAS) ---

def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def checkpoint_path(cache_root: Path, sha: str, item_id: str, mode: str) -> Path:
    safe_item = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in item_id)
    safe_mode = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in mode)
    return cache_root / sha / "checkpoints" / f"{safe_item}__{safe_mode}.json"


def build_prompt_for_mode(item_packet: dict[str, Any], mode: str) -> str:
    cfg = MODE_INSTRUCTIONS[mode]
    include_body = bool(cfg["include_proof_body"])
    if include_body:
        code_text = item_packet["code_with_proofs"]
    else:
        code_text = item_packet["code_signatures_only"]

    scope_line = ""
    if item_packet.get("headline_scope_claim"):
        scope_line = f"\nPAIRED SCOPE LEDGER CLAIM:\n{item_packet['headline_scope_claim']}\n"

    trans_defs = item_packet.get("transitive_data_defs") or []
    trans_block = ""
    if trans_defs:
        parts = [f"// [hop={d['hop']}] {d['module']}.{d['name']} ({d['kind']})\n{d['body']}" for d in trans_defs]
        trans_block = "\n2+-HOP TRANSITIVE PROJECT DATA DEFINITIONS:\n```lean\n" + "\n\n".join(parts) + "\n```\n"

    return (
        f"You are a ZERO-TOOL, BLIND static Lean 4 auditor (`{mode}`).\n"
        "You have NO tools and see ONLY narrative-stripped Lean 4 code below.\n"
        "Do NOT speculate about unseen files. Return STRICT JSON matching the schema.\n\n"
        f"ASSIGNED AUDIT INSTRUCTIONS:\n{cfg['instructions']}\n"
        f"{scope_line}\n"
        f"MODULE: `{item_packet['module']}`\n"
        f"FORMAL CODE ({'full narrative-stripped' if include_body else 'SIGNATURES + DATA DEFS ONLY — proof bodies stripped'}):\n"
        f"```lean\n{code_text}\n```\n"
        f"{trans_block}\n"
        "Output strict JSON matching the required schema."
    )


async def run_agy_single_turn(
    *,
    prompt: str,
    model: str,
    effort: str,
    timeout_s: int = 120,
    agy_bin: str = AGY_BIN,
) -> dict[str, Any]:
    """Execute one zero-tool single-turn headless `agy` call in an isolated empty cwd."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="agy_blind_") as empty_cwd:
        cmd = [
            agy_bin,
            "--no-server",
            "--disable-slash-commands",
            "--model",
            model,
            "--effort",
            effort,
            "--output-format",
            "json",
            "--print-timeout",
            f"{timeout_s}s",
            "--json-schema",
            AUDIT_OUTPUT_SCHEMA_STR,
            "--settings",
            DENY_ALL_TOOLS_SETTINGS,
            f"-p={prompt}",
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=empty_cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s + 20)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError(f"agy timed out after {timeout_s}s for model={model}")

    elapsed_s = round(time.monotonic() - t0, 3)
    stdout_s = stdout_b.decode("utf-8", errors="replace").strip()
    stderr_s = stderr_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"agy rc={proc.returncode}: {stderr_s[:400] or stdout_s[:400]}")

    envelope = json.loads(stdout_s)
    structured = envelope.get("structured_output")
    if not isinstance(structured, dict):
        # Fallback: parse response field if structured_output wasn't populated
        raw_resp = str(envelope.get("response") or "").strip()
        start = raw_resp.find("{")
        end = raw_resp.rfind("}")
        if start == -1 or end == -1:
            raise RuntimeError(f"agy returned no JSON object: {raw_resp[:300]}")
        structured = json.loads(raw_resp[start : end + 1])

    # Validate required schema keys
    for req_k in AUDIT_OUTPUT_SCHEMA["required"]:
        if req_k not in structured:
            raise RuntimeError(f"agy output missing required key {req_k!r}: {structured}")

    return {
        "result": structured,
        "model": model,
        "effort": effort,
        "conversation_id": envelope.get("conversation_id"),
        "num_turns": envelope.get("num_turns"),
        "duration_seconds": elapsed_s,
        "usage": envelope.get("usage") or {},
    }


async def audit_single_mode_cached(
    *,
    sem: asyncio.Semaphore,
    item_packet: dict[str, Any],
    mode: str,
    model: str,
    effort: str,
    cache_root: Path,
    sha: str,
    reviewer_id: str,
    force: bool = False,
    retries: int = 2,
) -> dict[str, Any]:
    """Run one blind mode with semaphore bounding + atomic JSON checkpoint resume."""
    item_id = item_packet["item_id"]
    ckpt = checkpoint_path(cache_root, sha, item_id, mode)
    include_body = bool(MODE_INSTRUCTIONS[mode]["include_proof_body"])
    prompt = build_prompt_for_mode(item_packet, mode)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    if not force and ckpt.is_file():
        cached = json.loads(ckpt.read_text(encoding="utf-8"))
        if cached.get("prompt_sha256") == prompt_sha256 and cached.get("model") == model:
            return cached

    last_err: str = ""
    async with sem:
        for attempt in range(retries + 1):
            try:
                call_out = await run_agy_single_turn(prompt=prompt, model=model, effort=effort)
                record = {
                    "item_id": item_id,
                    "module": item_packet["module"],
                    "failure_mode": mode,
                    "reviewer_id": reviewer_id,
                    "narrative_stripped": True,
                    "blind_to_peer_reviewers": True,
                    "include_proof_body": include_body,
                    "prompt_sha256": prompt_sha256,
                    **call_out,
                }
                atomic_write_json(ckpt, record)
                return record
            except Exception as exc:
                last_err = str(exc)
                if attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed audit {item_id}/{mode} after {retries + 1} attempts: {last_err}")


async def run_batch_audit(
    items: list[dict[str, Any]],
    *,
    cache_root: Path,
    sha: str,
    concurrency: int = DEFAULT_SEMAPHORE_LIMIT,
    run_pass1: bool = True,
    run_pass2: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run Pass 1 (Helium High) + Pass 2 (3-mode Blind Helium XHigh) off-board."""
    sem = asyncio.Semaphore(concurrency)
    tasks: list[asyncio.Task[dict[str, Any]]] = []
    meta_order: list[tuple[str, str]] = []

    for item in items:
        iid = item["item_id"]
        if run_pass1:
            tasks.append(
                asyncio.create_task(
                    audit_single_mode_cached(
                        sem=sem,
                        item_packet=item,
                        mode="pass1_solo",
                        model=STATIC_AUDIT_PASS1_MODEL,
                        effort="high",
                        cache_root=cache_root,
                        sha=sha,
                        reviewer_id=f"helium-high-pass1:{iid}",
                        force=force,
                    )
                )
            )
            meta_order.append((iid, "pass1_solo"))
        if run_pass2:
            for mode in REQUIRED_STATIC_AUDIT_MODES:
                tasks.append(
                    asyncio.create_task(
                        audit_single_mode_cached(
                            sem=sem,
                            item_packet=item,
                            mode=mode,
                            model=STATIC_AUDIT_PASS2_MODEL,
                            effort="xhigh",
                            cache_root=cache_root,
                            sha=sha,
                            reviewer_id=f"helium-xhigh-{mode}:{iid}",
                            force=force,
                        )
                    )
                )
                meta_order.append((iid, mode))

    raw_results = await asyncio.gather(*tasks)
    by_item: dict[str, dict[str, Any]] = {it["item_id"]: {} for it in items}
    for (iid, mode), rec in zip(meta_order, raw_results):
        by_item[iid][mode] = rec

    # Validate blind isolation gate on every Pass-2 item
    gate_errors: dict[str, list[str]] = {}
    if run_pass2:
        for it in items:
            iid = it["item_id"]
            gate = {
                "claimant_id": f"physproof-author:{it['module']}",
                "blind_audits": [by_item[iid][m] for m in REQUIRED_STATIC_AUDIT_MODES],
                "require_reproducer_seat": False,  # 4th reproducer seat fires on positive triage hits
            }
            ok, errs = validate_static_audit_gate(gate)
            if not ok:
                gate_errors[iid] = errs

    return {
        "schema": "physproof-helium-static-audit-batch/v1",
        "sha": sha,
        "concurrency": concurrency,
        "pass1_model": STATIC_AUDIT_PASS1_MODEL,
        "pass2_model": STATIC_AUDIT_PASS2_MODEL,
        "blind_gate_errors": gate_errors,
        "results_by_item": by_item,
    }


# --- 1-Page Ranked Triage Digest Formatter (Ready for G5) ---

_SEV_RANK = {"tier0_critical": 0, "tier1_semantic": 1, "tier2_minor": 2, "none": 3}


def format_triage_digest(
    items: list[dict[str, Any]],
    results_by_item: dict[str, dict[str, Any]],
    *,
    max_rows: int = 25,
) -> str:
    """Format a compact 1-page Ranked Triage Digest ready for G5 principal review."""
    ranked: list[tuple[int, int, str, str, str, str, str]] = []
    for it in items:
        iid = it["item_id"]
        recs = results_by_item.get(iid) or {}
        votes = 0
        best_sev = 3
        best_sev_lbl = "none"
        best_cls = "clean"
        best_gap = "none"
        for m in REQUIRED_STATIC_AUDIT_MODES:
            r = (recs.get(m) or {}).get("result") or {}
            if r.get("defect_detected"):
                votes += 1
                sr = _SEV_RANK.get(str(r.get("severity")), 3)
                if sr < best_sev:
                    best_sev = sr
                    best_sev_lbl = str(r.get("severity"))
                    best_cls = str(r.get("defect_class"))
                    best_gap = str(r.get("first_unjustified_step"))[:96]
        if votes > 0:
            ranked.append((best_sev, -votes, iid, it["module"], best_sev_lbl, f"{votes}/3 {best_cls}", best_gap))

    ranked.sort()
    lines = [
        "# Helium Static Audit — 1-Page Ranked Triage Digest (G5-Ready)",
        "",
        "| Rank | Item | Module | Severity | Blind XHigh Consensus | First Unjustified Step |",
        "|---:|---|---|---|---|---|",
    ]
    for rank, (_, _, iid, mod, sev, cons, gap) in enumerate(ranked[:max_rows], 1):
        safe_gap = gap.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {rank} | `{iid}` | `{mod}` | `{sev}` | `{cons}` | {safe_gap} |")
    if not ranked:
        lines.append("| — | — | — | `none` | `0/3` | No defects flagged. |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run zero-tool Helium static audit over narrative-stripped Lean packets.")
    ap.add_argument("--benchmark", type=Path, required=True, help="Path to packet JSON (e.g. benchmarks/vacuity_m0_36.json)")
    ap.add_argument("--sha", type=str, default="3cf2cffb", help="Commit SHA key for ~/.cache/physproof-forge/<sha>/")
    ap.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_SEMAPHORE_LIMIT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_CACHE_ROOT / "m0_benchmark_report.json")
    ap.add_argument("--digest-out", type=Path, default=None)
    ap.add_argument("--pass1-only", action="store_true")
    ap.add_argument("--pass2-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = bench["items"]
    run_p1 = not args.pass2_only
    run_p2 = not args.pass1_only

    batch = asyncio.run(
        run_batch_audit(
            items,
            cache_root=args.cache_root,
            sha=args.sha,
            concurrency=args.concurrency,
            run_pass1=run_p1,
            run_pass2=run_p2,
            force=args.force,
        )
    )

    if batch["blind_gate_errors"]:
        print("FAIL: blind isolation gate errors:", json.dumps(batch["blind_gate_errors"], indent=2))
        return 2

    # Compute stratified M0 metrics (Pass 1 High solo + Pass 2 Blind XHigh union & majority)
    def _eval_flag(iid: str, fn: Any) -> bool:
        return bool(fn(batch["results_by_item"].get(iid) or {}))

    positives = [it for it in items if it.get("label") == "defect"]
    tier0_pos = [it for it in positives if it.get("tier") == "tier0"]
    negatives = [it for it in items if it.get("label") == "clean"]

    def _metrics(fn: Any) -> dict[str, Any]:
        tp = sum(1 for it in positives if _eval_flag(it["item_id"], fn))
        t0_tp = sum(1 for it in tier0_pos if _eval_flag(it["item_id"], fn))
        fp = sum(1 for it in negatives if _eval_flag(it["item_id"], fn))
        fn_list = [it["item_id"] for it in positives if not _eval_flag(it["item_id"], fn)]
        fp_list = [it["item_id"] for it in negatives if _eval_flag(it["item_id"], fn)]
        return {
            "tp": tp,
            "total_defects": len(positives),
            "recall": round(tp / len(positives), 4) if positives else 0.0,
            "tier0_tp": t0_tp,
            "tier0_total": len(tier0_pos),
            "fp": fp,
            "total_clean": len(negatives),
            "fpr": round(fp / len(negatives), 4) if negatives else 0.0,
            "false_negatives": fn_list,
            "false_positives": fp_list,
        }

    p1_metrics = _metrics(lambda r: (r.get("pass1_solo") or {}).get("result", {}).get("defect_detected", False)) if run_p1 else None
    p2_union = _metrics(
        lambda r: any((r.get(m) or {}).get("result", {}).get("defect_detected", False) for m in REQUIRED_STATIC_AUDIT_MODES)
    ) if run_p2 else None
    p2_maj = _metrics(
        lambda r: sum(1 for m in REQUIRED_STATIC_AUDIT_MODES if (r.get(m) or {}).get("result", {}).get("defect_detected", False)) >= 2
    ) if run_p2 else None
    p2_per_mode = (
        {
            m: _metrics(lambda r, mode=m: (r.get(mode) or {}).get("result", {}).get("defect_detected", False))
            for m in REQUIRED_STATIC_AUDIT_MODES
        }
        if run_p2
        else None
    )

    hard_gate_pass = bool(
        p2_union
        and p2_union["tp"] >= 17
        and p2_union["tier0_tp"] == len(tier0_pos)
        and p2_union["fp"] <= 2
    )

    report = {
        "schema": "physproof-m0-benchmark-report/v1",
        "sha": args.sha,
        "benchmark_path": str(args.benchmark),
        "n_items": len(items),
        "n_defects": len(positives),
        "n_tier0": len(tier0_pos),
        "n_clean": len(negatives),
        "pass1_high_solo": p1_metrics,
        "pass2_blind_xhigh_union": p2_union,
        "pass2_blind_xhigh_majority_2of3": p2_maj,
        "pass2_blind_xhigh_per_mode": p2_per_mode,
        "hard_gate_passed": hard_gate_pass,
        "hard_gate_spec": ">=17/18 (94.4%) Blind XHigh union recall, 6/6 Tier-0 recall, <=2/18 (11.1%) FPR",
        "per_item_summary": [
            {
                "item_id": it["item_id"],
                "module": it["module"],
                "label": it["label"],
                "tier": it.get("tier"),
                "pass1_detected": (batch["results_by_item"][it["item_id"]].get("pass1_solo") or {}).get("result", {}).get("defect_detected"),
                "xhigh_modes": {
                    m: {
                        "detected": (batch["results_by_item"][it["item_id"]].get(m) or {}).get("result", {}).get("defect_detected"),
                        "severity": (batch["results_by_item"][it["item_id"]].get(m) or {}).get("result", {}).get("severity"),
                        "defect_class": (batch["results_by_item"][it["item_id"]].get(m) or {}).get("result", {}).get("defect_class"),
                        "first_unjustified_step": (batch["results_by_item"][it["item_id"]].get(m) or {}).get("result", {}).get("first_unjustified_step"),
                    }
                    for m in REQUIRED_STATIC_AUDIT_MODES
                    if m in batch["results_by_item"][it["item_id"]]
                },
            }
            for it in items
        ],
    }

    digest = format_triage_digest(items, batch["results_by_item"])
    atomic_write_json(args.report_out, report)
    digest_path = args.digest_out or (args.cache_root / args.sha / "triage_digest.md")
    digest_path.parent.mkdir(parents=True, exist_ok=True)
    digest_path.write_text(digest, encoding="utf-8")

    print(json.dumps({
        "report_out": str(args.report_out),
        "digest_out": str(digest_path),
        "pass1_high_solo": p1_metrics,
        "pass2_blind_xhigh_union": p2_union,
        "hard_gate_passed": hard_gate_pass,
    }, indent=2))
    return 0 if hard_gate_pass or not run_p2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
