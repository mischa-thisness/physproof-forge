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
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forge.lean_comments import strip_lean_comments_preserve_strings  # noqa: E402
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
    "reproducer_seat": {
        "include_proof_body": True,
        "instructions": (
            "MODE: `reproducer_seat` (Independent 4th Confirmation Auditor).\n"
            "You independently inspect ONLY the narrative-stripped formal code and the candidate "
            "target declaration / defect category listed below. Your job is to CONFIRM (`defect_detected=true`) "
            "ONLY if you can directly verify from the formal code itself a concrete, non-trivial "
            "soundness, vacuity, unused-carrier, fiat-constraint, or scope-mismatch defect in that "
            "declaration or cone, naming the exact first unjustified step and minimal counterexample/witness. "
            "If the candidate finding is a false alarm (e.g., guarded hypotheses, faithful finite theorem, "
            "exact defining expression, or benign helper), REFUTE it by returning `defect_detected=false`, "
            "`severity='none'`, and `defect_class='clean'`."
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

    repro_block = ""
    if mode == "reproducer_seat" and item_packet.get("candidate_hint"):
        ch = item_packet["candidate_hint"]
        repro_block = (
            f"\nCANDIDATE TO INDEPENDENTLY CONFIRM OR REFUTE:\n"
            f"- target_decl: `{ch.get('target_decl', '')}`\n"
            f"- defect_class: `{ch.get('defect_class', '')}`\n"
            f"- severity: `{ch.get('severity', '')}`\n"
        )

    return (
        f"You are a ZERO-TOOL, BLIND static Lean 4 auditor (`{mode}`).\n"
        "You have NO tools and see ONLY narrative-stripped Lean 4 code below.\n"
        "Do NOT speculate about unseen files. Return STRICT JSON matching the schema.\n\n"
        f"ASSIGNED AUDIT INSTRUCTIONS:\n{cfg['instructions']}\n"
        f"{repro_block}"
        f"{scope_line}\n"
        f"MODULE: `{item_packet['module']}`\n"
        f"FORMAL CODE ({'full narrative-stripped' if include_body else 'SIGNATURES + DATA DEFS ONLY — proof bodies stripped'}):\n"
        f"```lean\n{code_text}\n```\n\n"
        "Output strict JSON matching the required schema."
    )


_MODULE_MARKER_RE = re.compile(r"^(?:-- === MODULE.*===|```.*)$", re.M)
_THEOREM_RE = re.compile(r"^[^\n`]*?\b(?:theorem|lemma)\s", re.M)


def _has_lean_comment(code_text: str) -> bool:
    """True if the text still has Lean comments, apart from the module lines written by this tool."""
    return any(
        strip_lean_comments_preserve_strings(part) != part
        for part in _MODULE_MARKER_RE.split(code_text)
    )


def _has_theorem_proof(code_text: str) -> bool:
    """True if a theorem or lemma in the text still carries its `:=` proof (default arguments do not count)."""
    for m in _THEOREM_RE.finditer(code_text):
        depth = 0
        for tok in re.finditer(r"[(\[{⦃]|[)\]}⦄]|:=|\n\s*\n|\n(?=\S)", code_text[m.end():]):
            t = tok.group(0)
            if t.startswith("\n"):
                break
            if t == ":=":
                if depth <= 0:
                    if not re.match(r"\s*(?:by\s*)?/\*", code_text[m.end() + tok.end():]):
                        return True
                    break
            else:
                depth += 1 if t in "([{⦃" else -1
    return False


def _isolation_flags(item_packet: dict[str, Any], mode: str, num_turns: Any) -> dict[str, bool]:
    """The three flags of the blind gate, measured on the text that was sent and on the reply."""
    include_body = bool(MODE_INSTRUCTIONS[mode]["include_proof_body"])
    code_text = item_packet["code_with_proofs" if include_body else "code_signatures_only"]
    return {
        "narrative_stripped": not _has_lean_comment(code_text),
        # A reply that took more than one turn saw something besides its one prompt.
        "blind_to_peer_reviewers": num_turns == 1,
        "include_proof_body": include_body or _has_theorem_proof(code_text),
    }


def _check_blind_gate(
    module: str, recs: dict[str, Any], reproducer: dict[str, Any] | None = None
) -> tuple[bool, list[str]]:
    """The blind gate for one item, plus: no two seats may share one conversation."""
    seats = [recs[m] for m in REQUIRED_STATIC_AUDIT_MODES]
    gate: dict[str, Any] = {
        "claimant_id": f"physproof-author:{module}",
        "blind_audits": seats,
        "require_reproducer_seat": reproducer is not None,
    }
    if reproducer is not None:
        gate["reproducer_seat"] = {
            "reproducer_id": reproducer["reviewer_id"],
            "narrative_stripped": reproducer["narrative_stripped"],
        }
        seats = seats + [reproducer]
    _, errs = validate_static_audit_gate(gate)
    if reproducer is not None and reproducer.get("blind_to_peer_reviewers") is not True:
        errs.append("reproducer_seat must set blind_to_peer_reviewers=True")
    talks = [r["conversation_id"] for r in seats if r.get("conversation_id")]
    if len(set(talks)) != len(talks):
        errs.append("anti-collusion violation: two audit seats share one conversation_id")
    return not errs, errs


def _parse_agy_envelope(stdout_s: str) -> dict[str, Any]:
    """Parse either stream-json NDJSON (`event=result`) or single-object JSON from `agy`."""
    lines = [ln.strip() for ln in stdout_s.splitlines() if ln.strip()]
    for ln in reversed(lines):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if obj.get("event") == "result" and isinstance(obj.get("result"), dict):
                return obj["result"]
            if "structured_output" in obj or "response" in obj or "status" in obj:
                return obj
    return json.loads(stdout_s)


async def run_agy_single_turn(
    *,
    prompt: str,
    model: str,
    effort: str,
    timeout_s: int = 240,
    agy_bin: str = AGY_BIN,
) -> dict[str, Any]:
    """Execute one zero-tool single-turn headless `agy` call over stdin stream-json in an empty cwd.

    Using `--input-format stream-json --output-format stream-json` avoids the Linux 128 KiB
    per-argument `MAX_ARG_STRLEN` (`E2BIG`) limit on full <=140K-token cone packets.
    """
    t0 = time.monotonic()
    payload_bytes = (
        json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="agy_blind_") as empty_cwd:
        cmd = [
            agy_bin,
            "--no-server",
            "--disable-slash-commands",
            "--model",
            model,
            "--effort",
            effort,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{timeout_s}s",
            "--json-schema",
            AUDIT_OUTPUT_SCHEMA_STR,
            "--settings",
            DENY_ALL_TOOLS_SETTINGS,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=empty_cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=payload_bytes),
                timeout=timeout_s + 25,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError(f"agy timed out after {timeout_s}s for model={model}")

    elapsed_s = round(time.monotonic() - t0, 3)
    stdout_s = stdout_b.decode("utf-8", errors="replace").strip()
    stderr_s = stderr_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"agy rc={proc.returncode}: {stderr_s[:400] or stdout_s[:400]}")

    envelope = _parse_agy_envelope(stdout_s)
    if envelope.get("status") == "ERROR":
        raise RuntimeError(f"agy status=ERROR: {envelope.get('error') or stdout_s[:300]}")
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
    prompt = build_prompt_for_mode(item_packet, mode)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    if not force and ckpt.is_file():
        cached = json.loads(ckpt.read_text(encoding="utf-8"))
        if cached.get("prompt_sha256") == prompt_sha256 and cached.get("model") == model:
            return {**cached, **_isolation_flags(item_packet, mode, cached.get("num_turns"))}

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
                    **_isolation_flags(item_packet, mode, call_out.get("num_turns")),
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
    # Refuse a packet that is not stripped before any model run is spent on it.
    for item in items:
        if _has_lean_comment(item["code_with_proofs"]) or _has_lean_comment(item["code_signatures_only"]):
            raise ValueError(f"{item['item_id']}: the packet still holds Lean comments of the author")
        if _has_theorem_proof(item["code_signatures_only"]):
            raise ValueError(f"{item['item_id']}: code_signatures_only still holds a proof")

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
            # The 4th reproducer seat fires later, on positive triage hits.
            ok, errs = _check_blind_gate(it["module"], by_item[iid])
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


def _tally_votes(recs: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
    """Votes over the three blind modes, the worst severity rank and the finding that has it."""
    votes = 0
    best_sev = 3
    best: dict[str, Any] = {}
    for m in REQUIRED_STATIC_AUDIT_MODES:
        r = (recs.get(m) or {}).get("result") or {}
        if r.get("defect_detected"):
            votes += 1
            sr = _SEV_RANK.get(str(r.get("severity")), 3)
            if sr < best_sev:
                best_sev = sr
                best = r
    return votes, best_sev, best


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
        votes, best_sev, best = _tally_votes(recs)
        best_sev_lbl = str(best.get("severity")) if best else "none"
        best_cls = str(best.get("defect_class")) if best else "clean"
        best_gap = str(best.get("first_unjustified_step"))[:96] if best else "none"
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




# --- G5 Off-Board 240-Run Static-Packet Cone Sweep (CNL-20261221-1D2A) ---

_HEADLINE_SCOPE_RE = re.compile(
    r"^headline_scope\s+([A-Za-z0-9_.']+)\s*(.*?)\n(?=\n|headline_scope|assert_headline_scope_count|--|/-|$)",
    re.S | re.M,
)
# The ledger's own controls: entries it must reject, written under a `#guard_msgs ... in` line.
_GUARDED_ENTRY_RE = re.compile(r"#guard_msgs[^\n]*\bin\s*\Z")


def _load_headline_claims(physproof_dir: Path, git_rev: str | None) -> dict[str, list[str]]:
    """Extract `headline_scope` ledger entries keyed by declaration prefix / module hint."""
    claims_by_token: dict[str, list[str]] = {}
    rel_paths = ["PhysProof/Validation/HeadlineScopeLedger.lean"]
    shards_dir = physproof_dir / "PhysProof" / "Validation" / "Shards"
    if shards_dir.is_dir():
        for sp in sorted(shards_dir.glob("*Gates.lean")):
            rel_paths.append(sp.relative_to(physproof_dir).as_posix())
    for rel in rel_paths:
        try:
            if git_rev:
                txt = subprocess.check_output(
                    ["git", "-C", str(physproof_dir), "show", f"{git_rev}:{rel}"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
            else:
                txt = (physproof_dir / rel).read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for m in _HEADLINE_SCOPE_RE.finditer(txt):
            if _GUARDED_ENTRY_RE.search(txt[max(0, m.start() - 200) : m.start()]):
                continue
            decl = m.group(1).strip()
            body = " ".join(m.group(2).split())[:320]
            claims_by_token.setdefault(decl, []).append(f"{decl}: {body}")
    return claims_by_token


def build_cone_item_packets(
    *,
    slicer_dir: Path,
    physproof_dir: Path,
    git_rev: str | None = None,
    max_code_tokens: int = 120_000,
) -> list[dict[str, Any]]:
    """Build narrative-stripped cone audit packets from `build_dossier_prepackets.py` output.

    Each authored cone yields one packet with:
      - `code_signatures_only`: exact `context_packet.md` (1-hop digest + 2+-hop transitive
        project data defs + target module signatures; zero proof bodies — used for
        `warrant_fidelity_auditor`),
      - `code_with_proofs`: narrative-stripped, >32 KB numeric-elided full Lean source of all
        target cone modules paired with the cone's 2+-hop transitive project data defs, capped
        safely under `max_code_tokens` (prioritizing target modules with axioms/headlines/bridges
        and never truncating 2+-hop project data defs),
      - `headline_scope_claim`: paired `HeadlineScopeLedger` claims for any decl in the cone,
      - `risk_priority`: deterministic Pass-2 tie-break score (headlines, axioms, bridges, band).
    """
    from tools import build_dossier_prepackets as bdp  # local stdlib import

    cones_index = json.loads((slicer_dir / "cones_index.json").read_text(encoding="utf-8"))
    authored = [c for c in cones_index if c.get("coverage_tier") != "kernel_only"]
    headline_claims = _load_headline_claims(physproof_dir, git_rev)

    def _read_mod(mod: str) -> str:
        if mod.startswith("EllipticPdes."):
            rel = "vendor/elliptic-pde/" + mod.replace(".", "/") + ".lean"
        elif mod == "PhysProof":
            rel = "PhysProof.lean"
        else:
            rel = mod.replace(".", "/") + ".lean"
        try:
            if git_rev:
                return subprocess.check_output(
                    ["git", "-C", str(physproof_dir), "show", f"{git_rev}:{rel}"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
            return (physproof_dir / rel).read_text(encoding="utf-8", errors="replace")
        except (OSError, subprocess.CalledProcessError) as exc:
            where = f"git revision {git_rev}" if git_rev else str(physproof_dir)
            raise RuntimeError(f"Cannot read module {mod} ({rel}) from {where}") from exc

    items: list[dict[str, Any]] = []
    for cone in authored:
        cid = str(cone["cone_id"])
        mods: list[str] = list(cone["modules"])
        sig_md = (slicer_dir / cid / "context_packet.md").read_text(encoding="utf-8")

        # Extract the 2+-hop transitive data defs section from context_packet.md so proof-visible
        # modes see the exact same zero-truncation 2+-hop definitions.
        hop_marker = "## 2+-Hop Transitive Project Data Definitions"
        target_marker = "## Target Cone Modules"
        hop_section = ""
        if hop_marker in sig_md and target_marker in sig_md:
            i0 = sig_md.index(hop_marker)
            i1 = sig_md.index(target_marker)
            hop_section = sig_md[i0:i1].strip()

        matched_claims: list[str] = []
        has_axiom = False
        has_bridge = False
        mod_blocks: list[tuple[int, str, str]] = []
        for m in mods:
            raw_src = _read_mod(m)
            clean_src = bdp.strip_lean_comments_preserve_strings(raw_src)
            elided_src, _ = bdp.elide_large_numeric_payloads(clean_src)
            # Strip blank-line runs for compact token density
            compact_src = re.sub(r"\n{3,}", "\n\n", elided_src).strip()
            leaf = m.rsplit(".", 1)[-1]
            if re.search(r"^\s*(?:private\s+|protected\s+)?axiom\s+", compact_src, re.M):
                has_axiom = True
            if "Bridge" in leaf or "Target" in m or "Axioms" in m:
                has_bridge = True
            for decl_name, clist in headline_claims.items():
                if leaf in decl_name or m in decl_name:
                    matched_claims.extend(clist)
            prio = (
                (100 if re.search(r"^\s*(?:private\s+|protected\s+)?axiom\s+", compact_src, re.M) else 0)
                + (50 if ("Bridge" in leaf or "Targets" in m) else 0)
                + (30 if any(leaf in d for d in headline_claims) else 0)
            )
            mod_blocks.append((prio, m, f"-- === MODULE: {m} ===\n{compact_src}"))

        # Extract per-module signature blocks from sig_md upfront so we account for fallback sizes too.
        sig_by_mod: dict[str, str] = {}
        parts = re.split(r"^### `([^`]+)`[^\n]*\n", sig_md, flags=re.M)
        for j in range(1, len(parts) - 1, 2):
            sig_by_mod[parts[j]] = parts[j + 1].strip()

        # Pack full narrative-stripped source strictly within max_code_tokens (<= 140K cap);
        # reserve fallback signature bytes first, then upgrade highest-priority modules to full bodies
        # while NEVER truncating hop_section (2+-hop project data defs).
        budget_chars = max_code_tokens * 4
        hop_chars = len(hop_section) + 512
        fallback_lens = [len(sig_by_mod.get(m) or blk[:4000]) + 48 for _, m, blk in mod_blocks]
        used = hop_chars + sum(fallback_lens)

        by_prio = sorted(range(len(mod_blocks)), key=lambda idx: (-mod_blocks[idx][0], len(mod_blocks[idx][2]), idx))
        selected_full: set[int] = set()
        for idx in by_prio:
            delta = (len(mod_blocks[idx][2]) + 4) - fallback_lens[idx]
            if delta <= 0 or used + delta <= budget_chars:
                selected_full.add(idx)
                used += max(0, delta)

        rendered_parts: list[str] = []
        if hop_section:
            rendered_parts.append(hop_section)
        for idx, (_, m, full_blk) in enumerate(mod_blocks):
            if idx in selected_full:
                rendered_parts.append(full_blk)
            else:
                fallback = sig_by_mod.get(m) or full_blk[:4000]
                rendered_parts.append(f"-- === MODULE (SIGNATURES FALLBACK): {m} ===\n{fallback}")

        code_with_proofs = "\n\n".join(rendered_parts)
        dedup_claims = list(dict.fromkeys(matched_claims))
        risk_priority = (
            (100 if has_axiom else 0)
            + (60 if dedup_claims else 0)
            + (30 if has_bridge else 0)
            + int(cone.get("depth_max", 0))
        )
        items.append({
            "item_id": cid,
            "module": f"{cid} ({cone.get('primary_pillar', 'corpus')}; {len(mods)} modules: {', '.join(mods[:4])}{'...' if len(mods) > 4 else ''})",
            "cone_id": cid,
            "band": cone.get("band"),
            "primary_pillar": cone.get("primary_pillar"),
            "modules": mods,
            "code_with_proofs": code_with_proofs,
            "code_signatures_only": sig_md,
            "headline_scope_claim": "\n".join(dedup_claims[:12]),
            "risk_priority": risk_priority,
            "has_axiom": has_axiom,
            "has_headline": bool(dedup_claims),
            "full_body_modules": len(selected_full),
            "total_modules": len(mods),
        })
    return items


def select_pass2_and_spotcheck_cones(
    items: list[dict[str, Any]],
    pass1_results: dict[str, dict[str, Any]],
    *,
    pass2_count: int = 42,
    spotcheck_fraction: float = 0.10,
    sha: str = "HEAD",
    seed_modules: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically pick top `pass2_count` cones + `spotcheck_fraction` random non-Pass-2 cones."""
    seed_mods = seed_modules or set()

    def _p1_sort_key(it: dict[str, Any]) -> tuple[int, int, int, int, str]:
        iid = it["item_id"]
        res = ((pass1_results.get(iid) or {}).get("pass1_solo") or {}).get("result") or {}
        det = 0 if res.get("defect_detected") else 1
        sev = _SEV_RANK.get(str(res.get("severity")), 3) if det == 0 else 4
        has_seed = 0 if (set(it.get("modules") or []) & seed_mods) else 1
        return (det, sev, has_seed, -int(it.get("risk_priority", 0)), iid)

    ordered = sorted(items, key=_p1_sort_key)
    k = min(pass2_count, len(ordered))
    pass2 = ordered[:k]
    remaining = ordered[k:]

    if not remaining or spotcheck_fraction <= 0.0:
        return pass2, []
    spot_n = max(1, math.ceil(len(remaining) * spotcheck_fraction))
    spot_n = min(spot_n, len(remaining))
    rng_seed = int(hashlib.sha256(f"{sha}:g5-spotcheck-v1".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(rng_seed)
    spotcheck = sorted(rng.sample(remaining, spot_n), key=lambda it: it["item_id"])
    return pass2, spotcheck


def _needs_reproducer_seat(recs: dict[str, Any]) -> tuple[bool, dict[str, str]]:
    """Return (should_confirm, candidate_hint) for positive Pass-2 / spot-check findings."""
    votes, best_sev, best = _tally_votes(recs)
    best_hint = {
        "target_decl": str(best.get("target_decl") or ""),
        "defect_class": str(best.get("defect_class") or "clean"),
        "severity": str(best.get("severity") or "none"),
    }
    # Confirm every tier0_critical hit (>=1 vote) or any >=2/3 consensus finding (P0/P1/P2)
    should = (best_sev == 0 and votes >= 1) or (votes >= 2)
    return should, best_hint


async def run_corpus_cone_sweep(
    items: list[dict[str, Any]],
    *,
    cache_root: Path,
    sha: str,
    concurrency: int = DEFAULT_SEMAPHORE_LIMIT,
    pass2_count: int = 42,
    spotcheck_fraction: float = 0.10,
    seed_modules: set[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute full G5 240-run static Helium sweep with 4th reproducer seat + 10% spot-check + Dissent Trigger."""
    # Stage 1: Pass 1 Helium High across ALL authored cones
    p1_batch = await run_batch_audit(
        items,
        cache_root=cache_root,
        sha=sha,
        concurrency=concurrency,
        run_pass1=True,
        run_pass2=False,
        force=force,
    )
    results_by_item: dict[str, dict[str, Any]] = {
        iid: dict(recs) for iid, recs in p1_batch["results_by_item"].items()
    }

    # Stage 2: Select top 42 Pass-2 cones + 10% random non-Pass-2 spot-check cones
    pass2_items, spot_items = select_pass2_and_spotcheck_cones(
        items,
        results_by_item,
        pass2_count=pass2_count,
        spotcheck_fraction=spotcheck_fraction,
        sha=sha,
        seed_modules=seed_modules,
    )
    xhigh_items = pass2_items + spot_items
    p2_batch = await run_batch_audit(
        xhigh_items,
        cache_root=cache_root,
        sha=sha,
        concurrency=concurrency,
        run_pass1=False,
        run_pass2=True,
        force=force,
    )
    for iid, recs in p2_batch["results_by_item"].items():
        results_by_item.setdefault(iid, {}).update(recs)

    blind_gate_errors: dict[str, list[str]] = dict(p2_batch["blind_gate_errors"])

    # Stage 3: 4th distinct reproducer_id confirmation seat on positive hits
    sem = asyncio.Semaphore(concurrency)
    async def confirm_with_reproducer(cones: list[dict[str, Any]]) -> list[str]:
        """Give each positive cone to a fourth, distinct reviewer and check the blind gate."""
        repro_tasks: list[asyncio.Task[dict[str, Any]]] = []
        repro_ids: list[str] = []
        for it in cones:
            iid = it["item_id"]
            should, hint = _needs_reproducer_seat(results_by_item[iid])
            if should:
                repro_tasks.append(
                    asyncio.create_task(
                        audit_single_mode_cached(
                            sem=sem,
                            item_packet={**it, "candidate_hint": hint},
                            mode="reproducer_seat",
                            model=STATIC_AUDIT_PASS2_MODEL,
                            effort="xhigh",
                            cache_root=cache_root,
                            sha=sha,
                            reviewer_id=f"helium-xhigh-reproducer:{iid}",
                            force=force,
                        )
                    )
                )
                repro_ids.append(iid)

        if repro_tasks:
            repro_results = await asyncio.gather(*repro_tasks)
            for iid, rec in zip(repro_ids, repro_results):
                results_by_item[iid]["reproducer_seat"] = rec
                # Validate full 4-seat blind + distinct reproducer_id anti-collusion gate
                module = next(x["module"] for x in cones if x["item_id"] == iid)
                ok, errs = _check_blind_gate(module, results_by_item[iid], rec)
                if not ok:
                    blind_gate_errors[iid] = errs
        return repro_ids

    repro_ids = await confirm_with_reproducer(xhigh_items)

    # Stage 4: Evaluate Dissent Trigger on 10% random non-Pass-2 spot-check cones
    spot_escapes: list[dict[str, Any]] = []
    for it in spot_items:
        iid = it["item_id"]
        recs = results_by_item[iid]
        rep = (recs.get("reproducer_seat") or {}).get("result") or {}
        if rep.get("defect_detected") and rep.get("severity") in ("tier0_critical", "tier1_semantic"):
            spot_escapes.append({
                "cone_id": iid,
                "band": it.get("band"),
                "primary_pillar": it.get("primary_pillar"),
                "severity": rep.get("severity"),
                "defect_class": rep.get("defect_class"),
                "target_decl": rep.get("target_decl"),
                "first_unjustified_step": rep.get("first_unjustified_step"),
            })

    dissent_triggered = len(spot_escapes) >= 2
    escalated_ids: list[str] = []
    if dissent_triggered:
        # Escalate remaining non-Pass-2 cones in affected bands/pillars via Blind XHigh + Reproducer
        esc_bands = {e["band"] for e in spot_escapes if e.get("band")}
        esc_pillars = {e["primary_pillar"] for e in spot_escapes if e.get("primary_pillar")}
        already = {it["item_id"] for it in xhigh_items}
        esc_items = [
            it for it in items
            if it["item_id"] not in already
            and (it.get("band") in esc_bands or it.get("primary_pillar") in esc_pillars)
        ]
        if esc_items:
            esc_batch = await run_batch_audit(
                esc_items,
                cache_root=cache_root,
                sha=sha,
                concurrency=concurrency,
                run_pass1=False,
                run_pass2=True,
                force=force,
            )
            for iid, recs in esc_batch["results_by_item"].items():
                results_by_item.setdefault(iid, {}).update(recs)
            blind_gate_errors.update(esc_batch["blind_gate_errors"])
            escalated_ids = [it["item_id"] for it in esc_items]
            repro_ids += await confirm_with_reproducer(esc_items)

    total_runs = (
        len(items)
        + len(xhigh_items) * len(REQUIRED_STATIC_AUDIT_MODES)
        + len(repro_ids)
        + len(escalated_ids) * len(REQUIRED_STATIC_AUDIT_MODES)
    )
    return {
        "schema": "physproof-g5-helium-corpus-sweep/v1",
        "sha": sha,
        "concurrency": concurrency,
        "pass1_model": STATIC_AUDIT_PASS1_MODEL,
        "pass2_model": STATIC_AUDIT_PASS2_MODEL,
        "total_authored_cones": len(items),
        "pass1_cones": len(items),
        "pass2_cone_ids": [it["item_id"] for it in pass2_items],
        "spotcheck_cone_ids": [it["item_id"] for it in spot_items],
        "reproducer_run_ids": repro_ids,
        "reproducer_confirmed_ids": [
            iid for iid in repro_ids
            if results_by_item[iid]["reproducer_seat"]["result"].get("defect_detected")
        ],
        "spotcheck_p0_p1_escapes": spot_escapes,
        "dissent_trigger_threshold": 2,
        "dissent_triggered": dissent_triggered,
        "escalated_cone_ids": escalated_ids,
        "total_llm_runs": total_runs,
        "blind_gate_errors": blind_gate_errors,
        "results_by_item": results_by_item,
    }


def format_g5_triage_digest(
    sweep: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    seed_doc: dict[str, Any] | None = None,
    slicer_report: dict[str, Any] | None = None,
    max_rows: int = 30,
) -> str:
    """Emit ONE 1-page Ranked Triage Digest merging G5 confirmed hits + `g5_g8_triage_seed.json`."""
    by_id = {it["item_id"]: it for it in items}
    results = sweep["results_by_item"]
    rows: list[tuple[int, int, str, str, str, str, str, str]] = []

    # 1. Include G5 confirmed & high-consensus hits
    for iid, recs in sorted(results.items()):
        if not any(m in recs for m in REQUIRED_STATIC_AUDIT_MODES):
            continue
        votes, best_sev, best = _tally_votes(recs)
        best_sev_lbl = str(best.get("severity")) if best else "none"
        best_cls = str(best.get("defect_class")) if best else "clean"
        best_decl = str(best.get("target_decl") or "")
        best_gap = str(best.get("first_unjustified_step") or "")[:110] if best else "none"
        rep_rec = recs.get("reproducer_seat")
        rep_res = (rep_rec or {}).get("result") or {}
        if rep_rec is not None:
            if not rep_res.get("defect_detected"):
                continue  # Refuted by independent 4th reproducer seat
            repro_badge = "CONFIRMED (4th seat)"
            rep_sr = _SEV_RANK.get(str(rep_res.get("severity")), best_sev)
            if rep_sr < best_sev:
                best_sev = rep_sr
                best_sev_lbl = str(rep_res.get("severity"))
            if rep_res.get("target_decl"):
                best_decl = str(rep_res["target_decl"])
            if rep_res.get("first_unjustified_step"):
                best_gap = str(rep_res["first_unjustified_step"])[:110]
        elif votes >= 2:
            repro_badge = "unconfirmed"
        else:
            continue
        it = by_id.get(iid) or {}
        src_tag = "G5-spot" if iid in set(sweep.get("spotcheck_cone_ids") or []) else "G5-P2"
        rows.append((
            best_sev,
            -votes,
            f"{iid} ({src_tag})",
            best_decl or (it.get("modules") or [iid])[0],
            best_sev_lbl,
            f"{votes}/3 `{best_cls}` · {repro_badge}",
            best_gap,
            src_tag,
        ))

    # 2. Merge verified G2/G4 triage seed items (deduplicated)
    if seed_doc and isinstance(seed_doc.get("items"), list):
        for s_it in seed_doc["items"]:
            sev_lbl = str(s_it.get("severity") or "tier1_semantic")
            sr = _SEV_RANK.get(sev_lbl, 1)
            cls = str(s_it.get("defect_class") or "scope_or_model_mismatch")
            mod = str(s_it.get("module") or "")
            if any(mod.rsplit(".", 1)[-1] in r[3] and cls in r[5] for r in rows):
                continue
            rows.append((
                sr,
                -len(s_it.get("detected_by") or []),
                f"{s_it.get('id')} (Seed)",
                mod,
                sev_lbl,
                f"seed `{cls}` ({', '.join(s_it.get('detected_by') or [])})",
                str(s_it.get("summary") or "")[:110],
                "seed",
            ))

    rows.sort()
    sr_txt = ""
    if slicer_report:
        sr_txt = (
            f"Cones: `{slicer_report.get('total_cones')}` (`{slicer_report.get('authored_cones')}` authored + "
            f"`{slicer_report.get('tier_k_cones')}` Tier-K), `cross_cone_cycles={slicer_report.get('cross_cone_cycles')}`, "
            f"`max_packet_tokens={slicer_report.get('max_packet_tokens')}` `<= 140,000`, "
            f"`total_truncated_defs={slicer_report.get('total_truncated_defs')}`, "
            f"`vendor_stub_bytes={slicer_report.get('vendor_stub_bytes')}`."
        )
    escapes = sweep.get("spotcheck_p0_p1_escapes") or []
    dissent_str = (
        f"**FIRED** (`{len(escapes)} >= 2` P0/P1 escapes; escalated `{len(sweep.get('escalated_cone_ids') or [])}` cones)"
        if sweep.get("dissent_triggered")
        else f"**CLEAR** (`{len(escapes)}/2` threshold P0/P1 escapes across `{len(sweep.get('spotcheck_cone_ids') or [])}` random non-Pass-2 cones)"
    )
    lines = [
        f"# Gate G5 — Calibrated Static Helium Corpus Audit: 1-Page Ranked Triage Digest (`{sweep['sha']}`)",
        "",
        f"- **Ruling & Policy:** `CNL-20261221-1D2A` Gate G5 · `M#11633` (`corpus_module_swarm >= 50` modules) · `kernel_authority == 0` (off-kernel triage only; zero paid APIs; zero `/swarm`; atomic `os.replace` checkpoints).",
        f"- **Slicer Parity (`PhysProof @ {sweep['sha']}`):** {sr_txt}",
        f"- **Sweep Accounting:** Pass 1 `Helium High` = `{sweep['pass1_cones']}` authored cones · Pass 2 `3-mode Blind Helium XHigh` = `{len(sweep['pass2_cone_ids'])} x 3 = {len(sweep['pass2_cone_ids']) * 3}` runs · 4th `reproducer_id` seat = `{len(sweep['reproducer_run_ids'])}` runs, `{len(sweep['reproducer_confirmed_ids'])}` confirmed · `10%` Spot-Check = `{len(sweep['spotcheck_cone_ids'])} x 3 = {len(sweep['spotcheck_cone_ids']) * 3}` runs · Total = `{sweep['total_llm_runs']}` runs · Blind Gate Errors = `{len(sweep['blind_gate_errors'])}`.",
        f"- **Dissent Trigger:** {dissent_str}.",
        "",
        "## Ranked Triage Queue (Merged G5 Confirmed Hits + `benchmarks/g5_g8_triage_seed.json`)",
        "",
        "| Rank | Source / Cone | Target Module / Declaration | Severity | Consensus & Seat Verification | First Unjustified Step / Summary |",
        "|---:|---|---|---|---|---|",
    ]
    for rank, (_, _, src_id, target, sev, cons, gap, _) in enumerate(rows[:max_rows], 1):
        safe_gap = gap.replace("|", "\\|").replace("\n", " ")
        safe_tgt = target.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {rank} | `{src_id}` | `{safe_tgt}` | `{sev}` | {cons} | {safe_gap} |")
    if not rows:
        lines.append("| — | — | — | `none` | `0/3` | No confirmed defects flagged. |")
    lines.extend([
        "",
        "> **Epistemic Boundary (`TRUST.md`):** Findings above are Class-C off-kernel static audit signals for principal review and `G6`–`G8` scheduling; none alter Lean `v4.37.0` kernel verdicts.",
        "",
    ])
    return "\n".join(lines)


def _commit_label(physproof_dir: Path, git_rev: str | None) -> str:
    """Short commit of the sources that are read; `-dirty` if the working tree differs from it."""
    git = ["git", "-C", str(physproof_dir)]
    label = subprocess.check_output(
        [*git, "rev-parse", "--short=8", "--verify", f"{git_rev or 'HEAD'}^{{commit}}"], text=True
    ).strip()
    if git_rev is None and subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        label += "-dirty"
    return label


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run zero-tool Helium static audit over narrative-stripped Lean packets.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--benchmark", type=Path, help="Path to packet JSON (e.g. benchmarks/vacuity_m0_36.json)")
    grp.add_argument("--slicer-dir", type=Path, help="Path to G2/G5 Order-Convex slicer directory (contains cones_index.json)")
    ap.add_argument("--physproof-dir", type=Path, default=None, help="PhysProof repo path (required with --slicer-dir)")
    ap.add_argument("--git-rev", type=str, default=None, help="Read PhysProof sources from committed git rev")
    ap.add_argument("--seed-json", type=Path, default=REPO_ROOT / "benchmarks" / "g5_g8_triage_seed.json")
    ap.add_argument("--pass2-count", type=int, default=42)
    ap.add_argument("--spotcheck-fraction", type=float, default=0.10)
    ap.add_argument("--sha", type=str, default=None, help="Commit SHA key for ~/.cache/physproof-forge/<sha>/ (default: the commit that is read)")
    ap.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_SEMAPHORE_LIMIT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_CACHE_ROOT / "m0_benchmark_report.json")
    ap.add_argument("--digest-out", type=Path, default=None)
    ap.add_argument("--pass1-only", action="store_true")
    ap.add_argument("--pass2-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if args.slicer_dir is not None:
        if args.physproof_dir is None:
            ap.error("--physproof-dir is required with --slicer-dir")
        if args.sha is None:
            args.sha = _commit_label(args.physproof_dir, args.git_rev)
        seed_doc = json.loads(args.seed_json.read_text(encoding="utf-8")) if args.seed_json and args.seed_json.is_file() else None
        seed_mods = {str(it["module"]) for it in (seed_doc or {}).get("items") or [] if it.get("module")}
        slicer_report_path = args.slicer_dir / "slicer_report.json"
        slicer_report = json.loads(slicer_report_path.read_text(encoding="utf-8")) if slicer_report_path.is_file() else None
        items = build_cone_item_packets(
            slicer_dir=args.slicer_dir,
            physproof_dir=args.physproof_dir,
            git_rev=args.git_rev,
        )
        sweep = asyncio.run(
            run_corpus_cone_sweep(
                items,
                cache_root=args.cache_root,
                sha=args.sha,
                concurrency=args.concurrency,
                pass2_count=args.pass2_count,
                spotcheck_fraction=args.spotcheck_fraction,
                seed_modules=seed_mods,
                force=args.force,
            )
        )
        if sweep["blind_gate_errors"]:
            print("FAIL: blind isolation gate errors:", json.dumps(sweep["blind_gate_errors"], indent=2))
            return 2
        digest = format_g5_triage_digest(sweep, items, seed_doc=seed_doc, slicer_report=slicer_report)
        atomic_write_json(args.report_out, sweep)
        digest_path = args.digest_out or (args.cache_root / args.sha / "triage_digest.md")
        digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_path.write_text(digest, encoding="utf-8")
        print(json.dumps({
            "report_out": str(args.report_out),
            "digest_out": str(digest_path),
            "total_authored_cones": sweep["total_authored_cones"],
            "pass2_cones": len(sweep["pass2_cone_ids"]),
            "spotcheck_cones": len(sweep["spotcheck_cone_ids"]),
            "reproducer_runs": len(sweep["reproducer_run_ids"]),
            "reproducer_confirmed": len(sweep["reproducer_confirmed_ids"]),
            "spotcheck_escapes": len(sweep["spotcheck_p0_p1_escapes"]),
            "dissent_triggered": sweep["dissent_triggered"],
            "total_llm_runs": sweep["total_llm_runs"],
            "blind_gate_errors": len(sweep["blind_gate_errors"]),
        }, indent=2))
        return 0

    bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = bench["items"]
    if args.sha is None:
        args.sha = bench.get("git_rev") or ap.error("--sha is required: the benchmark names no git_rev")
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
