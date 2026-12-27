#!/usr/bin/env python3
"""Standalone Proof-Blind Specification Amendment Critic (`spec_amendment_critic.py`).

Ratified by Executive Council CNL-20261209-2612 (Phase 0): deliberately isolated
as a standalone sibling guard with ZERO modifications to `guards/blind_review.py`
or `REQUIRED_WAVE2_AUDIT_MODES` (preserving Wave 2 MVW2 immutability).

Enforces the 3-rule Proof-Blind Specification Amendment Protocol fail-closed:
  1. Proof-Blindness & Anti-Collusion:
     - Rejects any proposal containing leaked prover dialogue, proof attempts,
       or tactic traces (`FORBIDDEN_PROOF_LEAK_KEYS` & narrative markers).
     - Rejects self-approval (`critic_id == proposer_id` or blank identities).
  2. Necessity Grounding:
     - Requires concrete necessity evidence of kind in
       `{"machine_checked_disproof", "concrete_counterexample", "code_grounded_witness"}`
       with non-empty `artifact_ref` and `summary` (rejecting vacuous or
       "proof was hard" justifications).
  3. Non-Weakening, Witness Preservation, Minimality & Audited Approval:
     - Any proposal with `change_class == "weakening"` or
       `weakens_security_or_guarantee == True` is unconditionally REJECTED and
       returned with `verdict = "ESCALATE_BUG_CANDIDATE"`.
     - Requires `preserves_nonvacuity_witnesses is True` and at least one
       checked witness ID (`verified_witness_ids`).
     - Enforces minimal bounded diffs (`len(changed_files) <= max_files` and
       `1 <= changed_lines <= max_lines`).
     - Any proposal touching trusted assumptions (`touches_trusted_assumptions`)
       requires an explicit `principal_approval_id` distinct from both
       `proposer_id` and `critic_id` (`REQUIRES_PRINCIPAL_APPROVAL` otherwise).
  4. Hash-Chained Audit Log (`amendments.jsonl`):
     - Appends canonical SHA-256 hash-chained decision entries and verifies
       chain integrity fail-closed (`verify_amendment_log`).

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from guards.pple_receipt import find_pii_or_local_paths

AMENDMENT_SCHEMA_VERSION = "physproof-spec-amendment/v1"
AMENDMENT_LOG_SCHEMA_VERSION = "physproof-spec-amendment-log/v1"
GENESIS_CHAIN_HASH = "0" * 64

VALID_CHANGE_CLASSES = frozenset(
    {"initial", "tightening", "neutral_alignment", "refactor", "weakening"}
)
VALID_NECESSITY_KINDS = frozenset(
    {"machine_checked_disproof", "concrete_counterexample", "code_grounded_witness"}
)
FORBIDDEN_PROOF_LEAK_KEYS = frozenset(
    {
        "proof_attempt",
        "proof_attempts",
        "proof_body",
        "prover_dialogue",
        "prover_transcript",
        "tactic_log",
        "tactic_trace",
        "agent_chat",
    }
)
_PROOF_LEAK_MARKERS_RE = re.compile(
    r"(?i)\b(?:tactic\s+state|unsolved\s+goals|prover\s+transcript|proof\s+attempt\s+failed|please\s+accept\s+this\s+amendment|easier\s+to\s+prove)\b"
)

DEFAULT_MAX_FILES = 1
DEFAULT_MAX_LINES = 25


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _iter_nested_keys_and_strings(obj: Any, prefix: str = "") -> list[tuple[str, str, bool]]:
    """Collect (path, text, is_key) for all nested keys and string leaves."""
    out: list[tuple[str, str, bool]] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            child = f"{prefix}.{ks}" if prefix else ks
            out.append((child, ks, True))
            out.extend(_iter_nested_keys_and_strings(v, child))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_iter_nested_keys_and_strings(item, f"{prefix}[{i}]"))
    elif isinstance(obj, str):
        out.append((prefix, obj, False))
    return out


def validate_spec_amendment(
    proposal: Mapping[str, Any],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_lines: int = DEFAULT_MAX_LINES,
) -> dict[str, Any]:
    """Validate a specification amendment proposal strictly fail-closed."""
    violations: list[str] = []
    verdict = "APPROVED"

    if not isinstance(proposal, Mapping):
        return {
            "schema": AMENDMENT_SCHEMA_VERSION,
            "ok": False,
            "accepted": False,
            "verdict": "REJECTED",
            "violations": ["proposal_not_mapping"],
            "proposal_sha256": _sha256_obj(str(proposal)),
        }

    # 0. Schema check
    if proposal.get("schema") != AMENDMENT_SCHEMA_VERSION:
        violations.append(
            f"schema_mismatch: expected {AMENDMENT_SCHEMA_VERSION!r}, got {proposal.get('schema')!r}"
        )

    amendment_id = str(proposal.get("amendment_id") or "").strip()
    if not amendment_id:
        violations.append("missing_amendment_id")

    target_decl = str(proposal.get("target_decl") or "").strip()
    if not target_decl:
        violations.append("missing_target_decl")

    # 1. Proof-blindness firewall (no leaked proof attempts / prover transcripts / PII)
    for path, val, is_key in _iter_nested_keys_and_strings(proposal):
        if is_key:
            raw_key = val.strip().lower()
            if raw_key in FORBIDDEN_PROOF_LEAK_KEYS:
                violations.append(f"proof_blindness_violation_key: {path}")
        if _PROOF_LEAK_MARKERS_RE.search(val):
            violations.append(f"proof_blindness_violation_text: {path}")
        if find_pii_or_local_paths(val):
            violations.append(f"pii_or_local_path_leak: {path}")

    # 2. Anti-collusion: distinct non-empty proposer and proof-blind critic
    proposer_id = str(proposal.get("proposer_id") or "").strip()
    critic_id = str(proposal.get("critic_id") or "").strip()
    if not proposer_id:
        violations.append("missing_proposer_id")
    if not critic_id:
        violations.append("missing_critic_id")
    elif proposer_id and critic_id == proposer_id:
        violations.append(f"anti_collusion_self_approval: critic_id == proposer_id ({critic_id!r})")

    # 3. Rule 1 — Necessity evidence
    nec = proposal.get("necessity_evidence")
    if not isinstance(nec, Mapping):
        violations.append("missing_necessity_evidence")
    else:
        nec_kind = str(nec.get("kind") or "").strip()
        nec_ref = str(nec.get("artifact_ref") or "").strip()
        nec_summary = str(nec.get("summary") or "").strip()
        if nec_kind not in VALID_NECESSITY_KINDS:
            violations.append(
                f"invalid_necessity_kind: {nec_kind!r} not in {sorted(VALID_NECESSITY_KINDS)}"
            )
        if not nec_ref:
            violations.append("missing_necessity_artifact_ref")
        if len(nec_summary) < 12:
            violations.append("insufficient_necessity_summary")

    # 4. Rule 2 — Non-weakening & non-vacuity witness preservation
    change_class = str(proposal.get("change_class") or "").strip()
    weakens_flag = proposal.get("weakens_security_or_guarantee")
    if change_class not in VALID_CHANGE_CLASSES:
        violations.append(
            f"invalid_change_class: {change_class!r} not in {sorted(VALID_CHANGE_CLASSES)}"
        )
    if not isinstance(weakens_flag, bool):
        violations.append("weakens_security_or_guarantee_must_be_bool")

    is_weakening = change_class == "weakening" or weakens_flag is True
    if is_weakening:
        violations.append(
            "security_weakening_forbidden: escalate to principal as potential bug_candidate"
        )
        verdict = "ESCALATE_BUG_CANDIDATE"

    preserves_witnesses = proposal.get("preserves_nonvacuity_witnesses")
    witness_ids = proposal.get("verified_witness_ids")
    if preserves_witnesses is not True:
        violations.append("nonvacuity_witnesses_not_preserved")
    if not isinstance(witness_ids, list) or not witness_ids or not all(
        isinstance(w, str) and w.strip() for w in witness_ids
    ):
        violations.append("missing_verified_witness_ids")

    # 5. Rule 3 — Minimality & trusted-assumption principal approval
    changed_files = proposal.get("changed_files")
    if not isinstance(changed_files, list) or not changed_files or not all(
        isinstance(f, str) and f.strip() for f in changed_files
    ):
        violations.append("missing_changed_files")
    elif len(changed_files) > max_files:
        violations.append(f"amendment_not_minimal_files: {len(changed_files)} > {max_files}")

    changed_lines = proposal.get("changed_lines")
    if isinstance(changed_lines, bool) or not isinstance(changed_lines, int) or changed_lines < 1:
        violations.append("changed_lines_must_be_positive_int")
    elif changed_lines > max_lines:
        violations.append(f"amendment_not_minimal_lines: {changed_lines} > {max_lines}")

    touches_trusted = proposal.get("touches_trusted_assumptions")
    if not isinstance(touches_trusted, bool):
        violations.append("touches_trusted_assumptions_must_be_bool")
    elif touches_trusted:
        approval_id = str(proposal.get("principal_approval_id") or "").strip()
        if not approval_id:
            violations.append("missing_principal_approval_for_trusted_assumption_change")
            if verdict == "APPROVED":
                verdict = "REQUIRES_PRINCIPAL_APPROVAL"
        elif approval_id in (proposer_id, critic_id):
            violations.append("principal_approval_must_be_distinct_from_proposer_and_critic")
            if verdict == "APPROVED":
                verdict = "REQUIRES_PRINCIPAL_APPROVAL"

    if violations and verdict == "APPROVED":
        verdict = "REJECTED"

    ok = len(violations) == 0
    return {
        "schema": AMENDMENT_SCHEMA_VERSION,
        "amendment_id": amendment_id,
        "target_decl": target_decl,
        "change_class": change_class,
        "ok": ok,
        "accepted": ok,
        "verdict": verdict,
        "violations": violations,
        "proposal_sha256": _sha256_obj(proposal),
    }


def _log_lines(log_path: Path) -> list[str]:
    # Only "\n" ends an entry: str.splitlines() would also split at U+2028, U+2029 and U+0085 inside a text
    return [ln for ln in log_path.read_text(encoding="utf-8").split("\n") if ln.strip()]


def append_amendment_log(
    log_path: Path,
    proposal: Mapping[str, Any],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_lines: int = DEFAULT_MAX_LINES,
) -> dict[str, Any]:
    """Validate a proposal and append a SHA-256 hash-chained decision entry to JSONL."""
    result = validate_spec_amendment(proposal, max_files=max_files, max_lines=max_lines)
    prev_hash = GENESIS_CHAIN_HASH
    seq = 1
    if log_path.is_file():
        lines = _log_lines(log_path)
        if lines:
            last = json.loads(lines[-1])
            prev_hash = str(last.get("entry_sha256") or "")
            seq = int(last.get("seq") or len(lines)) + 1

    body = {
        "schema": AMENDMENT_LOG_SCHEMA_VERSION,
        "seq": seq,
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prev_entry_sha256": prev_hash,
        "result": result,
    }
    entry = dict(body)
    entry["entry_sha256"] = _sha256_obj(body)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def verify_amendment_log(log_path: Path, *, known_tip: str | None = None) -> dict[str, Any]:
    """Verify hash-chain continuity and schema of an `amendments.jsonl` audit log.

    A log whose last entries were cut off is still a valid chain. To notice that, pass `known_tip`: the
    `chain_tip` of an earlier verification, kept outside the log. `known_tip_checked` says whether that was done.
    """
    if not log_path.is_file():
        return {"ok": False, "entries": 0, "violations": [f"missing_log: {log_path}"]}
    lines = _log_lines(log_path)
    violations: list[str] = []
    if not lines:
        violations.append("empty_log")
    expected_prev = GENESIS_CHAIN_HASH
    tip_found = False
    for idx, raw in enumerate(lines, start=1):
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError as exc:
            violations.append(f"line_{idx}_invalid_json: {exc}")
            break
        if entry.get("schema") != AMENDMENT_LOG_SCHEMA_VERSION:
            violations.append(f"line_{idx}_schema_mismatch")
        if entry.get("seq") != idx:
            violations.append(f"line_{idx}_seq_mismatch: got {entry.get('seq')}")
        if entry.get("prev_entry_sha256") != expected_prev:
            violations.append(f"line_{idx}_prev_hash_mismatch")
        body = {k: v for k, v in entry.items() if k != "entry_sha256"}
        recomputed = _sha256_obj(body)
        if entry.get("entry_sha256") != recomputed:
            violations.append(f"line_{idx}_entry_hash_tampered")
        expected_prev = str(entry.get("entry_sha256") or "")
        tip_found = tip_found or expected_prev == known_tip
    if known_tip is not None and not tip_found:
        violations.append(f"known_tip_missing: {known_tip!r} is not in the log, so entries were removed or replaced")
    return {
        "ok": len(violations) == 0,
        "entries": len(lines),
        "chain_tip": expected_prev,
        "known_tip_checked": known_tip is not None,
        "violations": violations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Standalone Proof-Blind Spec Amendment Critic (CNL-20261209-2612 Phase 0)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a single amendment proposal JSON file")
    p_val.add_argument("--proposal", type=Path, required=True)
    p_val.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    p_val.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)

    p_log = sub.add_parser("log", help="Validate and append a proposal to a hash-chained JSONL log")
    p_log.add_argument("--proposal", type=Path, required=True)
    p_log.add_argument("--log", type=Path, required=True)
    p_log.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    p_log.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)

    p_ver = sub.add_parser("verify-log", help="Verify hash-chain integrity of an amendments.jsonl log")
    p_ver.add_argument("--log", type=Path, required=True)
    p_ver.add_argument("--known-tip", help="chain_tip of an earlier verify-log run; must still be in the log")

    args = ap.parse_args(argv)
    if args.cmd == "validate":
        prop = json.loads(args.proposal.read_text(encoding="utf-8"))
        res = validate_spec_amendment(prop, max_files=args.max_files, max_lines=args.max_lines)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1
    if args.cmd == "log":
        prop = json.loads(args.proposal.read_text(encoding="utf-8"))
        entry = append_amendment_log(
            args.log, prop, max_files=args.max_files, max_lines=args.max_lines
        )
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return 0 if entry["result"]["ok"] else 1
    if args.cmd == "verify-log":
        rep = verify_amendment_log(args.log, known_tip=args.known_tip)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["ok"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
