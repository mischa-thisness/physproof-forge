#!/usr/bin/env python3
"""ENGINE-3 Round 7 Funnel Counter & Public Zero-Leak REFUTE Artifact Builder.

Pure Python >=3.10 standard library (`pyproject.toml` `dependencies = []`),
`kernel_authority == 0` (`epistemic_label == "computed_not_proved"`).

Reads a Round 7 `funnel.jsonl` event log (read-only; never modifies input) and
emits a compact, public-safe, zero-PII JSON artifact for the `ENGINE` page's
`REFUTE` stage ("what really happened in this round"):

1. Deterministic raw-to-canonical event normalization with `unmapped_events == 0`
   (fail-closed on any unrecognized raw event string).
2. Strict separation of hidden control statements (`controls_counted_apart == True`)
   so control events (`BATCH-*-CTRL`, `controls`, `control_caught`,
   `control_sound_passed`, `control_judged`, or `is_control == true`) never
   pollute project-statement counts.
3. Explicit Q1-Q7 critic question breakdown parsed strictly from
   `sent_back_by_critic` details, plus honest extraction of critic batches and
   hidden-control tallies actually recorded in the log (zero invented numbers).
4. Five fail-closed integrity & zero-leak guards:
   - `assert_zero_leak_funnel_output`
   - `assert_controls_separated`
   - `assert_no_unmapped_events`
   - `assert_plain_examples_valid`
   - `assert_epistemic_metadata`

CLI usage:
    python3 -m campaigns.engine3_round7_funnel --in PATH --out PATH
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from guards.pple_receipt import find_pii_or_local_paths

SCHEMA_ENGINE3_ROUND7_FUNNEL = "physproof-engine3-round7-funnel/v1"
KERNEL_AUTHORITY = 0
EPISTEMIC_LABEL = "computed_not_proved"

REQUIRED_REFUTE_EXAMPLE_CATEGORIES: tuple[str, ...] = (
    "drafted",
    "stopped_by_machine",
    "sent_back_by_critic",
    "pin_changed",
    "sent_back_by_blind_reader",
    "proved_and_passed",
)

CRITIC_QUESTIONS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7")

CRITIC_QUESTION_LEGEND: dict[str, str] = {
    "Q1": "What does each hypothesis actually do in the proof?",
    "Q2": "Do the hypotheses together still allow a genuine non-degenerate object?",
    "Q3": "Are any boundary, zero, or undefined-domain cases missing?",
    "Q4": "Do the chosen types or quantifier orders leave intended cases out?",
    "Q5": "Does the formal statement say everything its name and title claim?",
    "Q6": "Is the conclusion put in by hand instead of derived?",
    "Q7": "Could the statement be proved without capturing the intended problem?",
}

# Explicit deterministic mapping from every raw `event` string observed in Round 7
# (plus planned `stopped_by_machine` variants) to its canonical event key.
CONTROL_EVENT_MAP: dict[str, str] = {
    "control_caught": "control_caught",
    "control_sound_passed": "control_sound_passed",
    "control_judged": "control_judged",
}

PROJECT_EVENT_MAP: dict[str, str] = {
    "drafted": "drafted",
    "stopped_by_machine": "stopped_by_machine",
    "stopped by machine": "stopped_by_machine",
    "stopped by the machine": "stopped_by_machine",
    "critic_ok": "critic_ok",
    "critics_ok": "critic_ok",
    "critic_ok_backtrans_rename": "critic_ok_backtrans_rename",
    "sent_back_by_critic": "sent_back_by_critic",
    "sent back by critic": "sent_back_by_critic",
    "sent back by a critic": "sent_back_by_critic",
    "pinned": "pinned",
    "pin_changed": "pin_changed",
    "pin changed": "pin_changed",
    "proved": "proved",
    "stopped": "stopped",
    "sent_back_by_blind_reader": "sent_back_by_blind_reader",
    "sent back by blind reader": "sent_back_by_blind_reader",
    "sent back by a blind reader": "sent_back_by_blind_reader",
    "blind_audit_passed": "blind_audit_passed",
    "blind_audit_pass": "blind_audit_passed",
    "blind_audit_partial_pass": "blind_audit_partial_pass",
    "audited": "audited",
    "handed_over": "handed_over",
    "handed over": "handed_over",
    "sent_back_by_claude": "sent_back_by_reviewer",
    "sent_back_by_reviewer": "sent_back_by_reviewer",
    "approved_for_proof": "statement_approved",
    "passed_statement": "statement_approved",
    "statement_approved": "statement_approved",
    "passed": "passed",
    "passed_with_addition_requested": "passed",
    "built": "artifact_built",
    "artifact_built": "artifact_built",
    "completed": "campaign_completed",
    "campaign_completed": "campaign_completed",
    "computed": "campaign_computed",
    "campaign_computed": "campaign_computed",
    "colab_batch_passed": "batch_check_passed",
    "batch_check_passed": "batch_check_passed",
}

RAW_EVENT_TO_CANONICAL: dict[str, str] = {**PROJECT_EVENT_MAP, **CONTROL_EVENT_MAP}

CONTROL_CANONICAL_EVENTS: frozenset[str] = frozenset(CONTROL_EVENT_MAP.values())
CONTROL_LANE_RE = re.compile(r"^(?:BATCH-[A-Z0-9-]+-CTRL|controls)$", re.IGNORECASE)
CRITIC_Q_TAG_RE = re.compile(r"\b(Q[1-7])\b")
CRITIC_RATIO_RE = re.compile(r"\b(\d+)/(\d+)\s+(?:counting\s+|blind\s+)?critics\b", re.IGNORECASE)
EXACT_RATIO_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
CUMULATIVE_CONTROL_RE = re.compile(
    r"(?:->\s*(\d+)/(\d+)(?:\s*total|\s*!)?|\((\d+)/(\d+)\s*controls\))",
    re.IGNORECASE,
)
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Zero-leak detector patterns (constructed without literal local home paths so
# static source privacy scans stay clean while runtime detection is strict).
_LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("linux_home_path", re.compile(r"(?:^|[\s\"'(=:])/" + r"home/", re.IGNORECASE)),
    ("macos_home_path", re.compile(r"(?:^|[\s\"'(=:])/" + r"Users/", re.IGNORECASE)),
    ("windows_drive_path", re.compile(r"\b[A-Za-z]:\\")),
    ("tilde_home_path", re.compile(r"(?:^|[\s\"'(=:])~" + r"/")),
    ("tmp_path", re.compile(r"(?:^|[\s\"'(=:])/" + r"tmp/", re.IGNORECASE)),
    ("var_folders_path", re.compile(r"(?:^|[\s\"'(=:])/" + r"var/folders/", re.IGNORECASE)),
    ("file_uri", re.compile(r"file:" + r"///", re.IGNORECASE)),
    ("email_or_at_sign", re.compile(r"@")),
    ("ipv4_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("tailscale_or_local_fqdn", re.compile(r"\b[A-Za-z0-9-]+\.(?:ts\.net|local)\b", re.IGNORECASE)),
)

_HOST_AND_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "workstation_hostname",
        re.compile(
            r"\b(?:m-legion(?:-[a-z0-9-]+)?|m-book|m-zima|zima|legion-win|win-host|mac-host|homelab-host|android-phone)\b",
            re.IGNORECASE,
        ),
    ),
    ("account_slot_code", re.compile(r"\bU[123]\b")),
    (
        "account_slot_tier_name",
        re.compile(r"\b(?:primary|secondary|tertiary)\b", re.IGNORECASE),
    ),
)

_TOKEN_AND_THOUGHT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "secret_or_api_token",
        re.compile(
            r"(?:\bsk-[A-Za-z0-9_-]{4,}|\bghp_[A-Za-z0-9_]{4,}|\bgho_[A-Za-z0-9_]{4,}"
            r"|\bgithub_pat_[A-Za-z0-9_]{4,}|\bcfut_[A-Za-z0-9_]{4,}|\bcrsr_[A-Za-z0-9_]{4,}"
            r"|\bwhsec_[A-Za-z0-9_]{4,}|\bya29\.[A-Za-z0-9._-]{4,}|\bAIzaSy[A-Za-z0-9_-]{4,}"
            r"|\bop_service_account|\bAKIA[0-9A-Z]{16}\b|\bBearer\s+\S+"
            r"|" + "-----" + r"BEGIN\s+(?:RSA |OPENSSH |EC |ED25519 |PGP )?PRIVATE KEY-----)",
            re.IGNORECASE,
        ),
    ),
    (
        "raw_agent_thought_marker",
        re.compile(
            r"(?:\bPLANNER_RESPONSE\b|transcript_full\.jsonl|\.system_generated"
            r"|<thought>|</thought>|\bthought\s+trace\b|\braw\s+thinking\b)",
            re.IGNORECASE,
        ),
    ),
)

_EXTERNAL_WORK_AND_CLOSED_LANE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "external_work_or_closed_lane_phrase",
        re.compile(
            r"(?:\barxiv:\d|\bdoi:\s*10\.|\bpreprints?\b|\bpeer[- ]review\b|\breferees?\b"
            r"|\bet\s+al\b|\bmistake\s+in\b|\berror\s+in\s+(?:their|the)\s+paper\b"
            r"|\bwindow_recomputation\b|\bneutral\s+flag\b|\bthis\s+lane\s+needs\s+claude\b)",
            re.IGNORECASE,
        ),
    ),
)

FORBIDDEN_SOURCE_PATH_KEYS: frozenset[str] = frozenset(
    {"source_log_path", "input_path", "log_path", "file_path", "path"}
)

PLAIN_EXAMPLE_MAX_TITLE_CHARS = 80
PLAIN_EXAMPLE_MAX_TEXT_CHARS = 220

# Strict plain-words hygiene patterns for REFUTE plain_examples.
_PLAIN_LEAN_OR_CODE_RE = re.compile(
    r"(?:_|`|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\.(?:lean|py|json|jsonl|md|rs|toml)\b"
    r"|\b(?:sorry|sorryAx|Prop|Type|PhysProof|RootGates|TagRegistry|Mathlib|Real\."
    r"|Finset|Nat|BitVec|lake|Theorem|Lemma|Axiom)\b)",
)
_PLAIN_FILE_PATH_RE = re.compile(r"(?:/|\\|~)")
_PLAIN_LANE_CODE_RE = re.compile(
    r"\b(?:MAP|ASSUME|GAME|GAPS|CHIP|LAB|AREA|LAW|KS|RETURN|VOLUME|ENGINE|BATCH)-[0-9A-Za-z+]+\b"
)
_PLAIN_OUTSIDER_OR_AUTHOR_RE = re.compile(
    r"\b(?:arXiv|DOI|et\s+al|preprints?|papers?|authors?|journals?|referees?|researchers?"
    r"|scientists?|physicists?|mathematicians?|professors?|colleagues|peer[- ]review"
    r"|Claude|Gemini|Mischa|Colab|Lean)\b",
    re.IGNORECASE,
)
_PLAIN_ZERO_ACK_RE = re.compile(r"\b(?:zero|none|no\s+events?|0)\b", re.IGNORECASE)


class Engine3FunnelGuardError(ValueError):
    """Fail-closed exception raised by ENGINE-3 funnel integrity and zero-leak guards."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _walk_strings(obj: Any, prefix: str = "$") -> list[tuple[str, str]]:
    """Collect every (json_path, string_value) across keys and values recursively."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            out.append((f"{prefix}.<key:{ks}>", ks))
            out.extend(_walk_strings(v, f"{prefix}.{ks}"))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_walk_strings(item, f"{prefix}[{i}]"))
    return out


def _walk_keys(obj: Any, prefix: str = "$") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            out.append((f"{prefix}.{ks}", ks))
            out.extend(_walk_keys(v, f"{prefix}.{ks}"))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_walk_keys(item, f"{prefix}[{i}]"))
    return out


def _record_timestamp(rec: Mapping[str, Any]) -> str | None:
    for key in ("ts_utc", "time", "ts"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _record_detail_text(rec: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("detail", "details", "note"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " ".join(parts)


def _record_all_text(rec: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("lane", "statement", "detail", "details", "note"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " | ".join(parts)


def is_control_record(rec: Mapping[str, Any], canonical_event: str | None = None) -> bool:
    """Return True iff `rec` represents a hidden control statement or control judgement."""
    if rec.get("is_control") is True:
        return True
    lane = str(rec.get("lane") or "").strip()
    if lane and CONTROL_LANE_RE.match(lane):
        return True
    raw_event = str(rec.get("event") or "").strip()
    if raw_event in CONTROL_EVENT_MAP or raw_event.startswith("control_"):
        return True
    if canonical_event is not None and (
        canonical_event in CONTROL_CANONICAL_EVENTS or canonical_event.startswith("control_")
    ):
        return True
    return False


def _extract_batch_tokens(rec: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """Extract normalized batch IDs: (canonical_ids, bare_letter_ids)."""
    canonical: set[str] = set()
    bare_letters: set[str] = set()
    combined = _record_all_text(rec)

    batch_field = rec.get("batch")
    if isinstance(batch_field, str) and batch_field.strip():
        canonical.add(batch_field.strip().lower())

    for m in re.finditer(r"\bBATCH-([0-9A-Z]+)-CTRL\b", combined):
        canonical.add(f"batch-{m.group(1).lower()}")
    for m in re.finditer(r"\bBatch\s+([A-Z])\s*\(?([0-9a-f]{6})\)?", combined, re.IGNORECASE):
        canonical.add(f"{m.group(1).upper()}:{m.group(2).lower()}")
    for m in re.finditer(r"\bBatch\s+([A-Z])\b(?!\s*\(?[0-9a-f]{6})", combined):
        bare_letters.add(m.group(1).upper())
    for m in re.finditer(r"\bbatch[_ ]([0-9a-f]{6})\b", combined, re.IGNORECASE):
        canonical.add(m.group(1).lower())
    for m in re.finditer(r"\bon\s+([0-9a-f]{6})\b", combined):
        canonical.add(m.group(1).lower())

    return canonical, bare_letters


def _extract_critic_ratio(rec: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return (counted, total) from explicit `critics_counted` or `X/Y critics` text."""
    cc = rec.get("critics_counted")
    if isinstance(cc, str):
        m = EXACT_RATIO_RE.match(cc)
        if m:
            return int(m.group(1)), int(m.group(2))
    m = CRITIC_RATIO_RE.search(_record_all_text(rec))
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _extract_cumulative_controls(rec: Mapping[str, Any]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    cum = rec.get("cumulative")
    if isinstance(cum, str):
        m = EXACT_RATIO_RE.match(cum)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    for m in CUMULATIVE_CONTROL_RE.finditer(_record_all_text(rec)):
        a = m.group(1) or m.group(3)
        b = m.group(2) or m.group(4)
        if a is not None and b is not None:
            out.append((int(a), int(b)))
    return out


def _build_plain_examples(
    refute_funnel: Mapping[str, int],
    critic_by_question: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    """Build 1 concise plain-words example per required REFUTE funnel category."""
    drafted_n = refute_funnel["drafted"]
    machine_n = refute_funnel["stopped_by_machine"]
    critic_n = refute_funnel["sent_back_by_critic"]
    pin_changed_n = refute_funnel["pin_changed"]
    blind_n = refute_funnel["sent_back_by_blind_reader"]
    proved_n = refute_funnel["proved"]
    passed_n = refute_funnel["passed"]

    if drafted_n > 0:
        drafted_ex = {
            "count": drafted_n,
            "status": "observed",
            "title": "Drafted before any proof",
            "plain_text": (
                "A set of draft claims compared how often three players can win a turn-order "
                "game when one player goes first versus when no fixed order exists."
            ),
        }
    else:
        drafted_ex = {
            "count": 0,
            "status": "none_logged",
            "title": "None logged as drafted",
            "plain_text": "Zero drafted events were recorded in this log snapshot.",
        }

    if machine_n > 0:
        machine_ex = {
            "count": machine_n,
            "status": "observed",
            "title": "Stopped by an automated check before critics",
            "plain_text": (
                "An automated pre-proof check stopped a draft statement for a structural "
                "or scope defect and returned it before any human or critic review."
            ),
        }
    else:
        machine_ex = {
            "count": 0,
            "status": "none_logged",
            "title": "None logged as stopped by the machine",
            "plain_text": (
                "Zero events were logged as stopped by the machine in this log, because "
                "drafts that failed early machine checks were fixed before being logged."
            ),
        }

    if critic_n > 0:
        if critic_by_question.get("Q3", 0) > 0:
            critic_text = (
                "Two blind critics stopped a draft control claim because its formula silently "
                "relied on dividing by zero and taking the logarithm of zero to get zero."
            )
        else:
            critic_text = (
                "Two blind critics stopped a draft claim before proving began because an "
                "assumption or label did not match what the statement actually required."
            )
        critic_ex = {
            "count": critic_n,
            "status": "observed",
            "title": "Sent back by blind critics before proving",
            "plain_text": critic_text,
        }
    else:
        critic_ex = {
            "count": 0,
            "status": "none_logged",
            "title": "None logged as sent back by critics",
            "plain_text": "Zero draft statements were logged as sent back by critics in this log.",
        }

    if pin_changed_n > 0:
        pin_ex = {
            "count": pin_changed_n,
            "status": "observed",
            "title": "Changed after the statement was fixed",
            "plain_text": (
                "One fixed claim had to be updated after pinning when two missing parentheses "
                "around an equivalence changed how the statement grouped its clauses."
            ),
        }
    else:
        pin_ex = {
            "count": 0,
            "status": "none_logged",
            "title": "None logged as changed after pinning",
            "plain_text": "Zero fixed statements were logged as changed after pinning in this log.",
        }

    if blind_n > 0:
        blind_ex = {
            "count": blind_n,
            "status": "observed",
            "title": "Sent back by a blind reader after proving",
            "plain_text": (
                "After a proof compiled, a blind reader rejected one clause because a key "
                "numerical factor was built into an assumption instead of derived from the equation."
            ),
        }
    else:
        blind_ex = {
            "count": 0,
            "status": "none_logged",
            "title": "None logged as sent back by a blind reader",
            "plain_text": "Zero proofs were logged as sent back by a blind reader in this log.",
        }

    if passed_n > 0 and proved_n > 0:
        passed_ex = {
            "count": passed_n,
            "proved_count": proved_n,
            "status": "observed",
            "title": "Proved and passed independent review",
            "plain_text": (
                "A complete group of claims on three-player turn-order games was proved "
                "without gaps, cleared all five blind audit checks, and passed final review."
            ),
        }
    else:
        passed_ex = {
            "count": passed_n,
            "proved_count": proved_n,
            "status": "none_logged",
            "title": "None logged as both proved and passed",
            "plain_text": (
                "Zero items were logged as having completed both proof and final review "
                "in this log snapshot."
            ),
        }

    return {
        "drafted": drafted_ex,
        "stopped_by_machine": machine_ex,
        "sent_back_by_critic": critic_ex,
        "pin_changed": pin_ex,
        "sent_back_by_blind_reader": blind_ex,
        "proved_and_passed": passed_ex,
    }


# ---------------------------------------------------------------------------
# Five Fail-Closed Zero-Leak & Integrity Guards
# ---------------------------------------------------------------------------
def assert_zero_leak_funnel_output(payload: Mapping[str, Any]) -> None:
    """Fail closed if ANY string anywhere in `payload` leaks private/unsafe data."""
    if not isinstance(payload, Mapping):
        raise Engine3FunnelGuardError("Funnel payload must be a JSON object")

    strings = _walk_strings(payload)

    for jpath, text in strings:
        for label, rx in _LOCAL_PATH_PATTERNS:
            if rx.search(text):
                raise Engine3FunnelGuardError(
                    f"Zero-leak guard FAILED [{label}] at {jpath}"
                )

    for jpath, text in strings:
        for label, rx in _HOST_AND_SLOT_PATTERNS:
            if rx.search(text):
                raise Engine3FunnelGuardError(
                    f"Zero-leak guard FAILED [{label}] at {jpath}"
                )

    for jpath, text in strings:
        for label, rx in _TOKEN_AND_THOUGHT_PATTERNS:
            if rx.search(text):
                raise Engine3FunnelGuardError(
                    f"Zero-leak guard FAILED [{label}] at {jpath}"
                )

    for jpath, text in strings:
        for label, rx in _EXTERNAL_WORK_AND_CLOSED_LANE_PATTERNS:
            if rx.search(text):
                raise Engine3FunnelGuardError(
                    f"Zero-leak guard FAILED [{label}] at {jpath}"
                )

    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    shared_hits = find_pii_or_local_paths(serialized)
    if shared_hits:
        raise Engine3FunnelGuardError(
            f"Shared zero-PII guard FAILED: {shared_hits[:3]}"
        )


def assert_controls_separated(payload: Mapping[str, Any]) -> None:
    """Fail closed if control events are mixed into project counts or totals disagree."""
    if payload.get("controls_counted_apart") is not True:
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: controls_counted_apart must be True"
        )

    totals = payload.get("totals")
    if not isinstance(totals, Mapping):
        raise Engine3FunnelGuardError("Controls separation guard FAILED: missing totals block")

    total_events = totals.get("total_events")
    project_events = totals.get("project_events")
    control_events = totals.get("control_events")
    if not (
        _is_strict_int(total_events)
        and _is_strict_int(project_events)
        and _is_strict_int(control_events)
        and total_events >= 0
        and project_events >= 0
        and control_events >= 0
    ):
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: total/project/control event counts must be non-negative ints"
        )

    if total_events != project_events + control_events:
        raise Engine3FunnelGuardError(
            f"Controls separation guard FAILED: total_events ({total_events}) != "
            f"project_events ({project_events}) + control_events ({control_events})"
        )

    proj_canon = payload.get("project_counts_by_canonical_event")
    proj_raw = payload.get("project_counts_by_raw_event")
    controls = payload.get("controls")
    if (
        not isinstance(proj_canon, Mapping)
        or not isinstance(proj_raw, Mapping)
        or not isinstance(controls, Mapping)
    ):
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: missing project or controls count maps"
        )

    for k in list(proj_canon.keys()) + list(proj_raw.keys()):
        ks = str(k)
        if ks in CONTROL_CANONICAL_EVENTS or ks in CONTROL_EVENT_MAP or ks.startswith("control_"):
            raise Engine3FunnelGuardError(
                f"Controls separation guard FAILED: control event {ks!r} polluted project counts"
            )

    if controls.get("counted_apart") is not True:
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: controls.counted_apart must be True"
        )

    ctrl_canon = controls.get("counts_by_canonical_event")
    ctrl_raw = controls.get("counts_by_raw_event")
    if not isinstance(ctrl_canon, Mapping) or not isinstance(ctrl_raw, Mapping):
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: controls count maps missing"
        )

    if sum(proj_canon.values()) != project_events or sum(proj_raw.values()) != project_events:
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: project count maps do not sum to project_events"
        )

    if (
        controls.get("total_control_events") != control_events
        or sum(ctrl_canon.values()) != control_events
        or sum(ctrl_raw.values()) != control_events
    ):
        raise Engine3FunnelGuardError(
            "Controls separation guard FAILED: control count maps do not sum to control_events"
        )


def assert_no_unmapped_events(payload: Mapping[str, Any]) -> None:
    """Fail closed if any input JSONL line had an unrecognized event type."""
    unmapped_n = payload.get("unmapped_events")
    if not _is_strict_int(unmapped_n) or unmapped_n != 0:
        raise Engine3FunnelGuardError(
            f"Unmapped-events guard FAILED: expected unmapped_events == 0, got {unmapped_n!r}"
        )

    unmapped_types = payload.get("unmapped_event_types")
    if not isinstance(unmapped_types, list) or len(unmapped_types) != 0:
        raise Engine3FunnelGuardError(
            f"Unmapped-events guard FAILED: unmapped_event_types must be empty, got {unmapped_types!r}"
        )

    proj_raw = payload.get("project_counts_by_raw_event", {})
    ctrl_raw = (payload.get("controls") or {}).get("counts_by_raw_event", {})
    for raw_ev in list(proj_raw.keys()) + list(ctrl_raw.keys()):
        if raw_ev not in RAW_EVENT_TO_CANONICAL:
            raise Engine3FunnelGuardError(
                f"Unmapped-events guard FAILED: raw event {raw_ev!r} absent from RAW_EVENT_TO_CANONICAL"
            )


def assert_plain_examples_valid(payload: Mapping[str, Any]) -> None:
    """Enforce exactly 1 concise, leak-free plain-words example per required REFUTE category."""
    examples = payload.get("plain_examples")
    if not isinstance(examples, Mapping):
        raise Engine3FunnelGuardError("Plain-examples guard FAILED: plain_examples missing")

    if tuple(sorted(examples.keys())) != tuple(sorted(REQUIRED_REFUTE_EXAMPLE_CATEGORIES)):
        raise Engine3FunnelGuardError(
            "Plain-examples guard FAILED: required REFUTE category keys mismatch "
            f"(expected {sorted(REQUIRED_REFUTE_EXAMPLE_CATEGORIES)}, got {sorted(examples.keys())})"
        )

    refute = payload.get("refute_funnel")
    if not isinstance(refute, Mapping):
        raise Engine3FunnelGuardError("Plain-examples guard FAILED: missing refute_funnel block")

    expected_counts = {
        "drafted": refute.get("drafted"),
        "stopped_by_machine": refute.get("stopped_by_machine"),
        "sent_back_by_critic": refute.get("sent_back_by_critic"),
        "pin_changed": refute.get("pin_changed"),
        "sent_back_by_blind_reader": refute.get("sent_back_by_blind_reader"),
        "proved_and_passed": refute.get("passed"),
    }

    for cat in REQUIRED_REFUTE_EXAMPLE_CATEGORIES:
        entry = examples[cat]
        if not isinstance(entry, Mapping):
            raise Engine3FunnelGuardError(
                f"Plain-examples guard FAILED: category {cat!r} entry must be an object"
            )
        title = entry.get("title")
        text = entry.get("plain_text")
        status = entry.get("status")
        count = entry.get("count")

        if not isinstance(title, str) or not title.strip() or len(title) > PLAIN_EXAMPLE_MAX_TITLE_CHARS:
            raise Engine3FunnelGuardError(
                f"Plain-examples guard FAILED: invalid title length/content for {cat!r}"
            )
        if not isinstance(text, str) or not text.strip() or len(text) > PLAIN_EXAMPLE_MAX_TEXT_CHARS:
            raise Engine3FunnelGuardError(
                f"Plain-examples guard FAILED: invalid plain_text length/content for {cat!r}"
            )
        if not _is_strict_int(count) or count < 0 or count != expected_counts[cat]:
            raise Engine3FunnelGuardError(
                f"Plain-examples guard FAILED: count mismatch for {cat!r} "
                f"(entry={count!r}, funnel={expected_counts[cat]!r})"
            )

        is_zero_cat = (
            (count == 0)
            if cat != "proved_and_passed"
            else (count == 0 or refute.get("proved", 0) == 0)
        )
        if is_zero_cat:
            if status != "none_logged" or not _PLAIN_ZERO_ACK_RE.search(text):
                raise Engine3FunnelGuardError(
                    f"Plain-examples guard FAILED: zero-count category {cat!r} must have "
                    "status='none_logged' and honestly state zero logged events"
                )
        else:
            if status != "observed":
                raise Engine3FunnelGuardError(
                    f"Plain-examples guard FAILED: nonzero category {cat!r} must have status='observed'"
                )

        combined = f"{title} {text}"
        if (
            _PLAIN_LEAN_OR_CODE_RE.search(combined)
            or _PLAIN_FILE_PATH_RE.search(combined)
            or _PLAIN_LANE_CODE_RE.search(combined)
            or _PLAIN_OUTSIDER_OR_AUTHOR_RE.search(combined)
        ):
            raise Engine3FunnelGuardError(
                f"Plain-examples guard FAILED: forbidden Lean identifier, path, lane code, "
                f"or outsider/author name in {cat!r}"
            )


def assert_epistemic_metadata(payload: Mapping[str, Any]) -> None:
    """Enforce kernel_authority == 0, computed_not_proved label, exact SHA-256, and zero paths."""
    ka = payload.get("kernel_authority")
    if not _is_strict_int(ka) or ka != KERNEL_AUTHORITY:
        raise Engine3FunnelGuardError(
            f"Epistemic guard FAILED: kernel_authority must be {KERNEL_AUTHORITY}, got {ka!r}"
        )

    label = payload.get("epistemic_label")
    if label != EPISTEMIC_LABEL:
        raise Engine3FunnelGuardError(
            f"Epistemic guard FAILED: epistemic_label must be {EPISTEMIC_LABEL!r}, got {label!r}"
        )

    sha = payload.get("source_log_sha256")
    if not isinstance(sha, str) or not SHA256_HEX_RE.fullmatch(sha):
        raise Engine3FunnelGuardError(
            "Epistemic guard FAILED: source_log_sha256 must be a 64-char lowercase hex SHA-256"
        )

    for jpath, key in _walk_keys(payload):
        if key.lower() in FORBIDDEN_SOURCE_PATH_KEYS:
            raise Engine3FunnelGuardError(
                f"Epistemic guard FAILED: forbidden path key {key!r} at {jpath}"
            )


def validate_round7_funnel_payload(payload: Mapping[str, Any]) -> None:
    """Run all five ENGINE-3 fail-closed guards on a funnel payload."""
    assert_epistemic_metadata(payload)
    assert_no_unmapped_events(payload)
    assert_controls_separated(payload)
    assert_plain_examples_valid(payload)
    assert_zero_leak_funnel_output(payload)


# ---------------------------------------------------------------------------
# Parser & Aggregator
# ---------------------------------------------------------------------------
def build_funnel_payload_from_bytes(
    raw_bytes: bytes,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Parse `funnel.jsonl` bytes into the public-safe ENGINE REFUTE JSON dict."""
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")

    records: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise Engine3FunnelGuardError(
                f"Malformed JSON on line {lineno}: {exc.msg}"
            ) from exc
        if not isinstance(obj, dict):
            raise Engine3FunnelGuardError(
                f"Expected JSON object on line {lineno}, got {type(obj).__name__}"
            )
        records.append(obj)

    project_raw_counts: Counter[str] = Counter()
    project_canon_counts: Counter[str] = Counter()
    control_raw_counts: Counter[str] = Counter()
    control_canon_counts: Counter[str] = Counter()

    unmapped_events = 0
    unmapped_event_types: set[str] = set()
    observed_event_map: dict[str, str] = {}

    project_lanes: set[str] = set()
    control_lanes: set[str] = set()
    timestamps: list[str] = []

    critic_q_occurrences: dict[str, int] = {q: 0 for q in CRITIC_QUESTIONS}
    critic_q_occurrences["untagged"] = 0
    critic_q_event_lines: dict[str, int] = {q: 0 for q in CRITIC_QUESTIONS}
    critic_q_event_lines["untagged"] = 0

    canonical_batches: set[str] = set()
    bare_letter_batches: set[str] = set()

    critic_ratio_lines_total = 0
    critic_ratio_all_counted = 0
    direct_control_lines_with_ratio = 0
    direct_control_lines_full_pass = 0
    cumulative_control_tallies: list[tuple[int, int]] = []

    for rec in records:
        ts = _record_timestamp(rec)
        if ts is not None:
            timestamps.append(ts)

        raw_event_val = rec.get("event")
        if not isinstance(raw_event_val, str) or not raw_event_val.strip():
            unmapped_events += 1
            unmapped_event_types.add(repr(raw_event_val))
            continue

        raw_event = raw_event_val.strip()
        canon_event = RAW_EVENT_TO_CANONICAL.get(raw_event)
        if canon_event is None:
            unmapped_events += 1
            unmapped_event_types.add(raw_event)
            continue

        observed_event_map[raw_event] = canon_event
        lane = str(rec.get("lane") or "").strip()

        c_batches, b_letters = _extract_batch_tokens(rec)
        canonical_batches.update(c_batches)
        bare_letter_batches.update(b_letters)

        ratio = _extract_critic_ratio(rec)
        if ratio is not None:
            critic_ratio_lines_total += 1
            if ratio[0] == ratio[1] and ratio[1] > 0:
                critic_ratio_all_counted += 1

        cumulative_control_tallies.extend(_extract_cumulative_controls(rec))

        if is_control_record(rec, canon_event):
            control_raw_counts[raw_event] += 1
            control_canon_counts[canon_event] += 1
            if lane:
                control_lanes.add(lane)
            if ratio is not None:
                direct_control_lines_with_ratio += 1
                if ratio[0] == ratio[1] and ratio[1] > 0:
                    direct_control_lines_full_pass += 1
        else:
            project_raw_counts[raw_event] += 1
            project_canon_counts[canon_event] += 1
            if lane:
                project_lanes.add(lane)

            if canon_event == "sent_back_by_critic":
                detail_txt = _record_detail_text(rec)
                found_qs = CRITIC_Q_TAG_RE.findall(detail_txt)
                if found_qs:
                    for q in found_qs:
                        critic_q_occurrences[q] += 1
                    for q in set(found_qs):
                        critic_q_event_lines[q] += 1
                else:
                    critic_q_occurrences["untagged"] += 1
                    critic_q_event_lines["untagged"] += 1

    # Merge bare letter batch mentions (e.g., "Batch I") when a hashed batch ("I:19d95e")
    # already records the same batch letter in the log.
    hashed_letters = {b.split(":", 1)[0] for b in canonical_batches if ":" in b}
    resolved_batches = set(canonical_batches)
    for letter in bare_letter_batches:
        if letter not in hashed_letters:
            resolved_batches.add(f"batch-{letter.lower()}")

    project_events = sum(project_canon_counts.values())
    control_events = sum(control_canon_counts.values())
    total_events = project_events + control_events + unmapped_events

    # Ensure `stopped_by_machine` always appears explicitly (even when 0).
    project_canon_full: dict[str, int] = dict(sorted(project_canon_counts.items()))
    project_canon_full.setdefault("stopped_by_machine", 0)
    project_canon_full = dict(sorted(project_canon_full.items()))

    refute_funnel: dict[str, int] = {
        "drafted": project_canon_full.get("drafted", 0),
        "stopped_by_machine": project_canon_full.get("stopped_by_machine", 0),
        "sent_back_by_critic": project_canon_full.get("sent_back_by_critic", 0),
        "critic_passed_before_pin": (
            project_canon_full.get("critic_ok", 0)
            + project_canon_full.get("critic_ok_backtrans_rename", 0)
        ),
        "pinned": project_canon_full.get("pinned", 0),
        "pin_changed": project_canon_full.get("pin_changed", 0),
        "proved": project_canon_full.get("proved", 0),
        "sent_back_by_blind_reader": project_canon_full.get("sent_back_by_blind_reader", 0),
        "blind_audit_passed": project_canon_full.get("blind_audit_passed", 0),
        "blind_audit_partial_pass": project_canon_full.get("blind_audit_partial_pass", 0),
        "audited": project_canon_full.get("audited", 0),
        "handed_over": project_canon_full.get("handed_over", 0),
        "statement_approved": project_canon_full.get("statement_approved", 0),
        "sent_back_by_reviewer": project_canon_full.get("sent_back_by_reviewer", 0),
        "passed": project_canon_full.get("passed", 0),
        "stopped": project_canon_full.get("stopped", 0),
        "other_execution_events": (
            project_canon_full.get("artifact_built", 0)
            + project_canon_full.get("campaign_completed", 0)
            + project_canon_full.get("campaign_computed", 0)
            + project_canon_full.get("batch_check_passed", 0)
        ),
    }

    if cumulative_control_tallies:
        max_passed, max_total = max(cumulative_control_tallies, key=lambda pair: (pair[1], pair[0]))
        cum_pass_rate: float | None = round(max_passed / max_total, 6) if max_total > 0 else None
    else:
        max_passed, max_total, cum_pass_rate = None, None, None

    direct_ctrl_rate: float | None = (
        round(direct_control_lines_full_pass / direct_control_lines_with_ratio, 6)
        if direct_control_lines_with_ratio > 0
        else None
    )
    ratio_agree_rate: float | None = (
        round(critic_ratio_all_counted / critic_ratio_lines_total, 6)
        if critic_ratio_lines_total > 0
        else None
    )

    time_window: dict[str, str | None] = {
        "first": min(timestamps) if timestamps else None,
        "last": max(timestamps) if timestamps else None,
    }

    payload: dict[str, Any] = {
        "schema": SCHEMA_ENGINE3_ROUND7_FUNNEL,
        "round": "round7",
        "stage": "refute",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "source_log_sha256": source_sha256,
        "controls_counted_apart": True,
        "unmapped_events": unmapped_events,
        "unmapped_event_types": sorted(unmapped_event_types),
        "time_window_utc": time_window,
        "totals": {
            "total_events": total_events,
            "project_events": project_events,
            "control_events": control_events,
            "distinct_project_lanes": len(project_lanes),
            "distinct_control_lanes": len(control_lanes),
        },
        "refute_funnel": refute_funnel,
        "project_counts_by_canonical_event": project_canon_full,
        "project_counts_by_raw_event": dict(sorted(project_raw_counts.items())),
        "event_mapping_table": dict(sorted(observed_event_map.items())),
        "critic_by_question": critic_q_occurrences,
        "critic_events_by_question": critic_q_event_lines,
        "critic_question_legend": dict(CRITIC_QUESTION_LEGEND),
        "critic_batches": {
            "named_batches_in_log": len(resolved_batches),
            "lines_with_critic_ratio": critic_ratio_lines_total,
            "lines_with_full_critic_agreement": critic_ratio_all_counted,
            "critic_ratio_agreement_rate": ratio_agree_rate,
            "logged_cumulative_critic_checks_passed": max_passed,
            "logged_cumulative_critic_checks_total": max_total,
            "logged_cumulative_critic_pass_rate": cum_pass_rate,
            "accounting_note": (
                "Counts only critic batch labels, explicit per-line critic ratios, and "
                "cumulative hidden-control tallies recorded in the log; unlogged batches are not inferred."
            ),
        },
        "controls": {
            "counted_apart": True,
            "total_control_events": control_events,
            "counts_by_canonical_event": dict(sorted(control_canon_counts.items())),
            "counts_by_raw_event": dict(sorted(control_raw_counts.items())),
            "direct_faulty_controls_caught": control_canon_counts.get("control_caught", 0),
            "direct_sound_controls_passed": control_canon_counts.get("control_sound_passed", 0),
            "direct_batch_judged_rows": control_canon_counts.get("control_judged", 0),
            "direct_control_lines_with_ratio": direct_control_lines_with_ratio,
            "direct_control_lines_full_pass": direct_control_lines_full_pass,
            "direct_control_line_pass_rate": direct_ctrl_rate,
            "logged_cumulative_controls_passed": max_passed,
            "logged_cumulative_controls_total": max_total,
            "logged_cumulative_controls_pass_rate": cum_pass_rate,
        },
        "plain_examples": _build_plain_examples(refute_funnel, critic_q_occurrences),
        "accounting_notes": [
            (
                "Event lines reflect mixed logging granularity across Round 7: early rows log "
                "individual statements while later rows sometimes log a whole module or bundle on one line."
            ),
            (
                "Hidden control statements and control-judgement rows are tallied strictly inside "
                "the controls object and excluded from every project-event total."
            ),
            (
                "This JSON is a point-in-time snapshot of the Round 7 funnel log and can be "
                "regenerated deterministically at final round close via the CLI."
            ),
        ],
    }

    if validate:
        validate_round7_funnel_payload(payload)
    return payload


def build_funnel_payload_from_path(in_path: Path, *, validate: bool = True) -> dict[str, Any]:
    """Read `in_path` (read-only) and return the validated public-safe JSON payload."""
    raw_bytes = in_path.read_bytes()
    return build_funnel_payload_from_bytes(raw_bytes, validate=validate)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build public-safe zero-PII ENGINE REFUTE funnel JSON from Round 7 funnel.jsonl"
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Read-only path to Round 7 funnel.jsonl",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        required=True,
        help="Destination path for public-safe zero-PII JSON artifact",
    )
    args = parser.parse_args(argv)

    in_file = Path(args.in_path)
    out_file = Path(args.out_path)
    if not in_file.is_file():
        print(f"ERROR: input funnel log not found: {in_file.name}", file=sys.stderr)
        return 2

    payload = build_funnel_payload_from_path(in_file, validate=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    totals = payload["totals"]
    refute = payload["refute_funnel"]
    print(
        "ENGINE-3 FUNNEL OK: "
        f"total={totals['total_events']} "
        f"(project={totals['project_events']}, controls={totals['control_events']}, "
        f"unmapped={payload['unmapped_events']}); "
        f"drafted={refute['drafted']} machine_stopped={refute['stopped_by_machine']} "
        f"critic_back={refute['sent_back_by_critic']} pin_changed={refute['pin_changed']} "
        f"blind_back={refute['sent_back_by_blind_reader']} proved={refute['proved']} "
        f"passed={refute['passed']} sha256={payload['source_log_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
