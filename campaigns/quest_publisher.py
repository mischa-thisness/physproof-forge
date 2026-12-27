#!/usr/bin/env python3
"""Append-Only `#lab/quest` & `room=lab` Live Telemetry Publisher (`CNL-20261214-15F6`).

Pure Python >= 3.10 standard library (zero third-party dependencies).
Implements the exact wire contract coordinated with `physproof-live`:

  1. Live event stream (`room=lab`, forever append-only):
       - `POST https://physproof.thisness.us/?room=lab` with `X-PhysProof-Op: ingest`
         (or `op_mode="header"` -> `POST /` with `X-PhysProof-Op: ingest&room=lab`),
         `Authorization: Bearer <LIVE_INGEST_TOKEN>`, `Content-Type: application/json`.
       - Automatically splits oversized batches to stay strictly under Worker limits
         (`<= 256 KiB` bytes, `<= 100` rows per POST) WITHOUT ever truncating events.
  2. Append-only manifest & shard checker and uploader (`PUT /`, `X-PhysProof-File: <key>`).
     The current Worker refuses all four files with HTTP 409 `only_a_site_release_changes_this_file`:
     check a file with `put-shard --dry-run`, then commit it to `physproof-live/public/data/`:
       - `head/lab-quest.json`     (`schema="ppl-lab-quest-v1"`, `<= 512 KiB` raw,
         strictly append-only on `entries`, `solved`, `blockers`, `discoveries`);
       - `head/lab-v2.json`        (`schema="ppl-lab-v2"`, `<= 256 KiB` raw / `<= 36 KiB` gz);
       - `head/lab-omnibus.json`   (`schema="ppl-lab-omnibus-v1"`, `<= 1 MiB` raw / `<= 65 KiB` gz);
       - `head/lab-campaigns.json` (`schema="ppl-lab-campaigns-v1"`, `<= 512 KiB` raw / `<= 25 KiB` gz).
  3. Zero-PII & Zero-Token-Leakage Firewall:
       - Every outgoing JSON payload is scrubbed/verified against `guards.pple_receipt`
         before leaving the process;
       - Bearer tokens are resolved ONLY from environment variables and are NEVER
         echoed, printed, logged, or embedded in error messages.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

DEFAULT_ENDPOINT = "https://physproof.thisness.us/"
SCHEMA_LAB_QUEST = "ppl-lab-quest-v1"
SCHEMA_LAB_V2 = "ppl-lab-v2"
SCHEMA_LAB_OMNIBUS = "ppl-lab-omnibus-v1"
SCHEMA_LAB_CAMPAIGNS = "ppl-lab-campaigns-v1"

ALLOWED_LAB_EVENT_KINDS: frozenset[str] = frozenset(
    {"info", "lean", "colab", "gate", "solved", "blocker", "discovery"}
)

# The only kinds that the live room stores (`physproof-live/src/live_trace_room.ts`). It turns any
# other kind into "status", so the category is then sent at the start of the text.
LIVE_ROOM_KINDS: frozenset[str] = frozenset({"thinking", "tool", "lean", "status"})

APPEND_ONLY_QUEST_ARRAYS: tuple[str, ...] = (
    "entries",
    "solved",
    "blockers",
    "discoveries",
)

# Worker hard caps (`physproof-live/src/worker.ts`)
MAX_INGEST_BYTES = 256 * 1024
MAX_INGEST_ROWS = 100
SAFE_BATCH_BYTES = 200 * 1024
SAFE_BATCH_ROWS = 90

# Error code of the Worker for files that come only from a release of the site (HTTP 409).
SITE_RELEASE_ONLY_ERROR = "only_a_site_release_changes_this_file"

# R2 target file contracts: (expected_schema, max_raw_bytes, max_gz_bytes_or_None)
R2_LAB_TARGETS: dict[str, tuple[str, int, int | None]] = {
    "head/lab-quest.json": (SCHEMA_LAB_QUEST, 512 * 1024, None),
    "head/lab-v2.json": (SCHEMA_LAB_V2, 256 * 1024, 36 * 1024),
    "head/lab-omnibus.json": (SCHEMA_LAB_OMNIBUS, 1024 * 1024, 65 * 1024),
    "head/lab-campaigns.json": (SCHEMA_LAB_CAMPAIGNS, 512 * 1024, 25 * 1024),
}

_LOCAL_HOSTNAME_RE = re.compile(
    r"\b[A-Za-z0-9-]+\.(?:local|lan|home\.arpa|internal)\b",
    re.IGNORECASE,
)
_BEARER_REDACT_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)


class QuestPublisherError(RuntimeError):
    """Base error for fail-closed `#lab/quest` & `room=lab` publishing."""


class AppendOnlyViolationError(QuestPublisherError):
    """Raised when an update attempts to drop, reorder, or truncate append-only quest history."""


def _redact_secrets(text: str) -> str:
    return _BEARER_REDACT_RE.sub("Bearer [REDACTED]", text)


def _assert_clean_public_json(payload_text: str, context: str) -> None:
    assert_zero_pii(payload_text, context=context)
    if _LOCAL_HOSTNAME_RE.search(payload_text):
        raise ValueError(f"Zero-PII scrub FAILED for {context}: local hostname detected")


def resolve_token_from_env(env_var: str = "PHYSPROOF_LIVE_TOKEN") -> str:
    """Resolve a Bearer token strictly from environment (never echoes token value)."""
    val = os.environ.get(env_var, "").strip()
    if not val and env_var == "PHYSPROOF_LIVE_TOKEN":
        val = os.environ.get("PHYSPROOF_SYNC_TOKEN", "").strip()
    if not val:
        raise QuestPublisherError(
            f"Missing Bearer token in environment variable {env_var!r} (never pass secrets on argv)"
        )
    return val


def validate_lab_quest_document(doc: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed schema, byte-ceiling & zero-PII validator for `head/lab-quest.json`."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return False, ["lab-quest document must be a JSON object"]
    if doc.get("schema") != SCHEMA_LAB_QUEST:
        errs.append(f"schema must be {SCHEMA_LAB_QUEST!r}, got {doc.get('schema')!r}")
    if doc.get("append_only") is not True:
        errs.append("append_only must explicitly be True")
    if not isinstance(doc.get("updated_at_utc"), str) or not doc["updated_at_utc"].strip():
        errs.append("updated_at_utc must be a non-empty ISO UTC timestamp string")
    if not isinstance(doc.get("charter_id"), str) or not doc["charter_id"].strip():
        errs.append("charter_id must be a non-empty string")

    cu = doc.get("cu_budget")
    if not isinstance(cu, dict):
        errs.append("cu_budget must be an object")
    else:
        for k in ("spent_cu", "cap_cu", "daily_cap_cu", "per_run_cap_cu", "reserve_floor_cu"):
            if k not in cu or not isinstance(cu[k], (int, float)):
                errs.append(f"cu_budget.{k} must be numeric")

    if not isinstance(doc.get("waves"), list):
        errs.append("waves must be a list")

    for arr_name in APPEND_ONLY_QUEST_ARRAYS:
        arr = doc.get(arr_name)
        if not isinstance(arr, list):
            errs.append(f"{arr_name} must be a list")
            continue
        seen_ids: set[str] = set()
        prev_seq = 0
        for idx, item in enumerate(arr):
            if not isinstance(item, dict):
                errs.append(f"{arr_name}[{idx}] must be an object")
                continue
            item_id = item.get("id")
            if not isinstance(item_id, str) or not item_id.strip():
                errs.append(f"{arr_name}[{idx}].id must be a non-empty string")
            elif item_id in seen_ids:
                errs.append(f"{arr_name}[{idx}] duplicate id {item_id!r}")
            else:
                seen_ids.add(item_id)
            seq = item.get("seq")
            if not isinstance(seq, int) or isinstance(seq, bool) or seq <= prev_seq:
                errs.append(
                    f"{arr_name}[{idx}].seq must be strictly increasing int (> {prev_seq}), got {seq!r}"
                )
            else:
                prev_seq = seq

    encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    _, max_raw, _ = R2_LAB_TARGETS["head/lab-quest.json"]
    if len(encoded) > max_raw:
        errs.append(f"head/lab-quest.json exceeds {max_raw} B limit ({len(encoded)} B)")

    text = encoded.decode("utf-8")
    pii = find_pii_or_local_paths(text)
    if pii:
        errs.append(f"zero-PII violation: {pii[:5]}")
    if _LOCAL_HOSTNAME_RE.search(text):
        errs.append("zero-PII violation: local hostname detected")

    return len(errs) == 0, errs


def verify_append_only_transition(
    previous: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify `candidate` strictly preserves every prior entry/id in all 4 append-only arrays."""
    ok, errs = validate_lab_quest_document(candidate)
    if previous is None:
        return ok, errs
    if not isinstance(previous, dict):
        return False, errs + ["previous document must be a JSON object"]

    for arr_name in APPEND_ONLY_QUEST_ARRAYS:
        prev_arr = previous.get(arr_name, [])
        cand_arr = candidate.get(arr_name, [])
        if not isinstance(prev_arr, list) or not isinstance(cand_arr, list):
            continue
        if len(cand_arr) < len(prev_arr):
            errs.append(
                f"append_only_violation on {arr_name}: shrunk from {len(prev_arr)} to {len(cand_arr)}"
            )
            continue
        for idx, prev_item in enumerate(prev_arr):
            if not isinstance(prev_item, dict):
                continue
            cand_item = cand_arr[idx] if idx < len(cand_arr) and isinstance(cand_arr[idx], dict) else {}
            if cand_item.get("id") != prev_item.get("id"):
                errs.append(
                    f"append_only_violation on {arr_name}[{idx}]: prior id {prev_item.get('id')!r} "
                    f"was replaced/reordered with {cand_item.get('id')!r}"
                )
            if cand_item.get("seq") != prev_item.get("seq"):
                errs.append(
                    f"append_only_violation on {arr_name}[{idx}]: prior seq {prev_item.get('seq')!r} "
                    f"was mutated to {cand_item.get('seq')!r}"
                )
            changed = sorted(
                k
                for k in (prev_item.keys() | cand_item.keys()) - {"id", "seq"}
                if k not in prev_item or k not in cand_item or cand_item[k] != prev_item[k]
            )
            if changed:
                errs.append(
                    f"append_only_violation on {arr_name}[{idx}]: prior entry "
                    f"{prev_item.get('id')!r} was rewritten in {changed}"
                )

    return len(errs) == 0, errs


def merge_lab_quest_append_only(
    previous: dict[str, Any],
    *,
    cu_budget_patch: dict[str, Any] | None = None,
    waves: list[dict[str, Any]] | None = None,
    new_entries: list[dict[str, Any]] | None = None,
    new_solved: list[dict[str, Any]] | None = None,
    new_blockers: list[dict[str, Any]] | None = None,
    new_discoveries: list[dict[str, Any]] | None = None,
    updated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Produce a new `ppl-lab-quest-v1` document by strictly appending new records only."""
    merged: dict[str, Any] = json.loads(json.dumps(previous))
    merged["schema"] = SCHEMA_LAB_QUEST
    merged["append_only"] = True
    merged["updated_at_utc"] = updated_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if cu_budget_patch:
        cu = dict(merged.get("cu_budget") or {})
        cu.update(cu_budget_patch)
        merged["cu_budget"] = cu

    if waves is not None:
        merged["waves"] = waves

    additions = {
        "entries": new_entries or [],
        "solved": new_solved or [],
        "blockers": new_blockers or [],
        "discoveries": new_discoveries or [],
    }
    for arr_name, to_add in additions.items():
        cur_list = list(merged.get(arr_name) or [])
        existing_ids = {str(x.get("id")) for x in cur_list if isinstance(x, dict) and x.get("id")}
        max_seq = max(
            (int(x["seq"]) for x in cur_list if isinstance(x, dict) and isinstance(x.get("seq"), int)),
            default=0,
        )
        for item in to_add:
            item_copy = dict(item)
            item_id = str(item_copy.get("id", "")).strip()
            if not item_id:
                raise QuestPublisherError(f"New {arr_name} item is missing non-empty 'id'")
            if item_id in existing_ids:
                # Idempotent: preserve prior record verbatim without mutating or duplicating
                continue
            max_seq += 1
            item_copy["seq"] = max_seq
            item_copy.setdefault(
                "timestamp_utc",
                merged["updated_at_utc"],
            )
            cur_list.append(item_copy)
            existing_ids.add(item_id)
        merged[arr_name] = cur_list

    ok, errs = verify_append_only_transition(previous, merged)
    if not ok:
        raise AppendOnlyViolationError(f"Merged lab-quest failed append-only validation: {errs}")
    return merged


def build_room_lab_batches(
    *,
    session_id: str,
    events: list[dict[str, Any]],
    active: bool = True,
    active_module: str = "PhysProof.Validation.Omnibus",
    model: str = "Colab Lane-B",
    max_bytes: int = SAFE_BATCH_BYTES,
    max_rows: int = SAFE_BATCH_ROWS,
) -> list[dict[str, Any]]:
    """Validate & split `room=lab` events into Worker-safe batches (`<=256 KiB`, `<=100` rows)."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise QuestPublisherError("session_id must be a non-empty string")
    if not events:
        raise QuestPublisherError("events must be a non-empty list")

    cleaned_events: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise QuestPublisherError(f"event[{idx}] must be a dict")
        kind = str(ev.get("kind", "info")).strip().lower()
        if kind not in ALLOWED_LAB_EVENT_KINDS:
            raise QuestPublisherError(
                f"event[{idx}].kind={kind!r} invalid; expected one of {sorted(ALLOWED_LAB_EVENT_KINDS)}"
            )
        text = str(ev.get("text", "")).strip()
        if not text:
            raise QuestPublisherError(f"event[{idx}].text must be non-empty")
        mod = str(ev.get("module") or active_module).strip()
        if kind not in LIVE_ROOM_KINDS:
            kind, text = "status", f"[{kind}] {text}"
        rec: dict[str, Any] = {
            "kind": kind,
            "module": mod,
            "text": text,
        }
        if "ts" in ev and isinstance(ev["ts"], int):
            rec["ts"] = ev["ts"]
        _assert_clean_public_json(json.dumps(rec, ensure_ascii=False), context=f"room_lab_event[{idx}]")
        cleaned_events.append(rec)

    base = {
        "session_id": session_id.strip(),
        "active": bool(active),
        "active_module": active_module.strip(),
        "model": model.strip(),
    }
    _assert_clean_public_json(json.dumps(base, ensure_ascii=False), context="room_lab_batch_meta")

    batches: list[dict[str, Any]] = []
    chunk: list[dict[str, Any]] = []
    base_bytes = len(json.dumps(base, ensure_ascii=False).encode("utf-8")) + 64
    chunk_bytes = base_bytes

    for ev in cleaned_events:
        ev_sz = len(json.dumps(ev, ensure_ascii=False).encode("utf-8")) + 2
        if base_bytes + ev_sz > MAX_INGEST_BYTES:
            raise QuestPublisherError(f"Single room=lab event exceeds Worker {MAX_INGEST_BYTES} B cap")
        if chunk and (len(chunk) >= max_rows or chunk_bytes + ev_sz > max_bytes):
            batches.append({**base, "events": chunk})
            chunk = []
            chunk_bytes = base_bytes
        chunk.append(ev)
        chunk_bytes += ev_sz

    if chunk:
        batches.append({**base, "events": chunk})
    return batches


def build_room_url_and_headers(
    endpoint: str,
    token: str | None,
    *,
    op_mode: str = "query",
    room: str = "lab",
    user_agent: str = "physproof-forge-quest-publisher/1.0",
) -> tuple[str, dict[str, str]]:
    """Build exact `POST` URL & headers for ingest into `room` (`query` or `header` op mode)."""
    parsed = urllib.parse.urlsplit(endpoint)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True) if k != "room"]
    if op_mode == "query":
        q.append(("room", room))
        op_header = "ingest"
    elif op_mode == "header":
        op_header = f"ingest&room={room}"
    else:
        raise ValueError(f"Unsupported op_mode: {op_mode!r} (expected 'query' or 'header')")

    url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path or "/", urllib.parse.urlencode(q), "")
    )
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-PhysProof-Op": op_header,
        "User-Agent": user_agent,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return url, headers


def emit_lab_room_events(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    token: str,
    session_id: str,
    events: list[dict[str, Any]],
    active: bool = True,
    active_module: str = "PhysProof.Validation.Omnibus",
    model: str = "Colab Lane-B",
    op_mode: str = "query",
    dry_run: bool = False,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_s: int = 15,
) -> dict[str, Any]:
    """Emit zero-PII live events to `room=lab` without truncation."""
    batches = build_room_lab_batches(
        session_id=session_id,
        events=events,
        active=active,
        active_module=active_module,
        model=model,
    )
    url, headers = build_room_url_and_headers(endpoint, token, op_mode=op_mode)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "room": "lab",
            "url": url,
            "op_header": headers["X-PhysProof-Op"],
            "batch_count": len(batches),
            "event_count": len(events),
        }

    responses: list[dict[str, Any]] = []
    for batch in batches:
        body = json.dumps(batch, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST", headers=headers)
        try:
            with urlopen_fn(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                responses.append(json.loads(raw) if raw.strip() else {"ok": True})
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:240]
            raise QuestPublisherError(
                f"room=lab ingest HTTP {exc.code}: {_redact_secrets(err_body)}"
            ) from None
        except Exception as exc:
            raise QuestPublisherError(
                f"room=lab ingest network error: {_redact_secrets(str(exc)[:240])}"
            ) from None

    return {
        "ok": True,
        "dry_run": False,
        "room": "lab",
        "batch_count": len(batches),
        "event_count": len(events),
        "responses": responses,
    }


def validate_r2_lab_payload(target_file: str, doc: dict[str, Any]) -> tuple[bytes, int]:
    """Validate schema, zero-PII, raw size, and gzip budget for any `head/lab-*.json` R2 file."""
    if target_file not in R2_LAB_TARGETS:
        raise QuestPublisherError(
            f"Unsupported X-PhysProof-File target {target_file!r}; allowed: {sorted(R2_LAB_TARGETS)}"
        )
    exp_schema, max_raw, max_gz = R2_LAB_TARGETS[target_file]
    if target_file == "head/lab-quest.json":
        ok, errs = validate_lab_quest_document(doc)
        if not ok:
            raise QuestPublisherError(f"Invalid {target_file}: {errs}")
    else:
        if not isinstance(doc, dict) or doc.get("schema") != exp_schema:
            raise QuestPublisherError(
                f"{target_file} schema must be {exp_schema!r}, got {doc.get('schema') if isinstance(doc, dict) else None!r}"
            )
    raw_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    _assert_clean_public_json(raw_text, context=target_file)
    raw_bytes = raw_text.encode("utf-8")
    if len(raw_bytes) > max_raw:
        raise QuestPublisherError(
            f"{target_file} raw size {len(raw_bytes)} B exceeds limit {max_raw} B"
        )
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    if max_gz is not None and len(gz_bytes) > max_gz:
        raise QuestPublisherError(
            f"{target_file} gzipped size {len(gz_bytes)} B exceeds budget {max_gz} B"
        )
    return raw_bytes, len(gz_bytes)


def fetch_remote_lab_quest(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_s: int = 15,
) -> dict[str, Any] | None:
    """Fetch existing `/lab-quest.json` before append-only merge (returns None on HTTP 404)."""
    url = urllib.parse.urljoin(endpoint, "/lab-quest.json")
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "physproof-forge-quest-publisher/1.0"},
    )
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise QuestPublisherError(f"GET /lab-quest.json failed with HTTP {exc.code}") from None


def publish_r2_lab_json(
    *,
    target_file: str,
    doc: dict[str, Any],
    endpoint: str = DEFAULT_ENDPOINT,
    token: str,
    previous_doc: dict[str, Any] | None = None,
    physproof_sha: str = "",
    dry_run: bool = False,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Bearer-authenticated `PUT /` publisher for `head/lab-quest.json` & `#lab` v2 shards."""
    if target_file == "head/lab-quest.json" and previous_doc is not None:
        ok_t, errs_t = verify_append_only_transition(previous_doc, doc)
        if not ok_t:
            raise AppendOnlyViolationError(
                f"Refusing to publish non-monotonic head/lab-quest.json: {errs_t}"
            )

    raw_bytes, gz_len = validate_r2_lab_payload(target_file, doc)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
        "X-PhysProof-File": target_file,
        "User-Agent": "physproof-forge-quest-publisher/1.0",
    }
    clean_sha = re.sub(r"[^0-9a-f]", "", physproof_sha.lower())[:40]
    if clean_sha:
        headers["X-PhysProof-Sha"] = clean_sha

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "target_file": target_file,
            "raw_bytes": len(raw_bytes),
            "gz_bytes": gz_len,
            "endpoint": endpoint,
        }

    req = urllib.request.Request(endpoint, data=raw_bytes, method="PUT", headers=headers)
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(body) if body.strip() else {"ok": True}
            return {
                "ok": True,
                "dry_run": False,
                "target_file": target_file,
                "raw_bytes": len(raw_bytes),
                "gz_bytes": gz_len,
                "response": parsed,
            }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:240]
        if SITE_RELEASE_ONLY_ERROR in err_body:
            raise QuestPublisherError(
                f"The site takes no upload of {target_file} (HTTP {exc.code}): only a site release changes it. "
                f"Commit the file to physproof-live as public/data/{target_file.removeprefix('head/')}."
            ) from None
        if exc.code == 409:
            raise AppendOnlyViolationError(
                f"Server rejected {target_file} with HTTP 409 append-only conflict: {_redact_secrets(err_body)}"
            ) from None
        raise QuestPublisherError(
            f"PUT {target_file} HTTP {exc.code}: {_redact_secrets(err_body)}"
        ) from None
    except Exception as exc:
        raise QuestPublisherError(
            f"PUT {target_file} network error: {_redact_secrets(str(exc)[:240])}"
        ) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Append-only #lab/quest & room=lab live telemetry publisher CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("emit-event", help="Emit live event(s) to room=lab")
    p_ev.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p_ev.add_argument("--token-env", default="PHYSPROOF_LIVE_TOKEN")
    p_ev.add_argument("--session-id", required=True)
    p_ev.add_argument("--kind", default="info", choices=sorted(ALLOWED_LAB_EVENT_KINDS))
    p_ev.add_argument("--module", default="PhysProof.Validation.Omnibus")
    p_ev.add_argument("--model", default="Colab Lane-B")
    p_ev.add_argument("--text", required=True)
    p_ev.add_argument("--op-mode", default="query", choices=("query", "header"))
    p_ev.add_argument("--dry-run", action="store_true")

    p_put = sub.add_parser("put-shard", help="Check head/lab-*.json (--dry-run) or upload it via PUT / (the current site refuses: only its release changes these files)")
    p_put.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p_put.add_argument("--token-env", default="PHYSPROOF_SYNC_TOKEN")
    p_put.add_argument("--target", required=True, choices=sorted(R2_LAB_TARGETS))
    p_put.add_argument("--file", required=True, help="Path to local JSON document to validate & publish")
    p_put.add_argument("--previous-file", default=None, help="Optional local previous lab-quest.json for monotonicity check")
    p_put.add_argument("--fetch-previous", action="store_true", help="Fetch live /lab-quest.json to guard monotonicity")
    p_put.add_argument("--sha", default="", help="Optional 40-char PhysProof commit SHA")
    p_put.add_argument("--dry-run", action="store_true")

    p_merge = sub.add_parser("append-quest", help="Merge new append-only entries into lab-quest.json")
    p_merge.add_argument("--base", required=True, help="Existing lab-quest.json path")
    p_merge.add_argument("--patch", required=True, help="JSON patch with optional new_entries/new_solved/new_blockers/new_discoveries/cu_budget_patch")
    p_merge.add_argument("--out", required=True, help="Destination path for merged lab-quest.json")

    args = parser.parse_args(argv)
    if args.cmd == "emit-event":
        token = "dry-run-placeholder" if args.dry_run else resolve_token_from_env(args.token_env)
        res = emit_lab_room_events(
            endpoint=args.endpoint,
            token=token,
            session_id=args.session_id,
            events=[{"kind": args.kind, "module": args.module, "text": args.text}],
            active_module=args.module,
            model=args.model,
            op_mode=args.op_mode,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "put-shard":
        doc = json.loads(Path(args.file).read_text(encoding="utf-8"))
        prev_doc: dict[str, Any] | None = None
        if args.previous_file:
            prev_doc = json.loads(Path(args.previous_file).read_text(encoding="utf-8"))
        elif args.fetch_previous and args.target == "head/lab-quest.json" and not args.dry_run:
            prev_doc = fetch_remote_lab_quest(endpoint=args.endpoint)
        token = "dry-run-placeholder" if args.dry_run else resolve_token_from_env(args.token_env)
        res = publish_r2_lab_json(
            target_file=args.target,
            doc=doc,
            endpoint=args.endpoint,
            token=token,
            previous_doc=prev_doc,
            physproof_sha=args.sha,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "append-quest":
        base_doc = json.loads(Path(args.base).read_text(encoding="utf-8"))
        patch_doc = json.loads(Path(args.patch).read_text(encoding="utf-8"))
        merged = merge_lab_quest_append_only(
            base_doc,
            cu_budget_patch=patch_doc.get("cu_budget_patch"),
            waves=patch_doc.get("waves"),
            new_entries=patch_doc.get("new_entries"),
            new_solved=patch_doc.get("new_solved"),
            new_blockers=patch_doc.get("new_blockers"),
            new_discoveries=patch_doc.get("new_discoveries"),
            updated_at_utc=patch_doc.get("updated_at_utc"),
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"ok": True, "entries": len(merged["entries"]), "solved": len(merged["solved"])}))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
