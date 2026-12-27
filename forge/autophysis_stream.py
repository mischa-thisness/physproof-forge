#!/usr/bin/env python3
"""Stdlib-only Live Telemetry & Dispatch Streamer for Autophysis Epistemology.

Zero third-party dependencies (`pyproject.toml` `dependencies = []`).
Wraps `physproof-live`'s `/?log=ingest&room=<room>` `[DISPATCH|<trigger>]` contract
with mandatory `assert_zero_pii` pre-flight scrubbing from `guards/pple_receipt.py`
so G2-Chart mutant sweeps, Autophysis `ArbBall` OED `Class C -> Class A` promotions,
metrology/defeater events, and `mm0-c`/CakeML co-anchor receipts stream live to
`https://physproof.thisness.us/#live`, `#engine`, and `#lab` without PII leaks.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

from guards.pple_receipt import assert_zero_pii

ALLOWED_ROOMS: tuple[str, ...] = ("main", "lean-os", "soc", "lab", "control", "engine")
ALLOWED_TRIGGERS: tuple[str, ...] = (
    "milestone",
    "session_summary",
    "breakthrough",
    "build_wave",
    "checkpoint",
)
DEFAULT_OBSERVATORY_URL = "https://physproof.thisness.us"


def _clean_pipe(val: str) -> str:
    return " ".join(str(val or "").replace("|", "·").split()).strip()


def _resolve_ingest_token(room: str = "main") -> str:
    if room == "engine":
        # The worker accepts only ENGINE_INGEST_TOKEN for this room, LIVE_INGEST_TOKEN elsewhere.
        from campaigns.weakbsd_replay_runner import resolve_engine_ingest_token

        return resolve_engine_ingest_token()
    for key in ("PHYSPROOF_LIVE_INGEST_TOKEN", "LIVE_INGEST_TOKEN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    proc = subprocess.run(
        [
            "op",
            "item",
            "get",
            "PhysProof Live Secrets (physproof.thisness.us)",
            "--vault",
            "Bot",
            "--format",
            "json",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout:
        doc = json.loads(proc.stdout)
        for field in doc.get("fields") or []:
            if field.get("label") == "LIVE_INGEST_TOKEN" or field.get("id") == "live_ingest_token":
                val = str(field.get("value") or "").strip()
                if val:
                    return val
    raise RuntimeError("Missing LIVE_INGEST_TOKEN (set PHYSPROOF_LIVE_INGEST_TOKEN or op Bot vault).")


def build_autophysis_payload(
    *,
    room: str,
    trigger: str,
    title: str,
    summary: str,
    module: str = "PhysProof.Validation.RawData.E4DischargeCore",
    delta: str = "",
    journal: str = "",
    doc: str = "",
    verify: str = "",
    lab: str = "",
    soc: str = "",
    os_view: str = "",
    engine: str = "",
    metal: str = "",
    obstacle: str = "",
    breakthrough: str = "",
    physics: str = "",
    model: str = "Autophysis Epistemology",
    session_id: str = "",
) -> dict[str, Any]:
    """Construct and zero-PII-verify a PhysProof Live `[DISPATCH|<trigger>]` payload."""
    if room not in ALLOWED_ROOMS:
        raise ValueError(f"Unsupported room {room!r} (allowed: {ALLOWED_ROOMS})")
    if trigger not in ALLOWED_TRIGGERS:
        raise ValueError(f"Unsupported trigger {trigger!r} (allowed: {ALLOWED_TRIGGERS})")
    if not any((journal, doc, verify, lab, soc, os_view, engine, metal)):
        raise ValueError("At least one destination link (journal/doc/verify/lab/soc/os/engine/metal) is required")

    fields: list[str] = []
    for key, raw in (
        ("mod", module),
        ("title", title),
        ("delta", delta),
        ("journal", journal),
        ("doc", doc),
        ("verify", verify),
        ("lab", lab),
        ("soc", soc),
        ("os", os_view),
        ("engine", engine),
        ("metal", metal),
        ("obstacle", obstacle),
        ("breakthrough", breakthrough),
        ("physics", physics),
    ):
        cleaned = _clean_pipe(raw)
        if cleaned:
            fields.append(f"{key}={cleaned}")
    fields.append(f"summary={_clean_pipe(summary)}")

    text = f"[DISPATCH|{trigger}] " + " | ".join(fields)
    now_ms = int(time.time() * 1000)
    sid = _clean_pipe(session_id) or f"autophysis-{room}-{now_ms}"
    payload: dict[str, Any] = {
        "session_id": sid,
        "active": False,
        "active_module": _clean_pipe(module),
        "model": _clean_pipe(model),
        "events": [
            {
                "kind": "status",
                "module": _clean_pipe(module),
                "model": _clean_pipe(model),
                "ts": now_ms,
                "text": text,
            }
        ],
    }
    serialized = json.dumps(payload, ensure_ascii=False)
    assert_zero_pii(serialized, context="autophysis_stream_payload")
    return payload


def emit_autophysis_event(
    payload: dict[str, Any],
    *,
    room: str,
    url: str = DEFAULT_OBSERVATORY_URL,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scrub and POST a verified Autophysis payload to `physproof.thisness.us`."""
    if room not in ALLOWED_ROOMS:
        raise ValueError(f"Unsupported room {room!r}")
    serialized = json.dumps(payload, ensure_ascii=False)
    assert_zero_pii(serialized, context="autophysis_stream_emit")
    if dry_run:
        return {"ok": True, "dry_run": True, "room": room, "payload": payload}
    token = _resolve_ingest_token(room)
    endpoint = f"{url.rstrip('/')}/?log=ingest&room={urllib.parse.quote(room)}"
    req = urllib.request.Request(
        endpoint,
        data=serialized.encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "physproof-autophysis-stream/1.0",
            "X-PhysProof-Op": f"ingest&room={room}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        out = json.loads(resp.read().decode("utf-8", errors="replace"))
        return {"ok": resp.status == 200, "room": room, "response": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-PII Autophysis live dispatcher (stdlib-only)")
    ap.add_argument("--url", default=os.environ.get("PHYSPROOF_SYNC_URL", DEFAULT_OBSERVATORY_URL))
    ap.add_argument("--room", choices=ALLOWED_ROOMS, default="lab")
    ap.add_argument("--trigger", choices=ALLOWED_TRIGGERS, default="checkpoint")
    ap.add_argument("--title", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--module", default="PhysProof.Validation.RawData.E4DischargeCore")
    ap.add_argument("--delta", default="")
    ap.add_argument("--journal", default="")
    ap.add_argument("--doc", default="")
    ap.add_argument("--verify", default="")
    ap.add_argument("--lab", default="")
    ap.add_argument("--soc", default="")
    ap.add_argument("--os", dest="os_view", default="")
    ap.add_argument("--engine", default="")
    ap.add_argument("--metal", default="")
    ap.add_argument("--obstacle", default="")
    ap.add_argument("--breakthrough", default="")
    ap.add_argument("--physics", default="")
    ap.add_argument("--model", default="Autophysis Epistemology")
    ap.add_argument("--session-id", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    payload = build_autophysis_payload(
        room=args.room,
        trigger=args.trigger,
        title=args.title,
        summary=args.summary,
        module=args.module,
        delta=args.delta,
        journal=args.journal,
        doc=args.doc,
        verify=args.verify,
        lab=args.lab,
        soc=args.soc,
        os_view=args.os_view,
        engine=args.engine,
        metal=args.metal,
        obstacle=args.obstacle,
        breakthrough=args.breakthrough,
        physics=args.physics,
        model=args.model,
        session_id=args.session_id,
    )
    res = emit_autophysis_event(payload, room=args.room, url=args.url, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
