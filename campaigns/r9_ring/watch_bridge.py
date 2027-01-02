"""RING live watch-line bridge matching the exact Round 9 `watch_line.py` wire protocol.

Preserves the exact `[WATCH|<job>|<kind>] <json>` format, field limits, MAX_LINE=3500 cap,
and forbidden-text filter of `round9/watch/watch_line.py`, while adding RING-specific state
emitters that enforce a strict `RING_SAFE_MAX_LINE = 2800` headroom ceiling so no live
emission is ever silently dropped for length.

Pure Python >= 3.10 standard library only. Never reads or prints any feed key.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from typing import Any, Sequence

# Exact wire contract constants mirrored from round9/watch/watch_line.py
JOBS = ("ring", "swing", "turn", "engine")
KINDS = ("tick", "state", "end")
ENDS = ("done", "failed", "stopped")
ROOM = "lab"
MAX_LINE = 3500
MAX_TEXT = 120
MAX_NUMBERS = 24
MAX_SERIES = 8
MAX_POINTS = 64
TICK_S, STATE_S = 15.0, 240.0
LINE = re.compile(r"^\[WATCH\|([a-z]+)\|([a-z]+)\] (\{.*\})$")
NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
RUN = re.compile(r"^[a-z0-9][a-z0-9-]{2,47}$")
PLAN = re.compile(r"^[0-9a-f]{7,40}$")
FIELDS = {"v", "run", "n", "t", "plan", "part", "done", "of", "num", "series", "note", "status"}
BAD_TEXT = re.compile(
    r"[/\\@]|://|token|secret|passw|\bkeys?\b|\b(?:passed|proved|confirmed|refuted|verdict|first ever)\b",
    re.I,
)

# RING-specific headroom cap (700 chars below MAX_LINE=3500)
RING_SAFE_MAX_LINE = 2800
RING_RUN_RE = re.compile(r"^ring-(?:plant|event|echo|cal)-[a-z0-9][a-z0-9-]{0,34}$")
RING_MAX_PLANTED_ROWS = 40
RING_MAX_EVENTS = 27


def _number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def problems(job: str, kind: str, d: object) -> list[str]:
    """Return all wire-protocol violations for a watch payload (empty list means valid)."""
    if not isinstance(d, dict):
        return ["not an object"]
    bad: list[str] = []
    if job not in JOBS:
        bad.append(f"unknown job {job}")
    if kind not in KINDS:
        bad.append(f"unknown kind {kind}")
    if set(d) - FIELDS:
        bad.append(f"unknown fields {sorted(set(d) - FIELDS)}")
    if d.get("v") != 1:
        bad.append("v is not 1")
    if not isinstance(d.get("run"), str) or not RUN.match(d["run"]):
        bad.append("run is missing or odd")
    if not isinstance(d.get("plan"), str) or not PLAN.match(d["plan"]):
        bad.append("plan is not the id of a commit")
    for key in ("n", "t", "done", "of"):
        if not _number(d.get(key)) or d[key] < 0:
            bad.append(f"{key} is not a number")
    texts = [d.get("part"), d.get("note", "")]
    num, series = d.get("num", {}), d.get("series", {})
    if not isinstance(num, dict) or len(num) > MAX_NUMBERS:
        bad.append("num is no small table")
        num = {}
    for name, x in num.items():
        if not NAME.match(str(name)):
            bad.append(f"odd name {name}")
        if isinstance(x, str):
            texts.append(x)
        elif not _number(x):
            bad.append(f"{name} is neither a finite number nor a text")
    if not isinstance(series, dict) or len(series) > MAX_SERIES:
        bad.append("series is no small table")
        series = {}
    for name, rows in series.items():
        if not NAME.match(str(name)):
            bad.append(f"odd name {name}")
        if not isinstance(rows, list) or len(rows) > MAX_POINTS:
            bad.append(f"{name} has more than {MAX_POINTS} points")
        elif not all(isinstance(r, list) and 1 <= len(r) <= 4 and all(_number(x) for x in r) for r in rows):
            bad.append(f"{name} holds something else than finite numbers")
    for text in texts:
        if not isinstance(text, str) or len(text) > MAX_TEXT:
            bad.append("a text is missing or too long")
        elif BAD_TEXT.search(text):
            bad.append("a text holds a path, an address, a key or a verdict")
    if kind == "end" and d.get("status") not in ENDS:
        bad.append("an end needs a status")
    if kind != "end" and "status" in d:
        bad.append("only an end has a status")
    return bad


def make(job: str, kind: str, d: dict[str, Any]) -> str:
    """Format a validated watch line or raise `ValueError`. Long lines are refused, never cut."""
    bad = problems(job, kind, d)
    line = (
        f"[WATCH|{job}|{kind}] " + json.dumps(d, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if not bad
        else ""
    )
    if len(line) > MAX_LINE:
        bad.append(f"{len(line)} characters, at most {MAX_LINE} are allowed")
    if bad:
        raise ValueError("; ".join(bad))
    return line


def parse(line: str) -> tuple[str, str, dict[str, Any]] | None:
    """Return `(job, kind, payload)` for a valid watch line, else `None` (never raises)."""
    m = LINE.match(line.strip()) if len(line) <= MAX_LINE + 2 else None
    if not m:
        return None
    try:
        d = json.loads(m.group(3))
    except (ValueError, RecursionError):
        return None
    return (m.group(1), m.group(2), d) if not problems(m.group(1), m.group(2), d) else None


def thin(rows: list[Any], most: int = MAX_POINTS) -> list[Any]:
    """Return at most `most` rows, evenly spread, preserving first and last."""
    if len(rows) <= most:
        return rows
    return [rows[round(i * (len(rows) - 1) / (most - 1))] for i in range(most)]


def short(x: float, digits: int = 5) -> float:
    """Round floats to `digits` significant figures while keeping ints exact."""
    return x if isinstance(x, int) and not isinstance(x, bool) else float(f"{x:.{digits}g}")


def bits(row: list[bool]) -> int:
    """Pack up to 48 boolean cells into one exact JS-safe integer."""
    if len(row) > 48:
        raise ValueError("at most 48 cells fit into one number")
    return sum(1 << i for i, x in enumerate(row) if x)


def _round2(x: float) -> float:
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    return round(float(x), 2)


def validate_ring_run_name(run: str) -> str:
    """Enforce RING run naming (`ring-plant-NN`, `ring-event-NN`, `ring-echo-NN`, `ring-cal-NN`)."""
    if not isinstance(run, str) or not RING_RUN_RE.match(run):
        raise ValueError(
            f"ring_invalid_run_name: {run!r} must match ring-(plant|event|echo|cal)-<id>"
        )
    return run


class Watch:
    """Prints validated watch lines for one run without ever crashing the job on a dropped line."""

    def __init__(self, job: str, run: str, plan: str, out=None, clock=time.time) -> None:
        self.job, self.run, self.plan, self.out, self.clock = job, run, plan, out, clock
        self.n = self.left_out = 0
        self.last = {"tick": -math.inf, "state": -math.inf}

    def _send(self, kind: str, part: str, done: float, of: float, **more: Any) -> bool:
        now = self.clock()
        d: dict[str, Any] = {
            "v": 1,
            "run": self.run,
            "n": self.n + 1,
            "t": int(now),
            "plan": self.plan,
            "part": part,
            "done": done,
            "of": of,
        }
        d.update({k: v for k, v in more.items() if v})
        try:
            line = make(self.job, kind, d)
        except (ValueError, TypeError) as exc:
            self.left_out += 1
            if self.left_out <= 3:
                print(f"watch: a line was left out: {exc}", file=sys.stderr, flush=True)
            return False
        self.n += 1
        print(line, file=self.out or sys.stdout, flush=True)
        return True

    def _due(self, kind: str, every: float) -> bool:
        now = self.clock()
        if now - self.last[kind] < every:
            return False
        self.last[kind] = now
        return True

    def tick(self, part: str, done: float, of: float, num: dict[str, Any] | None = None) -> bool:
        return self._due("tick", TICK_S) and self._send("tick", part, done, of, num=num)

    def state(
        self,
        part: str,
        done: float,
        of: float,
        num: dict[str, Any] | None = None,
        series: dict[str, list[list[float]]] | None = None,
        note: str = "",
        now: bool = False,
    ) -> bool:
        if now:
            self.last["state"] = -math.inf
        if not self._due("state", STATE_S):
            return False
        small = {k: [[short(x) for x in r] for r in thin(v)] for k, v in (series or {}).items()}
        return self._send("state", part, done, of, num=num, series=small, note=note)

    def end(
        self,
        status: str,
        part: str = "end",
        done: float = 1,
        of: float = 1,
        num: dict[str, Any] | None = None,
        note: str = "",
    ) -> bool:
        return self._send("end", part, done, of, num=num, note=note, status=status)


def _build_and_check_ring_state(
    watch: Watch,
    *,
    part: str,
    done: int,
    of: int,
    num: dict[str, Any],
    series: dict[str, list[list[float]]],
    note: str = "",
    max_line_len: int = RING_SAFE_MAX_LINE,
) -> str:
    """Validate a RING `state` line against both wire rules and the stricter `RING_SAFE_MAX_LINE` ceiling."""
    if watch.job != "ring":
        raise ValueError(f"ring_watch_wrong_job: expected 'ring', got {watch.job!r}")
    validate_ring_run_name(watch.run)
    if max_line_len > MAX_LINE:
        raise ValueError(f"ring_watch_cap_exceeds_wire_limit: {max_line_len} > {MAX_LINE}")
    preview_payload: dict[str, Any] = {
        "v": 1,
        "run": watch.run,
        "n": watch.n + 1,
        "t": int(watch.clock()),
        "plan": watch.plan,
        "part": part,
        "done": done,
        "of": of,
    }
    if num:
        preview_payload["num"] = num
    if series:
        preview_payload["series"] = series
    if note:
        preview_payload["note"] = note
    line = make("ring", "state", preview_payload)
    if len(line) > max_line_len:
        raise ValueError(
            f"ring_watch_line_too_long: {len(line)} chars exceeds safe RING ceiling {max_line_len}"
        )
    return line


def emit_planted_state(
    watch: Watch,
    *,
    done: int,
    of: int,
    held_truth: int,
    last_planted_rows: Sequence[Sequence[float]],
    false_growth_95: int | None = None,
    accepted_share: float | None = None,
    speed_per_hr: float | None = None,
    part: str = "planted signals",
    note: str = "",
    now: bool = False,
) -> str | None:
    """Emit a RING planted-signal `state` line (at most last 40 rows `[truth, low, mid, high]` at 2 decimals).

    Raises `ValueError` fail-closed if the formatted line would exceed `RING_SAFE_MAX_LINE` (2800 chars).
    Returns the formatted line if emitted, or `None` if rate-limited (`now=False` within `STATE_S`).
    """
    rows = list(last_planted_rows)[-RING_MAX_PLANTED_ROWS:]
    formatted_rows: list[list[float]] = []
    for r in rows:
        if len(r) != 4:
            raise ValueError(f"ring_planted_row_width: expected 4 values [truth, low, mid, high], got {len(r)}")
        formatted_rows.append([_round2(v) for v in r])

    num: dict[str, Any] = {"done_n": int(done), "held_truth": int(held_truth)}
    if false_growth_95 is not None:
        num["false_growth_95"] = int(false_growth_95)
    if accepted_share is not None:
        num["accepted_share"] = _round2(accepted_share)
    if speed_per_hr is not None:
        num["speed_per_hr"] = _round2(speed_per_hr)

    series = {"planted": formatted_rows} if formatted_rows else {}
    line = _build_and_check_ring_state(
        watch, part=part, done=done, of=of, num=num, series=series, note=note
    )
    if now:
        watch.last["state"] = -math.inf
    if not watch._due("state", STATE_S):
        return None
    watch.n += 1
    print(line, file=watch.out or sys.stdout, flush=True)
    return line


def emit_event_state(
    watch: Watch,
    *,
    done: int,
    of: int,
    opened_events: Sequence[Sequence[float]],
    combined_g: tuple[float, float, float] | None = None,
    combined_g_no_250114: tuple[float, float, float] | None = None,
    combined_g_no_250207: tuple[float, float, float] | None = None,
    part: str = "mergers",
    note: str = "",
    now: bool = True,
) -> str | None:
    """Emit a RING opened-box `state` line splitting each 7-tuple across two 4-column series.

    Each row in `opened_events` is `[box_index, area_before, area_after, area_pred, g_low, g_mid, g_high]`.
    Per RING-PLAN §7, splits into `events_area` (`[idx, a_before, a_after, a_pred]`) and
    `events_g` (`[idx, g_low, g_mid, g_high]`) with 2 decimals, guaranteed `<= 2800` chars
    even at all 27 opened events. Defaults `now=True` so opening a box emits immediately.
    """
    if len(opened_events) > RING_MAX_EVENTS:
        raise ValueError(f"ring_too_many_events: {len(opened_events)} > {RING_MAX_EVENTS}")
    events_area: list[list[float]] = []
    events_g: list[list[float]] = []
    for row in opened_events:
        if len(row) != 7:
            raise ValueError(
                f"ring_event_row_width: expected 7 values [idx,a_pre,a_post,a_pred,g_lo,g_mid,g_hi], got {len(row)}"
            )
        idx = int(row[0])
        events_area.append([idx, _round2(row[1]), _round2(row[2]), _round2(row[3])])
        events_g.append([idx, _round2(row[4]), _round2(row[5]), _round2(row[6])])

    num: dict[str, Any] = {"opened": len(opened_events)}
    if combined_g is not None:
        num["g_all_lo"], num["g_all_mid"], num["g_all_hi"] = [_round2(v) for v in combined_g]
    if combined_g_no_250114 is not None:
        num["g_no114_lo"], num["g_no114_mid"], num["g_no114_hi"] = [
            _round2(v) for v in combined_g_no_250114
        ]
    if combined_g_no_250207 is not None:
        num["g_no207_lo"], num["g_no207_mid"], num["g_no207_hi"] = [
            _round2(v) for v in combined_g_no_250207
        ]

    series: dict[str, list[list[float]]] = {}
    if events_area:
        series["events_area"] = events_area
        series["events_g"] = events_g

    line = _build_and_check_ring_state(
        watch, part=part, done=done, of=of, num=num, series=series, note=note
    )
    if now:
        watch.last["state"] = -math.inf
    if not watch._due("state", STATE_S):
        return None
    watch.n += 1
    print(line, file=watch.out or sys.stdout, flush=True)
    return line


def emit_echo_state(
    watch: Watch,
    *,
    done: int,
    of: int,
    event_index: int,
    echo_delay_ms: float,
    waveform_points: Sequence[Sequence[float]],
    noise_hist_points: Sequence[Sequence[float]],
    r_upper_95: float | None = None,
    line_width_min_hz: float | None = None,
    event_stat: float | None = None,
    part: str = "echo search",
    note: str = "",
    now: bool = False,
) -> str | None:
    """Emit a RING echo-search `state` line with thinned waveform (<= 64 pts) and noise spread (<= 64 pts)."""
    wf_thinned = [[_round2(v) for v in r] for r in thin(list(waveform_points), MAX_POINTS)]
    nh_thinned = [[_round2(v) for v in r] for r in thin(list(noise_hist_points), MAX_POINTS)]
    for r in wf_thinned:
        if not (1 <= len(r) <= 4):
            raise ValueError(f"ring_echo_waveform_point_width: {len(r)}")
    for r in nh_thinned:
        if not (1 <= len(r) <= 4):
            raise ValueError(f"ring_echo_noise_point_width: {len(r)}")

    num: dict[str, Any] = {
        "event_index": int(event_index),
        "echo_delay_ms": _round2(echo_delay_ms),
    }
    if r_upper_95 is not None:
        num["r_upper_95"] = round(float(r_upper_95), 4)
    if line_width_min_hz is not None:
        num["width_min_hz"] = _round2(line_width_min_hz)
    if event_stat is not None:
        num["event_stat"] = _round2(event_stat)

    series: dict[str, list[list[float]]] = {}
    if wf_thinned:
        series["waveform"] = wf_thinned
    if nh_thinned:
        series["noise_spread"] = nh_thinned

    line = _build_and_check_ring_state(
        watch, part=part, done=done, of=of, num=num, series=series, note=note
    )
    if now:
        watch.last["state"] = -math.inf
    if not watch._due("state", STATE_S):
        return None
    watch.n += 1
    print(line, file=watch.out or sys.stdout, flush=True)
    return line
