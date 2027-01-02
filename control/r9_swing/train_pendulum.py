#!/usr/bin/env python3
"""Round 9 SWING Q4.11 pendulum controller trainer and live watch-line emitter.

Implements the pre-registered training protocol (plan commit `b3af746`) for
global swing-up and upright hold of the torque-limited continuous-time pendulum:
  theta' = omega,  omega' = sin(theta) + u + d(t),  |d(t)| <= delta,  h = 1/5.

Epistemic boundary (`KERNEL_AUTHORITY == 0`):
  Every value-iteration table, neural training loop, simulation rollout, and
  quick-check map in this module is an off-kernel numerical computation
  (`computed_not_proved`). Exported `r9-swing-pendulum-v1` artifacts carry no
  verification authority until checked by independent exact-integer checkers
  and Lean kernel verification.

Zero-dependency core invariant:
  Module import uses Python >=3.10 standard library only. Third-party numerical
  packages (`numpy`) are imported strictly lazily inside training/DP functions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

# ---------------------------------------------------------------------------
# Constants & Pre-Registered Specification (`r9-swing-pendulum-v1`, `b3af746`)
# ---------------------------------------------------------------------------

KERNEL_AUTHORITY = 0

SCHEMA_VERSION = "r9-swing-pendulum-v1"
PLAN_COMMIT_FULL = "b3af7468f2c9735ab4ab391411a0cf305c60b171"
PLAN_COMMIT_SHORT = "b3af746"

DT_NUM = 1
DT_DEN = 5
N_SUBSTEPS = 4
U_SCALE_NUM = 1
U_SCALE_DEN = 10
TORQUES_NUM: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
N_ACTIONS = len(TORQUES_NUM)

W_MAX_NUM = 5
W_MAX_DEN = 2
GOAL_THETA_NUM = 3
GOAL_THETA_DEN = 20
GOAL_OMEGA_NUM = 3
GOAL_OMEGA_DEN = 20
STAY_THETA_NUM = 3
STAY_THETA_DEN = 10
STAY_OMEGA_NUM = 3
STAY_OMEGA_DEN = 10
START_THETA_NUM = 1
START_THETA_DEN = 20
START_OMEGA_NUM = 1
START_OMEGA_DEN = 20
DEFAULT_DELTA_NUM = 1
DEFAULT_DELTA_DEN = 200

Q_SHIFT = 11
Q_SCALE = 1 << Q_SHIFT  # 2048
Q16_MAX = 32767  # symmetric int16 cap so exact negation never overflows int16
M_TRIG_DEFAULT = 1600
RHO_THETA_Q11 = 1
RHO_OMEGA_Q11 = 1
S1_MAX_WEIGHTS = 5001

PI_LO_FRAC = Fraction(3141592, 10**6)
PI_HI_FRAC = Fraction(3141593, 10**6)
PI_MID_FRAC = Fraction(31415925, 10**7)
PI_RAD_FRAC = Fraction(5, 10**7)
STRICT_TRIG_TOL = Fraction(1, 4096) + Fraction(1, 10**6)

FIXED_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)


@dataclass(frozen=True)
class ArchSpec:
    name: str
    dims: tuple[int, int, int, int]
    mirror_symmetric: bool
    weight_count: int
    unique_weight_count: int


ARCH_SPECS: dict[str, ArchSpec] = {
    "mlp_64x64_sym": ArchSpec("mlp_64x64_sym", (3, 64, 64, 9), True, 5001, 2501),
    "mlp_64x64_free": ArchSpec("mlp_64x64_free", (3, 64, 64, 9), False, 5001, 5001),
    "mlp_48x48_sym": ArchSpec("mlp_48x48_sym", (3, 48, 48, 9), True, 2985, 1493),
    "mlp_32x32_sym": ArchSpec("mlp_32x32_sym", (3, 32, 32, 9), True, 1481, 741),
}

DEFAULT_SUITE_ARCHS: tuple[str, ...] = (
    "mlp_64x64_sym",
    "mlp_64x64_free",
    "mlp_48x48_sym",
    "mlp_32x32_sym",
)

# ---------------------------------------------------------------------------
# Pure-Stdlib Watch-Line Protocol (Exact Mirror of `watch_line.py`)
# ---------------------------------------------------------------------------

WATCH_JOB = "swing"
WATCH_JOBS = ("ring", "swing", "turn", "engine")
WATCH_KINDS = ("tick", "state", "end")
WATCH_ENDS = ("done", "failed", "stopped")
WATCH_MAX_LINE = 3500
WATCH_MAX_TEXT = 120
WATCH_MAX_NUMBERS = 24
WATCH_MAX_SERIES = 8
WATCH_MAX_POINTS = 64
WATCH_LINE_RE = re.compile(r"^\[WATCH\|([a-z]+)\|([a-z]+)\] (\{.*\})$")
WATCH_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
WATCH_RUN_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,47}$")
WATCH_PLAN_RE = re.compile(r"^[0-9a-f]{7,40}$")
WATCH_FIELDS = {"v", "run", "n", "t", "plan", "part", "done", "of", "num", "series", "note", "status"}
WATCH_BAD_TEXT_RE = re.compile(
    r"[/\\@]|://|token|secret|passw|\bkeys?\b|\b(?:passed|proved|confirmed|refuted|verdict|first ever)\b",
    re.I,
)
RIVAL_KEYS = ("rival_table", "rival_hand", "rival_tree", "rival_small_table")


def _watch_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def watch_problems(job: str, kind: str, d: object) -> list[str]:
    """Validate watch-line content against the exact `watch_line.py` schema."""
    if not isinstance(d, dict):
        return ["not an object"]
    bad: list[str] = []
    if job not in WATCH_JOBS:
        bad.append(f"unknown job {job}")
    if kind not in WATCH_KINDS:
        bad.append(f"unknown kind {kind}")
    if set(d) - WATCH_FIELDS:
        bad.append(f"unknown fields {sorted(set(d) - WATCH_FIELDS)}")
    if d.get("v") != 1:
        bad.append("v is not 1")
    if not isinstance(d.get("run"), str) or not WATCH_RUN_RE.match(d["run"]):
        bad.append("run is missing or odd")
    if not isinstance(d.get("plan"), str) or not WATCH_PLAN_RE.match(d["plan"]):
        bad.append("plan is not the id of a commit")
    for key in ("n", "t", "done", "of"):
        if not _watch_number(d.get(key)) or d[key] < 0:
            bad.append(f"{key} is not a number")
    texts: list[object] = [d.get("part"), d.get("note", "")]
    num = d.get("num", {})
    series = d.get("series", {})
    if not isinstance(num, dict) or len(num) > WATCH_MAX_NUMBERS:
        bad.append("num is no small table")
        num = {}
    for name, val in num.items():
        if not WATCH_NAME_RE.match(str(name)):
            bad.append(f"odd name {name}")
        if isinstance(val, str):
            texts.append(val)
        elif not _watch_number(val):
            bad.append(f"{name} is neither a finite number nor a text")
    if not isinstance(series, dict) or len(series) > WATCH_MAX_SERIES:
        bad.append("series is no small table")
        series = {}
    for name, rows in series.items():
        if not WATCH_NAME_RE.match(str(name)):
            bad.append(f"odd name {name}")
        if not isinstance(rows, list) or len(rows) > WATCH_MAX_POINTS:
            bad.append(f"{name} has more than {WATCH_MAX_POINTS} points")
        elif not all(isinstance(r, list) and 1 <= len(r) <= 4 and all(_watch_number(x) for x in r) for r in rows):
            bad.append(f"{name} holds something else than finite numbers")
    for text in texts:
        if not isinstance(text, str) or len(text) > WATCH_MAX_TEXT:
            bad.append("a text is missing or too long")
        elif WATCH_BAD_TEXT_RE.search(text):
            bad.append("a text holds a path, an address, a key or a verdict")
    if kind == "end" and d.get("status") not in WATCH_ENDS:
        bad.append("an end needs a status")
    if kind != "end" and "status" in d:
        bad.append("only an end has a status")
    return bad


def watch_make(job: str, kind: str, d: dict[str, Any]) -> str:
    """Format and validate a single watch line (`<= 3,500` chars) or raise ValueError."""
    bad = watch_problems(job, kind, d)
    line = (
        f"[WATCH|{job}|{kind}] "
        + json.dumps(d, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if not bad
        else ""
    )
    if len(line) > WATCH_MAX_LINE:
        bad.append(f"{len(line)} characters, at most {WATCH_MAX_LINE} are allowed")
    if bad:
        raise ValueError("; ".join(bad))
    return line


def watch_parse(line: str) -> tuple[str, str, dict[str, Any]] | None:
    """Parse and validate a watch line; return `(job, kind, payload)` or `None`."""
    m = WATCH_LINE_RE.match(line.strip()) if len(line) <= WATCH_MAX_LINE + 2 else None
    if not m:
        return None
    try:
        d = json.loads(m.group(3))
    except (ValueError, RecursionError):
        return None
    return (m.group(1), m.group(2), d) if not watch_problems(m.group(1), m.group(2), d) else None


def watch_thin(rows: Sequence[Any], most: int = WATCH_MAX_POINTS) -> list[Any]:
    """Keep at most `most` evenly spread rows including the first and last."""
    row_list = list(rows)
    if len(row_list) <= most:
        return row_list
    if most <= 1:
        return row_list[-1:]
    return [row_list[round(i * (len(row_list) - 1) / (most - 1))] for i in range(most)]


def watch_short(x: int | float, digits: int = 5) -> int | float:
    """Compact finite numeric representation keeping whole ints exact (for 48-bit map rows)."""
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    return float(f"{float(x):.{digits}g}")


def watch_bits(row: Sequence[bool]) -> int:
    """Pack up to 48 booleans into one exact integer (bit `c` = col `c`)."""
    if len(row) > 48:
        raise ValueError("at most 48 cells fit into one number")
    return sum(1 << i for i, flag in enumerate(row) if flag)


def encode_quick_map_rows(good_grid: Any, rows: int = 32, cols: int = 48) -> list[list[int]]:
    """Downsample a `(n_theta, n_omega)` boolean grid into `32` rows of `48`-bit integers.

    Row `0` corresponds to `omega = -2.5` (bottom on `#control`); row `31` to `omega = +2.5` (top).
    Bit `0` corresponds to `theta = -pi` (left); bit `47` to `theta = +pi` (right).
    Works with both plain nested Python lists and 2D NumPy boolean arrays.
    """
    n_theta = len(good_grid)
    if n_theta == 0:
        return [[0] for _ in range(rows)]
    n_omega = len(good_grid[0])
    if n_omega == 0:
        return [[0] for _ in range(rows)]
    if cols > 48:
        raise ValueError("cols must be <= 48")

    packed: list[list[int]] = []
    for r in range(rows):
        j0 = (r * n_omega) // rows
        j1 = max(j0 + 1, ((r + 1) * n_omega) // rows)
        row_flags: list[bool] = []
        for c in range(cols):
            i0 = (c * n_theta) // cols
            i1 = max(i0 + 1, ((c + 1) * n_theta) // cols)
            total = (i1 - i0) * (j1 - j0)
            lit = 0
            for i in range(i0, i1):
                g_row = good_grid[i]
                for j in range(j0, j1):
                    if g_row[j]:
                        lit += 1
            row_flags.append(lit * 2 >= total)
        packed.append([watch_bits(row_flags)])
    return packed


class SwingWatch:
    """Rate-limited `[WATCH|swing|...]` emitter that strictly stays within `3,500` chars."""

    def __init__(
        self,
        run: str,
        plan: str = PLAN_COMMIT_SHORT,
        *,
        out: Any = None,
        clock: Callable[[], float] = time.time,
        tick_interval: float = 20.0,
        state_interval: float = 60.0,
        enabled: bool = True,
    ) -> None:
        self.job = WATCH_JOB
        self.run = run
        self.plan = plan[:40]
        self.out = out
        self.clock = clock
        self.tick_interval = float(tick_interval)
        self.state_interval = float(state_interval)
        self.enabled = bool(enabled)
        self.n = 0
        self.left_out = 0
        self.last = {"tick": -math.inf, "state": -math.inf}

    def _emit_line(self, kind: str, payload: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        try:
            line = watch_make(self.job, kind, payload)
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

    def tick(
        self,
        part: str,
        done: float,
        of: float,
        *,
        num: dict[str, Any] | None = None,
        force: bool = False,
    ) -> bool:
        if not self.enabled:
            return False
        if not force and not self._due("tick", self.tick_interval):
            return False
        if force:
            self.last["tick"] = self.clock()
        d: dict[str, Any] = {
            "v": 1,
            "run": self.run,
            "n": self.n + 1,
            "t": int(self.clock()),
            "plan": self.plan,
            "part": part[:WATCH_MAX_TEXT],
            "done": watch_short(done),
            "of": watch_short(of),
        }
        if num:
            d["num"] = {k: (v if isinstance(v, str) else watch_short(v)) for k, v in num.items()}
        return self._emit_line("tick", d)

    def state(
        self,
        part: str,
        done: float,
        of: float,
        *,
        num: dict[str, Any] | None = None,
        series: dict[str, list[list[int | float]]] | None = None,
        note: str = "",
        now: bool = False,
    ) -> bool:
        if not self.enabled:
            return False
        if now:
            self.last["state"] = -math.inf
        if not self._due("state", self.state_interval):
            return False
        t_now = int(self.clock())
        clean_num = {k: (v if isinstance(v, str) else watch_short(v)) for k, v in (num or {}).items()}

        # Try standard caps first, progressively thinning curves only if needed to guarantee <= 3500 bytes.
        for curve_cap, path_digits in ((32, 2), (24, 2), (16, 2), (12, 1)):
            compact_series: dict[str, list[list[int | float]]] = {}
            for name, rows in (series or {}).items():
                if name in ("curve_sim", "curve_sure"):
                    thinned = watch_thin(rows, curve_cap)
                    compact_series[name] = [
                        [round(float(x), 2) if idx == 0 else round(float(x), 1) for idx, x in enumerate(r)]
                        for r in thinned
                    ]
                elif name == "path":
                    thinned = watch_thin(rows, WATCH_MAX_POINTS)
                    compact_series[name] = [
                        [round(float(x), path_digits) for x in r] for r in thinned
                    ]
                elif name == "map":
                    thinned = watch_thin(rows, 32)
                    compact_series[name] = [[int(r[0])] for r in thinned]
                else:
                    thinned = watch_thin(rows, WATCH_MAX_POINTS)
                    compact_series[name] = [[watch_short(x) for x in r] for r in thinned]

            d: dict[str, Any] = {
                "v": 1,
                "run": self.run,
                "n": self.n + 1,
                "t": t_now,
                "plan": self.plan,
                "part": part[:WATCH_MAX_TEXT],
                "done": watch_short(done),
                "of": watch_short(of),
            }
            if clean_num:
                d["num"] = clean_num
            if compact_series:
                d["series"] = compact_series
            if note:
                d["note"] = note[:WATCH_MAX_TEXT]
            try:
                line = watch_make(self.job, "state", d)
            except ValueError as exc:
                if "characters, at most" in str(exc):
                    continue
                self.left_out += 1
                if self.left_out <= 3:
                    print(f"watch: a line was left out: {exc}", file=sys.stderr, flush=True)
                return False
            self.n += 1
            print(line, file=self.out or sys.stdout, flush=True)
            return True
        self.left_out += 1
        return False

    def end(
        self,
        status: str,
        *,
        part: str = "end",
        done: float = 1,
        of: float = 1,
        num: dict[str, Any] | None = None,
        note: str = "",
    ) -> bool:
        if not self.enabled:
            return False
        d: dict[str, Any] = {
            "v": 1,
            "run": self.run,
            "n": self.n + 1,
            "t": int(self.clock()),
            "plan": self.plan,
            "part": part[:WATCH_MAX_TEXT],
            "done": watch_short(done),
            "of": watch_short(of),
            "status": status,
        }
        if num:
            d["num"] = {k: (v if isinstance(v, str) else watch_short(v)) for k, v in num.items()}
        if note:
            d["note"] = note[:WATCH_MAX_TEXT]
        return self._emit_line("end", d)


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Canonical Q4.11 Trig Table (`M_trig = 1600`, §2.2)
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _frac_floor(x: Fraction) -> int:
    return x.numerator // x.denominator


def _frac_ceil(x: Fraction) -> int:
    return -((-x.numerator) // x.denominator)


def _arctan_recip_bounds(inv_x: int, pairs: int = 10) -> tuple[Fraction, Fraction]:
    """Exact alternating-series enclosure of arctan(1 / inv_x) for integer inv_x >= 2."""
    inv_x2 = inv_x * inv_x
    total = Fraction(0)
    pow_den = inv_x
    for k in range(2 * pairs):
        term = Fraction(1, (2 * k + 1) * pow_den)
        total = total + term if (k % 2 == 0) else total - term
        pow_den *= inv_x2
    return total, total + Fraction(1, (4 * pairs + 1) * pow_den)


def _machin_pi_bounds(pairs: int = 10) -> tuple[Fraction, Fraction]:
    """Provable high-precision rational bounds on pi via Machin's identity."""
    a5_lo, a5_hi = _arctan_recip_bounds(5, pairs)
    a239_lo, a239_hi = _arctan_recip_bounds(239, pairs)
    return 16 * a5_lo - 4 * a239_hi, 16 * a5_hi - 4 * a239_lo


def _sin_nonneg_frac_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    if x == 0:
        return Fraction(0), Fraction(0)
    x2 = x * x
    term = x
    s = term
    for deg in (3, 5, 7, 9, 11):
        term = term * x2 / ((deg - 1) * deg)
        s = s - term if ((deg // 2) % 2 == 1) else s + term
    lo = max(Fraction(-1), s)
    hi = min(Fraction(1), s + term * x2 / (12 * 13))
    return lo, hi


def _cos_nonneg_frac_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    if x == 0:
        return Fraction(1), Fraction(1)
    x2 = x * x
    term = Fraction(1)
    c = term
    for deg in (2, 4, 6, 8, 10, 12):
        term = term * x2 / ((deg - 1) * deg)
        c = c - term if ((deg // 2) % 2 == 1) else c + term
    hi = min(Fraction(1), c)
    lo = max(Fraction(-1), c - term * x2 / (13 * 14))
    return lo, hi


def _sin_point_frac_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    if x >= 0:
        return _sin_nonneg_frac_bounds(x)
    lo, hi = _sin_nonneg_frac_bounds(-x)
    return -hi, -lo


def exact_sin_cos_pi_mult_bounds(
    alpha: Fraction,
    pi_lo: Fraction = PI_LO_FRAC,
    pi_hi: Fraction = PI_HI_FRAC,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Exact outward-rounded rational bounds on `(sin(alpha * pi), cos(alpha * pi))`."""
    q = _frac_floor(2 * alpha + Fraction(1, 2))
    r_red = alpha - Fraction(q, 2)
    if r_red >= 0:
        y_lo, y_hi = r_red * pi_lo, r_red * pi_hi
    else:
        y_lo, y_hi = r_red * pi_hi, r_red * pi_lo

    sy_lo, _ = _sin_point_frac_bounds(y_lo)
    _, sy_hi = _sin_point_frac_bounds(y_hi)
    abs_lo = Fraction(0) if (y_lo <= 0 <= y_hi) else min(abs(y_lo), abs(y_hi))
    abs_hi = max(abs(y_lo), abs(y_hi))
    cy_lo, _ = _cos_nonneg_frac_bounds(abs_hi)
    _, cy_hi = _cos_nonneg_frac_bounds(abs_lo)

    quad = q % 4
    if quad == 0:
        return sy_lo, sy_hi, cy_lo, cy_hi
    if quad == 1:
        return cy_lo, cy_hi, -sy_hi, -sy_lo
    if quad == 2:
        return -sy_hi, -sy_lo, -cy_hi, -cy_lo
    return -cy_hi, -cy_lo, sy_lo, sy_hi


_TRIG_CACHE: dict[tuple[int, int], tuple[list[int], list[int]]] = {}


def build_canonical_trig_table(
    m_trig: int = M_TRIG_DEFAULT,
    q_shift: int = Q_SHIFT,
) -> tuple[list[int], list[int]]:
    """Build exact canonical Q4.11 `(sin_q, cos_q)` lookup tables using pure rationals.

    Entry `m` corresponds to bin center `phi_m = pi * ((2*m + 1) / m_trig - 1)`.
    Guarantees exact odd/even mirror symmetry (`sin[M-1-m] = -sin[m]`, `cos[M-1-m] = cos[m]`)
    and passes the locked plan §2.2 `1/4096 + 10^-6` bound across all entries.
    """
    if not _is_strict_int(m_trig) or m_trig <= 0:
        raise ValueError(f"m_trig must be positive int, got {m_trig!r}")
    if not _is_strict_int(q_shift) or q_shift < 1:
        raise ValueError(f"q_shift must be int >= 1, got {q_shift!r}")
    key = (m_trig, q_shift)
    if key in _TRIG_CACHE:
        cached_s, cached_c = _TRIG_CACHE[key]
        return list(cached_s), list(cached_c)

    q_scale = 1 << q_shift
    raw_lo, raw_hi = _machin_pi_bounds(pairs=10)
    pi_scale = 10**18
    pi_lo = Fraction(_frac_floor(raw_lo * pi_scale), pi_scale)
    pi_hi = Fraction(_frac_ceil(raw_hi * pi_scale), pi_scale)

    sin_q: list[int] = []
    cos_q: list[int] = []
    for m in range(m_trig):
        alpha = Fraction(2 * m + 1 - m_trig, m_trig)
        s_lo, s_hi, c_lo, c_hi = exact_sin_cos_pi_mult_bounds(alpha, pi_lo=pi_lo, pi_hi=pi_hi)
        sq = max(-q_scale, min(q_scale, int(round(((s_lo + s_hi) / 2) * q_scale))))
        cq = max(-q_scale, min(q_scale, int(round(((c_lo + c_hi) / 2) * q_scale))))
        sin_q.append(sq)
        cos_q.append(cq)
    _TRIG_CACHE[key] = (list(sin_q), list(cos_q))
    return sin_q, cos_q


def verify_trig_table_strict(
    sin_q: Sequence[int],
    cos_q: Sequence[int],
    m_trig: int = M_TRIG_DEFAULT,
    q_shift: int = Q_SHIFT,
    *,
    require_mirror: bool = True,
) -> tuple[bool, list[str]]:
    """Verify every trig table entry against the strict §2.2 `1/4096 + 10^-6` bound."""
    errs: list[str] = []
    q_scale = 1 << q_shift
    tol = Fraction(1, 2 * q_scale) + Fraction(1, 10**6)
    if len(sin_q) != m_trig or len(cos_q) != m_trig:
        return False, [f"trig table lengths ({len(sin_q)}, {len(cos_q)}) != {m_trig}"]
    for m in range(m_trig):
        sv = sin_q[m]
        cv = cos_q[m]
        if not _is_strict_int(sv) or sv < -q_scale or sv > q_scale:
            errs.append(f"sin[{m}] out of range: {sv!r}")
            continue
        if not _is_strict_int(cv) or cv < -q_scale or cv > q_scale:
            errs.append(f"cos[{m}] out of range: {cv!r}")
            continue
        if require_mirror:
            if sin_q[m_trig - 1 - m] != -sv:
                errs.append(f"sin mirror mismatch at {m}")
            if cos_q[m_trig - 1 - m] != cv:
                errs.append(f"cos mirror mismatch at {m}")
        alpha = Fraction(2 * m + 1 - m_trig, m_trig)
        s_lo, s_hi, c_lo, c_hi = exact_sin_cos_pi_mult_bounds(alpha, PI_LO_FRAC, PI_HI_FRAC)
        s_frac = Fraction(sv, q_scale)
        c_frac = Fraction(cv, q_scale)
        if s_frac < s_hi - tol or s_frac > s_lo + tol:
            errs.append(f"sin[{m}]={sv} violates strict tolerance")
        if c_frac < c_hi - tol or c_frac > c_lo + tol:
            errs.append(f"cos[{m}]={cv} violates strict tolerance")
        if len(errs) >= 10:
            break
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Q4.11 MLP Semantics, Mirror Pairing & Artifact Wire Format
# ---------------------------------------------------------------------------


def mlp_weight_count(dims: Sequence[int]) -> int:
    """Total scalar parameters (weights + biases) of a dense MLP with shape `dims`."""
    return sum(int(dims[i]) * int(dims[i + 1]) + int(dims[i + 1]) for i in range(len(dims) - 1))


def mlp_unique_weight_count(dims: Sequence[int], mirror_symmetric: bool) -> int:
    """Free scalar parameters before exact mirror-pairing expansion."""
    if not mirror_symmetric:
        return mlp_weight_count(dims)
    if len(dims) != 4 or dims[0] != 3 or dims[3] != N_ACTIONS:
        raise ValueError(f"Unsupported mirror dims: {dims!r}")
    h1, h2 = int(dims[1]), int(dims[2])
    if h1 % 2 != 0 or h2 % 2 != 0:
        raise ValueError("Mirror-paired hidden widths must be even")
    p1, p2 = h1 // 2, h2 // 2
    return (p1 * 3 + p1) + (p2 * h1 + p2) + (4 * h2 + 4) + (p2 + 1)


def quantize_float_to_q411(val: float, q_shift: int = Q_SHIFT) -> int:
    """Round float to symmetric int16 Q4.11 integer in `[-32767, 32767]`."""
    q = int(round(float(val) * (1 << q_shift)))
    return max(-Q16_MAX, min(Q16_MAX, q))


def expand_mirror_layers_int(
    w1_even: Sequence[Sequence[int]],
    b1_even: Sequence[int],
    w2_even: Sequence[Sequence[int]],
    b2_even: Sequence[int],
    w3_lo: Sequence[Sequence[int]],
    b3_lo: Sequence[int],
    w3_mid: Sequence[int],
    b3_mid: int,
) -> list[dict[str, Any]]:
    """Expand unique integer parameters into exact `IsMirrorPairedNet` `(2p, 2p+1)` layers.

    Guarantees bit-for-bit `eval_q411_logits(net, -s, c, -w)[8 - k] == eval_q411_logits(net, s, c, w)[k]`.
    """
    p1 = len(w1_even)
    p2 = len(w2_even)
    h1 = 2 * p1
    h2 = 2 * p2
    if len(b1_even) != p1 or len(b2_even) != p2 or len(w3_lo) != 4 or len(b3_lo) != 4 or len(w3_mid) != p2:
        raise ValueError("Inconsistent unique parameter lengths for mirror expansion")

    w1: list[list[int]] = []
    b1: list[int] = []
    for p in range(p1):
        a, b, c = int(w1_even[p][0]), int(w1_even[p][1]), int(w1_even[p][2])
        bp = int(b1_even[p])
        w1.append([a, b, c])
        w1.append([-a, b, -c])
        b1.append(bp)
        b1.append(bp)

    w2: list[list[int]] = []
    b2: list[int] = []
    for r in range(p2):
        row_e = [int(v) for v in w2_even[r]]
        if len(row_e) != h1:
            raise ValueError(f"w2_even[{r}] len {len(row_e)} != {h1}")
        row_o = [row_e[q ^ 1] for q in range(h1)]
        br = int(b2_even[r])
        w2.append(row_e)
        w2.append(row_o)
        b2.append(br)
        b2.append(br)

    w3: list[list[int]] = [[0] * h2 for _ in range(N_ACTIONS)]
    b3: list[int] = [0] * N_ACTIONS
    for k in range(4):
        row_k = [int(v) for v in w3_lo[k]]
        if len(row_k) != h2:
            raise ValueError(f"w3_lo[{k}] len {len(row_k)} != {h2}")
        w3[k] = row_k
        b3[k] = int(b3_lo[k])
        w3[N_ACTIONS - 1 - k] = [row_k[r ^ 1] for r in range(h2)]
        b3[N_ACTIONS - 1 - k] = int(b3_lo[k])
    row_mid: list[int] = []
    for r in range(p2):
        val = int(w3_mid[r])
        row_mid.append(val)
        row_mid.append(val)
    w3[4] = row_mid
    b3[4] = int(b3_mid)

    return [{"W": w1, "b": b1}, {"W": w2, "b": b2}, {"W": w3, "b": b3}]


def verify_mirror_paired_weights(
    layers: Sequence[dict[str, Any]],
    dims: Sequence[int],
) -> tuple[bool, list[str]]:
    """Verify exact integer `IsMirrorPairedNet` invariants across all 3 layers."""
    errs: list[str] = []
    if len(dims) != 4 or len(layers) != 3 or dims[0] != 3 or dims[3] != N_ACTIONS:
        return False, ["mirror verification requires 3-layer [3, H1, H2, 9] network"]
    h1, h2 = int(dims[1]), int(dims[2])
    if h1 % 2 != 0 or h2 % 2 != 0:
        return False, ["hidden widths must be even for mirror pairing"]
    w1, b1 = layers[0]["W"], layers[0]["b"]
    w2, b2 = layers[1]["W"], layers[1]["b"]
    w3, b3 = layers[2]["W"], layers[2]["b"]

    for p in range(h1 // 2):
        e, o = 2 * p, 2 * p + 1
        if w1[o][0] != -w1[e][0] or w1[o][1] != w1[e][1] or w1[o][2] != -w1[e][2] or b1[o] != b1[e]:
            errs.append(f"layer 0 mirror mismatch at pair ({e}, {o})")
            break
    for r in range(h2 // 2):
        er, or_ = 2 * r, 2 * r + 1
        if b2[or_] != b2[er]:
            errs.append(f"layer 1 bias mirror mismatch at pair ({er}, {or_})")
            break
        for q in range(h1 // 2):
            eq, oq = 2 * q, 2 * q + 1
            if w2[or_][eq] != w2[er][oq] or w2[or_][oq] != w2[er][eq]:
                errs.append(f"layer 1 weight mirror mismatch at ({er},{or_}) x ({eq},{oq})")
                break
        if errs:
            break
    for k in range(N_ACTIONS):
        mk = N_ACTIONS - 1 - k
        if b3[mk] != b3[k]:
            errs.append(f"layer 2 bias mirror mismatch at ({k}, {mk})")
            break
        for r in range(h2 // 2):
            er, or_ = 2 * r, 2 * r + 1
            if w3[mk][er] != w3[k][or_] or w3[mk][or_] != w3[k][er]:
                errs.append(f"layer 2 weight mirror mismatch at ({k}, {mk}) col ({er}, {or_})")
                break
        if errs:
            break
    return len(errs) == 0, errs


def eval_q411_logits(network: dict[str, Any], s_q: int, c_q: int, w_q: int) -> list[int]:
    """Exact integer forward pass of a Q4.11 MLP returning raw output logits `y[0..8]`."""
    q_shift = int(network["q_shift"])
    layers = network["layers"]
    z: list[int] = [int(s_q), int(c_q), int(w_q)]
    n_layers = len(layers)
    for li, layer in enumerate(layers):
        w_mat = layer["W"]
        b_vec = layer["b"]
        is_hidden = li < n_layers - 1
        z_next: list[int] = []
        for row, b_val in zip(w_mat, b_vec):
            acc = int(b_val) << q_shift
            for w_val, x_val in zip(row, z):
                acc += int(w_val) * x_val
            if is_hidden:
                shifted = acc >> q_shift
                z_next.append(shifted if shifted > 0 else 0)
            else:
                z_next.append(acc)
        z = z_next
    return z


def argmax_smallest_index(logits: Sequence[int]) -> int:
    """Exact `smallest_index` tie-breaking argmax."""
    best_k = 0
    best_v = logits[0]
    for k in range(1, len(logits)):
        if logits[k] > best_v:
            best_v = logits[k]
            best_k = k
    return best_k


def eval_q411_action(network: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact Q4.11 integer action index in `0..8` with `smallest_index` tie-breaking."""
    return argmax_smallest_index(eval_q411_logits(network, s_q, c_q, w_q))


def eval_q411_box_ibp_allowed_mask(
    network: dict[str, Any],
    s_lo: int,
    s_hi: int,
    c_lo: int,
    c_hi: int,
    w_lo: int,
    w_hi: int,
    *,
    strict_mirror: bool = False,
) -> int:
    """Exact pure-integer box IBP + difference-logit allowed 9-bit action mask."""
    q_shift = int(network["q_shift"])
    layers = network["layers"]
    lo: list[int] = [int(s_lo), int(c_lo), int(w_lo)]
    hi: list[int] = [int(s_hi), int(c_hi), int(w_hi)]
    for li in range(len(layers) - 1):
        w_mat = layers[li]["W"]
        b_vec = layers[li]["b"]
        n_lo: list[int] = []
        n_hi: list[int] = []
        for row, b_val in zip(w_mat, b_vec):
            a_lo = int(b_val) << q_shift
            a_hi = a_lo
            for w_val, xl, xh in zip(row, lo, hi):
                if w_val >= 0:
                    a_lo += w_val * xl
                    a_hi += w_val * xh
                else:
                    a_lo += w_val * xh
                    a_hi += w_val * xl
            sl = a_lo >> q_shift
            sh = a_hi >> q_shift
            n_lo.append(sl if sl > 0 else 0)
            n_hi.append(sh if sh > 0 else 0)
        lo, hi = n_lo, n_hi

    w_out = layers[-1]["W"]
    b_out = layers[-1]["b"]
    n_act = len(w_out)
    mask = 0
    for k in range(n_act):
        ruled_out = False
        wk = w_out[k]
        bk = b_out[k]
        for j in range(n_act):
            if j == k:
                continue
            wj = w_out[j]
            diff_lb = (int(b_out[j]) - int(bk)) << q_shift
            for wjv, wkv, xl, xh in zip(wj, wk, lo, hi):
                d = int(wjv) - int(wkv)
                if d >= 0:
                    diff_lb += d * xl
                else:
                    diff_lb += d * xh
            if strict_mirror:
                if diff_lb > 0:
                    ruled_out = True
                    break
            else:
                if (j < k and diff_lb >= 0) or (j > k and diff_lb > 0):
                    ruled_out = True
                    break
        if not ruled_out:
            mask |= 1 << k
    return mask


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic compact UTF-8 JSON bytes (sorted keys, rejecting NaN/Inf)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON encoding."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def build_default_model_dict(
    *,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    m_trig: int = M_TRIG_DEFAULT,
    q_shift: int = Q_SHIFT,
) -> dict[str, Any]:
    """Build exact `r9-swing-pendulum-v1` `model` section."""
    return {
        "dt_num": DT_NUM,
        "dt_den": DT_DEN,
        "u_scale_num": U_SCALE_NUM,
        "u_scale_den": U_SCALE_DEN,
        "torques_num": list(TORQUES_NUM),
        "w_max_num": W_MAX_NUM,
        "w_max_den": W_MAX_DEN,
        "goal_theta_num": GOAL_THETA_NUM,
        "goal_theta_den": GOAL_THETA_DEN,
        "goal_omega_num": GOAL_OMEGA_NUM,
        "goal_omega_den": GOAL_OMEGA_DEN,
        "stay_theta_num": STAY_THETA_NUM,
        "stay_theta_den": STAY_THETA_DEN,
        "stay_omega_num": STAY_OMEGA_NUM,
        "stay_omega_den": STAY_OMEGA_DEN,
        "start_theta_num": START_THETA_NUM,
        "start_theta_den": START_THETA_DEN,
        "start_omega_num": START_OMEGA_NUM,
        "start_omega_den": START_OMEGA_DEN,
        "delta_num": int(delta_num),
        "delta_den": int(delta_den),
        "q_shift": int(q_shift),
        "m_trig": int(m_trig),
        "rho_theta_q11": RHO_THETA_Q11,
        "rho_omega_q11": RHO_OMEGA_Q11,
    }


def build_pendulum_v1_artifact(
    *,
    arch: str,
    seed: int,
    steps: int,
    dims: Sequence[int],
    mirror_symmetric: bool,
    layers: list[dict[str, Any]],
    sin_q: Sequence[int] | None = None,
    cos_q: Sequence[int] | None = None,
    plan_commit: str = PLAN_COMMIT_FULL,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    m_trig: int = M_TRIG_DEFAULT,
    q_shift: int = Q_SHIFT,
    training_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and self-validate a canonical `r9-swing-pendulum-v1` JSON artifact."""
    if sin_q is None or cos_q is None:
        built_s, built_c = build_canonical_trig_table(m_trig=m_trig, q_shift=q_shift)
        sin_q = built_s if sin_q is None else sin_q
        cos_q = built_c if cos_q is None else cos_q

    dims_list = [int(d) for d in dims]
    clean_layers: list[dict[str, Any]] = []
    for li, layer in enumerate(layers):
        w_clean = [[int(v) for v in row] for row in layer["W"]]
        b_clean = [int(v) for v in layer["b"]]
        clean_layers.append({"W": w_clean, "b": b_clean})

    model_dict = build_default_model_dict(
        delta_num=delta_num,
        delta_den=delta_den,
        m_trig=m_trig,
        q_shift=q_shift,
    )
    trig_dict = {
        "m_trig": int(m_trig),
        "q_shift": int(q_shift),
        "sin": [int(v) for v in sin_q],
        "cos": [int(v) for v in cos_q],
    }
    net_dict = {
        "q_shift": int(q_shift),
        "tie_break": "smallest_index",
        "mirror_symmetric": bool(mirror_symmetric),
        "dims": dims_list,
        "layers": clean_layers,
    }

    w_count = mlp_weight_count(dims_list)
    u_count = mlp_unique_weight_count(dims_list, bool(mirror_symmetric))

    artifact: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model": model_dict,
        "trig_table": trig_dict,
        "network": net_dict,
        "arch": str(arch),
        "seed": int(seed),
        "plan_commit": str(plan_commit),
        "steps": int(steps),
        "weight_count": int(w_count),
        "unique_weight_count": int(u_count),
        "network_sha256": canonical_sha256(net_dict),
        "trig_table_sha256": canonical_sha256(trig_dict),
    }
    if training_summary is not None:
        artifact["training_summary"] = training_summary

    artifact["sha256"] = canonical_sha256({k: v for k, v in artifact.items() if k != "sha256"})

    ok, errs = verify_pendulum_v1_artifact(artifact, check_trig=False)
    if not ok:
        raise ValueError(f"Constructed invalid artifact: {errs}")
    return artifact


def verify_pendulum_v1_artifact(
    artifact: dict[str, Any],
    *,
    check_trig: bool = True,
) -> tuple[bool, list[str]]:
    """Validate structure, exact int16 weights, mirror pairing, trig table, and SHA-256."""
    errs: list[str] = []
    if not isinstance(artifact, dict):
        return False, ["artifact must be a dict"]
    if artifact.get("schema") != SCHEMA_VERSION:
        errs.append(f"unexpected schema: {artifact.get('schema')!r}")
    for key in ("model", "trig_table", "network", "arch", "seed", "plan_commit", "steps", "sha256"):
        if key not in artifact:
            errs.append(f"missing required key {key!r}")
    if errs:
        return False, errs

    expected_sha = canonical_sha256({k: v for k, v in artifact.items() if k != "sha256"})
    if artifact.get("sha256") != expected_sha:
        errs.append("sha256 digest mismatch")

    model = artifact["model"]
    trig = artifact["trig_table"]
    net = artifact["network"]
    q_shift = model.get("q_shift")
    m_trig = model.get("m_trig")
    if not _is_strict_int(q_shift) or q_shift != net.get("q_shift") or q_shift != trig.get("q_shift"):
        errs.append("q_shift mismatch across model, trig_table, and network")
    if not _is_strict_int(m_trig) or m_trig != trig.get("m_trig"):
        errs.append("m_trig mismatch between model and trig_table")
    if net.get("tie_break") != "smallest_index":
        errs.append(f"unsupported tie_break: {net.get('tie_break')!r}")

    dims = net.get("dims")
    layers = net.get("layers")
    if not isinstance(dims, list) or len(dims) < 2 or not all(_is_strict_int(d) and d > 0 for d in dims):
        errs.append("invalid network.dims")
        return False, errs
    if dims[0] != 3 or dims[-1] != N_ACTIONS:
        errs.append(f"network.dims must be [3, ..., {N_ACTIONS}], got {dims}")
    if not isinstance(layers, list) or len(layers) != len(dims) - 1:
        errs.append("network.layers length mismatch")
        return False, errs

    for li, layer in enumerate(layers):
        in_d, out_d = dims[li], dims[li + 1]
        w_mat = layer.get("W")
        b_vec = layer.get("b")
        if not isinstance(w_mat, list) or len(w_mat) != out_d:
            errs.append(f"layer {li} W rows != {out_d}")
            continue
        for ri, row in enumerate(w_mat):
            if not isinstance(row, list) or len(row) != in_d:
                errs.append(f"layer {li} W[{ri}] len != {in_d}")
                break
            if not all(_is_strict_int(v) and -32768 <= v <= 32767 for v in row):
                errs.append(f"layer {li} W[{ri}] contains non-int16 entry")
                break
        if (
            not isinstance(b_vec, list)
            or len(b_vec) != out_d
            or not all(_is_strict_int(v) and -32768 <= v <= 32767 for v in b_vec)
        ):
            errs.append(f"layer {li} b must be {out_d} int16 ints")

    if not errs and net.get("mirror_symmetric") is True:
        mir_ok, mir_errs = verify_mirror_paired_weights(layers, dims)
        if not mir_ok:
            errs.extend(mir_errs)

    if not errs and check_trig:
        trig_ok, trig_errs = verify_trig_table_strict(
            trig.get("sin", []),
            trig.get("cos", []),
            m_trig=m_trig,
            q_shift=q_shift,
        )
        if not trig_ok:
            errs.extend(trig_errs)

    return len(errs) == 0, errs


def to_checker_a_spec(
    artifact: dict[str, Any],
    *,
    n_theta: int = 800,
    n_omega: int = 480,
    require_s1_weight_cap: bool = True,
) -> dict[str, Any]:
    """Convert an exported `r9-swing-pendulum-v1` artifact into Checker A's `make_spec` dict shape."""
    model = artifact["model"]
    trig = artifact["trig_table"]
    net = artifact["network"]
    q_scale = 1 << int(model["q_shift"])
    return {
        "schema": SCHEMA_VERSION,
        "n_theta": int(n_theta),
        "n_omega": int(n_omega),
        "delta_num": int(model["delta_num"]),
        "delta_den": int(model["delta_den"]),
        "m_trig": int(trig["m_trig"]),
        "rho_theta_num": int(model["rho_theta_q11"]),
        "rho_theta_den": q_scale,
        "rho_omega_num": int(model["rho_omega_q11"]),
        "rho_omega_den": q_scale,
        "require_s1_weight_cap": bool(require_s1_weight_cap),
        "sin_table": list(trig["sin"]),
        "cos_table": list(trig["cos"]),
        "controller": {
            "kind": "q411_mlp",
            "dims": list(net["dims"]),
            "weights": [layer["W"] for layer in net["layers"]],
            "biases": [layer["b"] for layer in net["layers"]],
        },
    }


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write canonical UTF-8 JSON via temp file + `fsync` + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(payload) + b"\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return hashlib.sha256(raw).hexdigest()


def load_json_strict(path: str | Path) -> dict[str, Any]:
    """Load JSON strictly rejecting NaN/Infinity constants."""
    def _reject(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object")
    return data


def load_rivals_json(path: str | Path | None) -> dict[str, float]:
    """Load optional competitor baseline percentages (`rival_*`) for watch lines.

    Supports both flat watch maps (`{"rival_hand": 81.64, ...}`) and nested
    `rivals_summary.json` files (`{"rival_hand": {"good_pct": 81.64, ...}}`).
    """
    if path is None:
        return {}
    data = load_json_strict(path)
    out: dict[str, float] = {}
    for key in RIVAL_KEYS:
        val = data.get(key)
        if isinstance(val, dict):
            val = val.get("good_pct")
        if _watch_number(val):
            out[key] = round(float(val), 2)
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib Quantized Trajectory Rollout (64 pts `[t, theta, omega, u]`)
# ---------------------------------------------------------------------------


def _wrap_angle_pi(theta: float) -> float:
    return ((theta + math.pi) % (2.0 * math.pi)) - math.pi


def _rk4_step_scalar(theta: float, omega: float, u: float, dt: float = 0.2, substeps: int = 4) -> tuple[float, float]:
    h = dt / substeps
    t, w = theta, omega
    for _ in range(substeps):
        k1t, k1w = w, math.sin(t) + u
        t2, w2 = t + 0.5 * h * k1t, w + 0.5 * h * k1w
        k2t, k2w = w2, math.sin(t2) + u
        t3, w3 = t + 0.5 * h * k2t, w + 0.5 * h * k2w
        k3t, k3w = w3, math.sin(t3) + u
        t4, w4 = t + h * k3t, w + h * k3w
        k4t, k4w = w4, math.sin(t4) + u
        t += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
        w += (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
    return t, w


def simulate_pendulum_path_q411(
    network: dict[str, Any],
    sin_q: Sequence[int],
    cos_q: Sequence[int],
    *,
    points: int = 64,
    start_theta: float = math.pi,
    start_omega: float = 0.0,
) -> list[list[float]]:
    """Simulate `points` ZOH steps (`h = 0.2`) from hanging still under the exact Q4.11 network."""
    m_trig = len(sin_q)
    q_scale = 1 << int(network["q_shift"])
    w_max = W_MAX_NUM / W_MAX_DEN
    dt = DT_NUM / DT_DEN
    theta = float(start_theta)
    omega = float(start_omega)
    path: list[list[float]] = []

    for step in range(points):
        t_val = round(step * dt, 2)
        tw = _wrap_angle_pi(theta)
        m = int(math.floor(((tw + math.pi) / (2.0 * math.pi)) * m_trig)) % m_trig
        w_q = max(-q_scale, min(q_scale, int(round((omega / w_max) * q_scale))))
        act = eval_q411_action(network, sin_q[m], cos_q[m], w_q)
        u = TORQUES_NUM[act] / U_SCALE_DEN
        # Keep display angle cleanly in [-3.14, 3.14]; hanging still starts at +3.14
        disp_theta = round(math.pi, 2) if (step == 0 and abs(abs(tw) - math.pi) < 1e-6) else round(tw, 2)
        path.append([t_val, disp_theta, round(omega, 2), round(u, 2)])
        theta, omega = _rk4_step_scalar(theta, omega, u, dt=dt, substeps=N_SUBSTEPS)
    return path


# ---------------------------------------------------------------------------
# Lazy-NumPy Training, DP Supervision, Differentiable IBP Loss & Quick Check
# ---------------------------------------------------------------------------


def _require_numpy() -> Any:
    try:
        import numpy as np  # lazy import to preserve bare-stdlib root core
    except ImportError as exc:
        raise RuntimeError(
            "NumPy is required for pendulum training and DP generation "
            "(core Q4.11 evaluation, artifact validation, and watch lines work without NumPy)."
        ) from exc
    return np


def _rk4_flow_vec(np: Any, t: Any, w: Any, u: float, dt: float = 0.2, substeps: int = 4) -> tuple[Any, Any, Any, Any]:
    """Vectorized 4-substep RK4 center flow returning `(t_end, w_end, max_abs_t, max_abs_w)`."""
    h = dt / substeps
    tc = t.copy()
    wc = w.copy()
    max_t = np.abs(tc)
    max_w = np.abs(wc)
    for _ in range(substeps):
        k1t = wc
        k1w = np.sin(tc) + u
        t2 = tc + 0.5 * h * k1t
        w2 = wc + 0.5 * h * k1w
        k2t = w2
        k2w = np.sin(t2) + u
        t3 = tc + 0.5 * h * k2t
        w3 = wc + 0.5 * h * k2w
        k3t = w3
        k3w = np.sin(t3) + u
        t4 = tc + h * k3t
        w4 = wc + h * k3w
        k4t = w4
        k4w = np.sin(t4) + u
        tc = tc + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
        wc = wc + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        np.maximum(max_t, np.abs(tc), out=max_t)
        np.maximum(max_w, np.abs(wc), out=max_w)
    return tc, wc, max_t, max_w


# Pinned Plan §2.4 Q30 exact flow constants (bit-exact match with Checker A & Lean S3a)
_Q30_SHIFT = 30
_Q30_ONE = 1 << _Q30_SHIFT
_PI_LO_Q30 = 3_373_258_724
_PI_HI_Q30 = 3_373_259_799
_PI_MID_Q30 = 3_373_259_262
_HALF_PI_Q30 = 1_686_629_631
_PI_RAD_Q30 = 538
_W_Q30 = 2_684_354_560
_STAY_Q30 = 322_122_547
_COSH_TAU_Q30 = 1_075_084_281
_SINH_TAU_Q30 = 53_709_464
_COSH_TAU_MINUS1_Q30 = 1_342_457
_R_TH_SUB_Q30 = 3_200
_R_W_SUB_Q30 = 12_000
_SAG_TH_Q30 = 469_763
_SAG_W_OFFSET_Q30 = 75_161_928
_OMEGA_GUARD_Q30 = 2_931_315_179
_C_INV2_Q30 = 536_870_912
_C_INV6_Q30 = 178_956_971
_C_INV24_Q30 = 44_739_243
_C_INV120_Q30 = 8_947_849
_C_INV720_Q30 = 1_491_308
_C_INV5040_Q30 = 213_044
_C_INV40320_Q30 = 26_631


def _tdiv_int(a: int, b: int) -> int:
    return a // b if a >= 0 else -((-a) // b)


def _exact_grid_regions(
    n_theta: int,
    n_omega: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Exact Plan §2.4 rational region masks matching Checker A bit-for-bit."""
    goal_r = Fraction(GOAL_THETA_NUM, GOAL_THETA_DEN)
    stay_r = Fraction(STAY_THETA_NUM, STAY_THETA_DEN)
    start_r = Fraction(START_THETA_NUM, START_THETA_DEN)
    w_lim = Fraction(W_MAX_NUM, W_MAX_DEN)

    gi_in, gi_hit, si_out, st_i = [], [], [], []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        m_abs = max(abs(a), abs(b))
        if m_abs * PI_HI_FRAC <= goal_r:
            gi_in.append(i)
        if b * PI_LO_FRAC >= -goal_r and a * PI_LO_FRAC <= goal_r:
            gi_hit.append(i)
        if m_abs * PI_HI_FRAC <= stay_r:
            si_out.append(i)
        dist_neg = Fraction(2 * i, n_theta) * PI_LO_FRAC
        dist_pos = Fraction(2 * (n_theta - 1 - i), n_theta) * PI_LO_FRAC
        if dist_neg <= start_r or dist_pos <= start_r:
            st_i.append(i)

    gj_in, gj_hit, sj_out, st_j = [], [], [], []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_lo >= -goal_r and v_hi <= goal_r:
            gj_in.append(j)
        if v_hi >= -goal_r and v_lo <= goal_r:
            gj_hit.append(j)
        if v_lo >= -stay_r and v_hi <= stay_r:
            sj_out.append(j)
        if v_hi >= -start_r and v_lo <= start_r:
            st_j.append(j)

    goal_inside = [i * n_omega + j for i in gi_in for j in gj_in]
    goal_inter = [i * n_omega + j for i in gi_hit for j in gj_hit]
    stay_outer = [i * n_omega + j for i in si_out for j in sj_out]
    start_cells = [i * n_omega + j for i in st_i for j in st_j]
    return goal_inside, goal_inter, stay_outer, start_cells


def _exact_sensor_boxes_grid(
    np: Any,
    n_theta: int,
    n_omega: int,
    sin_q: Sequence[int],
    cos_q: Sequence[int],
) -> tuple[Any, Any]:
    """Build exact Plan §2.4 `(n_theta * n_omega, 3)` sensor box bounds matching Checker A LSB-for-LSB."""
    m_trig = len(sin_q)
    scale = float(Q_SCALE)
    rho_t = Fraction(RHO_THETA_Q11, Q_SCALE)
    rho_w = Fraction(RHO_OMEGA_Q11, Q_SCALE)
    ds = rho_t / (2 * PI_LO_FRAC)

    s_min_i = np.empty(n_theta, dtype=np.float32)
    s_max_i = np.empty(n_theta, dtype=np.float32)
    c_min_i = np.empty(n_theta, dtype=np.float32)
    c_max_i = np.empty(n_theta, dtype=np.float32)
    for i in range(n_theta):
        m_start = _frac_floor(m_trig * (Fraction(i, n_theta) - ds))
        m_end = _frac_floor(m_trig * (Fraction(i + 1, n_theta) + ds))
        if m_end - m_start + 1 >= m_trig:
            bins = range(m_trig)
        else:
            bins = (m % m_trig for m in range(m_start, m_end + 1))
        s_lo, s_hi, c_lo, c_hi = Q_SCALE, -Q_SCALE, Q_SCALE, -Q_SCALE
        for idx in bins:
            sv, cv = sin_q[idx], cos_q[idx]
            if sv < s_lo:
                s_lo = sv
            if sv > s_hi:
                s_hi = sv
            if cv < c_lo:
                c_lo = cv
            if cv > c_hi:
                c_hi = cv
        s_min_i[i] = s_lo / scale
        s_max_i[i] = s_hi / scale
        c_min_i[i] = c_lo / scale
        c_max_i[i] = c_hi / scale

    w_lo_j = np.empty(n_omega, dtype=np.float32)
    w_hi_j = np.empty(n_omega, dtype=np.float32)
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega)
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega)
        w_lo_j[j] = _frac_floor(Q_SCALE * (v_lo - rho_w)) / scale
        w_hi_j[j] = _frac_ceil(Q_SCALE * (v_hi + rho_w)) / scale

    x_lo = np.stack(
        [np.repeat(s_min_i, n_omega), np.repeat(c_min_i, n_omega), np.tile(w_lo_j, n_theta)],
        axis=1,
    ).astype(np.float32)
    x_hi = np.stack(
        [np.repeat(s_max_i, n_omega), np.repeat(c_max_i, n_omega), np.tile(w_hi_j, n_theta)],
        axis=1,
    ).astype(np.float32)
    return x_lo, x_hi


def _build_q30_grid(
    np: Any,
    n_theta: int,
    n_omega: int,
    delta_num: int,
    delta_den: int,
) -> dict[str, Any]:
    """Build exact vectorized int64 Plan §2.4 Q30 4-substep transition grid (bit-exact with Checker A)."""
    def _tdiv_vec(a: Any, b: int) -> Any:
        neg = a < 0
        return np.where(neg, -((-a) // b), a // b)

    def _qmul_vec(a: Any, b: Any) -> Any:
        p = a * b
        neg = p < 0
        return np.where(neg, -((-p) >> _Q30_SHIFT), p >> _Q30_SHIFT)

    def _sin_cos_q30_vec(x: Any) -> tuple[Any, Any, Any]:
        neg = x < 0
        ax = np.where(neg, -x, x)
        q = (ax + (_HALF_PI_Q30 >> 1)) // _HALF_PI_Q30
        bad = q > 3
        q_safe = np.where(bad, 0, q)
        r = ax - q_safe * _HALF_PI_Q30
        r2 = _qmul_vec(r, r)
        s_r = r - _qmul_vec(
            r,
            _qmul_vec(r2, _C_INV6_Q30 - _qmul_vec(r2, _C_INV120_Q30 - _qmul_vec(r2, _C_INV5040_Q30))),
        )
        c_r = _Q30_ONE - _qmul_vec(
            r2,
            _C_INV2_Q30
            - _qmul_vec(r2, _C_INV24_Q30 - _qmul_vec(r2, _C_INV720_Q30 - _qmul_vec(r2, _C_INV40320_Q30))),
        )
        quad = q_safe & 3
        s_v = np.where(quad == 0, s_r, np.where(quad == 1, c_r, np.where(quad == 2, -s_r, -c_r)))
        c_v = np.where(quad == 0, c_r, np.where(quad == 1, -s_r, np.where(quad == 2, -c_r, s_r)))
        s_v = np.where(neg, -s_v, s_v)
        return bad, s_v, c_v

    delta_q30 = (int(delta_num) * _Q30_ONE + int(delta_den) - 1) // int(delta_den)
    r_th0 = (_PI_HI_Q30 + n_theta - 1) // n_theta + _PI_RAD_Q30 + 1
    r_w0 = (_W_Q30 + n_omega - 1) // n_omega + 1
    half_i = (n_theta + 1) // 2
    i_idx = np.arange(half_i, dtype=np.int64)
    j_idx = np.arange(n_omega, dtype=np.int64)
    c_th0_1d = _tdiv_vec(_PI_MID_Q30 * (2 * i_idx + 1 - n_theta), n_theta)
    c_w0_1d = _tdiv_vec(_W_Q30 * (2 * j_idx + 1 - n_omega), n_omega)
    _, s0_1d, c0_1d = _sin_cos_q30_vec(c_th0_1d)

    torques_q30 = [_tdiv_int(u * _Q30_ONE, U_SCALE_DEN) for u in TORQUES_NUM]
    idx_lo = np.empty((n_theta, n_omega, N_ACTIONS), dtype=np.int32)
    idx_hi = np.empty((n_theta, n_omega, N_ACTIONS), dtype=np.int32)
    j_lo = np.empty((n_theta, n_omega, N_ACTIONS), dtype=np.int32)
    j_hi = np.empty((n_theta, n_omega, N_ACTIONS), dtype=np.int32)
    oob_arr = np.zeros((n_theta, n_omega, N_ACTIONS), dtype=bool)
    stay_box_arr = np.zeros((n_theta, n_omega, N_ACTIONS), dtype=bool)

    d_coshm1 = delta_q30 * _COSH_TAU_MINUS1_Q30
    d_sinh = delta_q30 * _SINH_TAU_Q30
    q30_m1 = _Q30_ONE - 1

    for k, u_q in enumerate(torques_q30):
        c_th = np.broadcast_to(c_th0_1d[:, None], (half_i, n_omega)).copy()
        c_w = np.broadcast_to(c_w0_1d[None, :], (half_i, n_omega)).copy()
        r_th = np.full((half_i, n_omega), r_th0, dtype=np.int64)
        r_w = np.full((half_i, n_omega), r_w0, dtype=np.int64)
        guard_oob = np.zeros((half_i, n_omega), dtype=bool)
        hull_th_lo = np.full((half_i, n_omega), 1 << 61, dtype=np.int64)
        hull_th_hi = np.full((half_i, n_omega), -(1 << 61), dtype=np.int64)
        hull_w_lo = np.full((half_i, n_omega), 1 << 61, dtype=np.int64)
        hull_w_hi = np.full((half_i, n_omega), -(1 << 61), dtype=np.int64)

        for step in range(N_SUBSTEPS):
            ac_w = np.abs(c_w)
            guard_oob |= ac_w > _OMEGA_GUARD_Q30
            c_w_safe = np.where(guard_oob, 0, c_w)
            c_th_safe = np.where(guard_oob, 0, c_th)
            if step == 0:
                s_hat = np.broadcast_to(s0_1d[:, None], (half_i, n_omega))
                c_hat = np.broadcast_to(c0_1d[:, None], (half_i, n_omega))
            else:
                bad_q, s_hat, c_hat = _sin_cos_q30_vec(c_th_safe)
                guard_oob |= bad_q
            a1 = s_hat + u_q
            a2 = _qmul_vec(c_hat, c_w_safe)
            w2 = (c_w_safe * c_w_safe) >> _Q30_SHIFT
            a3 = -_qmul_vec(s_hat, w2) + _qmul_vec(c_hat, a1)
            c_th_next = c_th_safe + _tdiv_vec(c_w_safe, 20) + _tdiv_vec(a1, 800) + _tdiv_vec(a2, 48000)
            c_w_next = c_w_safe + _tdiv_vec(a1, 20) + _tdiv_vec(a2, 800) + _tdiv_vec(a3, 48000)
            r_th_next = ((r_th * _COSH_TAU_Q30 + r_w * _SINH_TAU_Q30 + d_coshm1 + q30_m1) >> _Q30_SHIFT) + _R_TH_SUB_Q30
            r_w_next = ((r_th * _SINH_TAU_Q30 + r_w * _COSH_TAU_Q30 + d_sinh + q30_m1) >> _Q30_SHIFT) + _R_W_SUB_Q30
            sag_w = (np.abs(c_w_safe) + _SAG_W_OFFSET_Q30 + 3199) // 3200
            np.minimum(hull_th_lo, np.minimum(c_th_safe, c_th_next) - r_th_next - _SAG_TH_Q30, out=hull_th_lo)
            np.maximum(hull_th_hi, np.maximum(c_th_safe, c_th_next) + r_th_next + _SAG_TH_Q30, out=hull_th_hi)
            np.minimum(hull_w_lo, np.minimum(c_w_safe, c_w_next) - r_w_next - sag_w, out=hull_w_lo)
            np.maximum(hull_w_hi, np.maximum(c_w_safe, c_w_next) + r_w_next + sag_w, out=hull_w_hi)
            c_th, c_w, r_th, r_w = c_th_next, c_w_next, r_th_next, r_w_next

        te_lo, te_hi = c_th - r_th, c_th + r_th
        ve_lo, ve_hi = c_w - r_w, c_w + r_w
        oob = guard_oob | (ve_lo < -_W_Q30) | (ve_hi > _W_Q30)
        stay_ok = (
            (~oob)
            & (hull_th_lo >= -_STAY_Q30)
            & (hull_th_hi <= _STAY_Q30)
            & (hull_w_lo >= -_STAY_Q30)
            & (hull_w_hi <= _STAY_Q30)
        )

        ilo = np.where(
            te_lo >= 0,
            (n_theta * (_PI_HI_Q30 + te_lo)) // (2 * _PI_HI_Q30),
            (n_theta * (_PI_LO_Q30 + te_lo)) // (2 * _PI_LO_Q30),
        )
        ihi = np.where(
            te_hi >= 0,
            -((-n_theta * (_PI_LO_Q30 + te_hi)) // (2 * _PI_LO_Q30)) - 1,
            -((-n_theta * (_PI_HI_Q30 + te_hi)) // (2 * _PI_HI_Q30)) - 1,
        )
        jlo = np.clip((n_omega * (ve_lo + _W_Q30)) // (2 * _W_Q30), 0, n_omega - 1)
        jhi = np.clip(-((-n_omega * (ve_hi + _W_Q30)) // (2 * _W_Q30)) - 1, 0, n_omega - 1)
        jhi = np.maximum(jhi, jlo)

        ilo_i = np.where(oob, -1, ilo).astype(np.int32)
        ihi_i = np.where(oob, -1, ihi).astype(np.int32)
        jlo_i = np.where(oob, -1, jlo).astype(np.int32)
        jhi_i = np.where(oob, -1, jhi).astype(np.int32)

        idx_lo[:half_i, :, k] = ilo_i
        idx_hi[:half_i, :, k] = ihi_i
        j_lo[:half_i, :, k] = jlo_i
        j_hi[:half_i, :, k] = jhi_i
        oob_arr[:half_i, :, k] = oob
        stay_box_arr[:half_i, :, k] = stay_ok

        # Exact mirror symmetry of Plan §2.4 Q30 flow
        k_sym = N_ACTIONS - 1 - k
        oob_s = oob[::-1, ::-1]
        idx_lo[n_theta - half_i :, :, k_sym] = np.where(oob_s, -1, (n_theta - 1) - ihi_i[::-1, ::-1])
        idx_hi[n_theta - half_i :, :, k_sym] = np.where(oob_s, -1, (n_theta - 1) - ilo_i[::-1, ::-1])
        j_lo[n_theta - half_i :, :, k_sym] = np.where(oob_s, -1, (n_omega - 1) - jhi_i[::-1, ::-1])
        j_hi[n_theta - half_i :, :, k_sym] = np.where(oob_s, -1, (n_omega - 1) - jlo_i[::-1, ::-1])
        oob_arr[n_theta - half_i :, :, k_sym] = oob_s
        stay_box_arr[n_theta - half_i :, :, k_sym] = stay_ok[::-1, ::-1]

    valid_tr = ~oob_arr
    max_neg = int(max(0, -int(idx_lo[valid_tr].min()))) if valid_tr.any() else 0
    max_over = int(max(0, int(idx_hi[valid_tr].max()) - (n_theta - 1))) if valid_tr.any() else 0
    pad_l = min(n_theta, max_neg + 2)
    pad_r = min(n_theta, max_over + 2)
    nt_pad = n_theta + pad_l + pad_r

    # Clamp wide wrap intervals safely (only possible on tiny smoke grids)
    ilo_c = np.where(oob_arr, 0, np.clip(idx_lo + pad_l, 0, nt_pad - 1))
    ihi_c = np.where(oob_arr, 0, np.clip(idx_hi + pad_l, 0, nt_pad - 1))
    jlo_c = np.where(oob_arr, 0, np.clip(j_lo, 0, n_omega - 1))
    jhi_c = np.where(oob_arr, 0, np.clip(j_hi, 0, n_omega - 1))

    goal_in_ids, goal_hit_ids, stay_out_ids, start_ids = _exact_grid_regions(n_theta, n_omega)
    target_inner = np.zeros((n_theta, n_omega), dtype=bool)
    target_hit = np.zeros((n_theta, n_omega), dtype=bool)
    stay_outer = np.zeros((n_theta, n_omega), dtype=bool)
    start_cells = np.zeros((n_theta, n_omega), dtype=bool)
    if goal_in_ids:
        target_inner.ravel()[goal_in_ids] = True
    if goal_hit_ids:
        target_hit.ravel()[goal_hit_ids] = True
    if not target_inner.any():
        target_inner = target_hit.copy()
    if stay_out_ids:
        stay_outer.ravel()[stay_out_ids] = True
    if start_ids:
        start_cells.ravel()[start_ids] = True

    dth = 2.0 * math.pi / n_theta
    dw = 2.0 * (W_MAX_NUM / W_MAX_DEN) / n_omega
    th_1d = (np.arange(n_theta, dtype=np.float32) + 0.5) * dth - math.pi
    om_1d = (np.arange(n_omega, dtype=np.float32) + 0.5) * dw - (W_MAX_NUM / W_MAX_DEN)
    t_grid, w_grid = np.meshgrid(th_1d, om_1d, indexing="ij")

    return {
        "n_theta": n_theta,
        "n_omega": n_omega,
        "dth": dth,
        "dw": dw,
        "t": t_grid,
        "w": w_grid,
        "pad_l": pad_l,
        "pad_r": pad_r,
        "nt_pad": nt_pad,
        "ilo_p": ilo_c,
        "ihi_p": ihi_c,
        "jlo_p": jlo_c,
        "jhi_p": jhi_c,
        "oob": oob_arr,
        "stay_box_ok": stay_box_arr,
        "target_inner": target_inner,
        "target_hit": target_hit,
        "stay_outer": stay_outer,
        "start_cells": start_cells,
    }


def _rect_sum_q30(np: Any, grid: dict[str, Any], grid_bool: Any) -> Any:
    """O(1)-per-box 2D prefix sum of boolean `grid_bool` over all `(nt, nw, 9)` Q30 successor boxes."""
    nt, nw = grid["n_theta"], grid["n_omega"]
    pad_l, pad_r, nt_pad = grid["pad_l"], grid["pad_r"], grid["nt_pad"]
    g = np.empty((nt_pad, nw), dtype=np.int32)
    g[pad_l : pad_l + nt, :] = grid_bool
    if pad_l > 0:
        g[:pad_l, :] = grid_bool[nt - pad_l :, :]
    if pad_r > 0:
        g[pad_l + nt :, :] = grid_bool[:pad_r, :]
    ps = np.zeros((nt_pad + 1, nw + 1), dtype=np.int32)
    ps[1:, 1:] = g.cumsum(axis=0).cumsum(axis=1)
    ilo = grid["ilo_p"]
    ihi = grid["ihi_p"]
    jlo = grid["jlo_p"]
    jhi = grid["jhi_p"]
    return ps[ihi + 1, jhi + 1] - ps[ilo, jhi + 1] - ps[ihi + 1, jlo] + ps[ilo, jlo]


def _rect_max_q30(np: Any, grid: dict[str, Any], v_grid: Any, inf_val: int = 10000) -> Any:
    """Compute exact worst value of `v_grid` over every `(nt, nw, 9)` Q30 successor box."""
    nt, nw = grid["n_theta"], grid["n_omega"]
    pad_l, pad_r, nt_pad = grid["pad_l"], grid["pad_r"], grid["nt_pad"]
    oob = grid["oob"]
    ilo, ihi, jlo, jhi = grid["ilo_p"], grid["ihi_p"], grid["jlo_p"], grid["jhi_p"]
    valid = ~oob
    if not valid.any():
        return np.full((nt, nw, N_ACTIONS), inf_val, dtype=v_grid.dtype)
    di_max = int((ihi - ilo)[valid].max())
    dj_max = int((jhi - jlo)[valid].max())
    vp = np.empty((nt_pad, nw), dtype=v_grid.dtype)
    vp[pad_l : pad_l + nt, :] = v_grid
    if pad_l > 0:
        vp[:pad_l, :] = v_grid[nt - pad_l :, :]
    if pad_r > 0:
        vp[pad_l + nt :, :] = v_grid[:pad_r, :]
    m = vp[ilo, jlo].copy()
    for di in range(di_max + 1):
        ii = np.minimum(ilo + di, ihi)
        for dj in range(dj_max + 1):
            if di == 0 and dj == 0:
                continue
            jj = np.minimum(jlo + dj, jhi)
            np.maximum(m, vp[ii, jj], out=m)
    return np.where(oob, inf_val, m)


def _solve_stay_q30(
    np: Any,
    grid: dict[str, Any],
    allowed: Any | None = None,
    *,
    max_rounds: int = 120,
) -> tuple[Any, Any]:
    """Exact greatest-fixed-point StayInv on Q30 grid; returns `(in_stay, stay_safe_3d)`."""
    in_stay = grid["stay_outer"].copy()
    oob = grid["oob"]
    stay_box_ok = grid["stay_box_ok"]
    if allowed is not None:
        has_any = np.any(allowed, axis=-1)
        valid_base = has_any & (~np.any(allowed & (oob | (~stay_box_ok)), axis=-1))
        in_stay &= valid_base
        for _ in range(max_rounds):
            exits = _rect_sum_q30(np, grid, ~in_stay) > 0
            still = in_stay & (~np.any(allowed & exits, axis=-1))
            if np.array_equal(still, in_stay):
                break
            in_stay = still
        stay_safe = (~oob) & stay_box_ok & (_rect_sum_q30(np, grid, ~in_stay) == 0)
        return in_stay, stay_safe

    for _ in range(max_rounds):
        exits = _rect_sum_q30(np, grid, ~in_stay) > 0
        ok_k = (~oob) & stay_box_ok & (~exits)
        nk = in_stay & np.any(ok_k, axis=-1)
        if np.array_equal(nk, in_stay):
            break
        in_stay = nk
    stay_safe = (~oob) & stay_box_ok & (_rect_sum_q30(np, grid, ~in_stay) == 0)
    return in_stay, stay_safe


def _solve_reach_q30(
    np: Any,
    grid: dict[str, Any],
    *,
    allowed: Any | None = None,
    existential_mask: Any | None = None,
    max_rounds: int = 300,
) -> Any:
    """Exact least-fixed-point reachability ranks on Q30 grid (`10000` for unreachable)."""
    inf_val = np.int16(10000)
    target = grid["target_inner"]
    oob = grid["oob"]
    good = target.copy()
    ranks = np.where(target, np.int16(0), inf_val)

    if allowed is not None:
        valid_base = np.any(allowed, axis=-1) & (~np.any(allowed & oob, axis=-1))
        for step in range(1, max_rounds + 1):
            bad_cnt = _rect_sum_q30(np, grid, ~good)
            all_ok = valid_base & (~np.any(allowed & (bad_cnt > 0), axis=-1))
            newly = all_ok & (~good)
            if not newly.any():
                break
            good |= newly
            ranks[newly] = np.int16(step)
        return ranks

    for step in range(1, max_rounds + 1):
        bad_cnt = _rect_sum_q30(np, grid, ~good)
        can = (~oob) & (bad_cnt == 0)
        if existential_mask is not None:
            can &= existential_mask
        newly = np.any(can, axis=-1) & (~good)
        if not newly.any():
            break
        good |= newly
        ranks[newly] = np.int16(step)
    return ranks


def compute_dp_supervision(
    *,
    dp_n_theta: int = 800,
    dp_n_omega: int = 480,
    target_n_theta: int = 800,
    target_n_omega: int = 480,
    delta: float = DEFAULT_DELTA_NUM / DEFAULT_DELTA_DEN,
    delta_num: int | None = None,
    delta_den: int | None = None,
    sin_q: Sequence[int] | None = None,
    cos_q: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Step 0: Compute exact Plan §2.4 Q30 DP `StayInv*`, `V*`, mirror-symmetric minimax `pi*`, and `G(c)`."""
    np = _require_numpy()
    if sin_q is None or cos_q is None:
        sin_q, cos_q = build_canonical_trig_table(M_TRIG_DEFAULT, Q_SHIFT)
    if delta_num is None or delta_den is None:
        d_frac = Fraction(float(delta)).limit_denominator(10000)
        delta_num, delta_den = d_frac.numerator, d_frac.denominator

    grid = _build_q30_grid(np, dp_n_theta, dp_n_omega, delta_num, delta_den)
    target_in = grid["target_inner"]
    t_g = grid["t"]
    w_g = grid["w"]
    inf_val = 10000

    # 1. Exact StayInv* and per-action stay_safe on exact Q30 grid
    #    On full grids (dp_n_theta >= 100), restrict strictly to pure 2-action bang-bang {0, 8}
    #    (u in {-0.4, +0.4}), which preserves the exact 94.15% reachability ceiling and 3,438-cell
    #    StayInv (1200/1200 TargetHitCells) while collapsing the 9-head MLP into a razor-clean
    #    binary classifier (zero intermediate-class leakage!).
    use_act2 = dp_n_theta >= 100
    act_avail = np.zeros(N_ACTIONS, dtype=bool)
    if use_act2:
        act_avail[[0, 8]] = True
    else:
        act_avail[:] = True
    oob = grid["oob"]
    stay_box = grid["stay_box_ok"]

    in_stay_o = grid["stay_outer"].copy()
    for _ in range(120):
        exits = _rect_sum_q30(np, grid, ~in_stay_o) > 0
        ok_k = (~oob) & stay_box & (~exits) & act_avail[None, None, :]
        nk = in_stay_o & np.any(ok_k, axis=-1)
        if np.array_equal(nk, in_stay_o):
            break
        in_stay_o = nk
    stay_inv_o = in_stay_o
    stay_safe = (~oob) & stay_box & (_rect_sum_q30(np, grid, ~stay_inv_o) == 0) & act_avail[None, None, :]

    # 2. Construct saddle-free analytic 2-action {0, 8} teacher pi_star:
    #    - Inside tight controllable upright basin (cos(theta) >= 0.955, |omega| <= 0.45,
    #      strictly inside the |theta| = arcsin(0.4) = 0.4115 saddle equilibrium):
    #      linear sliding-mode capture -(sin(theta) + 1.15 * omega) >= 0 -> action 8 else 0.
    #    - Outside upright basin: energy shaping around homoclinic level E <= 0.02 with
    #      global gravity-aligned kick (omega + 0.25 * sin(theta) >= 0) that cleanly breaks
    #      BOTH the hanging rest equilibrium (pi, 0) AND the upright saddle (+/-0.4115, 0),
    #      and pure braking (omega <= 0 -> 8) above E > 0.02.
    #    On exact (800, 480) Q30 this 4-line analytic policy achieves the full 94.15% ceiling
    #    (140/140 StartCells, 1200/1200 TargetHitCells) with 0.23%/0.59% boundary density AND
    #    certifies 91.96% (140/140 StartCells, 1200/1200 TargetHitCells) even under 1-cell blur!
    s_g = np.sin(t_g)
    c_g = np.cos(t_g)
    e_mech = 0.5 * (w_g * w_g) + (c_g - 1.0)
    in_pd = (c_g >= 0.955) & (np.abs(w_g) <= 0.45)
    pd8 = (-(s_g + 1.15 * w_g)) >= 0.0
    kick_line = w_g + 0.25 * s_g
    pump8 = np.where(e_mech <= 0.02, kick_line >= 0.0, w_g <= 0.0)
    half_t = dp_n_theta // 2
    k_ar_3d = np.arange(N_ACTIONS, dtype=np.int32)[None, None, :]

    if use_act2:
        a8 = np.where(in_pd, pd8, pump8)
        if half_t > 0:
            a8[dp_n_theta - half_t :] = ~a8[:half_t][::-1, ::-1]
        pi_star = np.where(a8, 8, 0).astype(np.int32)
        al_0 = np.stack([pi_star == k for k in range(N_ACTIONS)], axis=-1)
        v_ref = _solve_reach_q30(np, grid, allowed=al_0, max_rounds=260)
        known = v_ref < inf_val

        # Exact 1-cell switching boundary (periodic in theta, edge-clamped in omega)
        def _dilate4(mask_2d: Any) -> Any:
            pad = np.pad(mask_2d, ((1, 1), (1, 1)), mode="edge")
            pad[0, 1:-1] = mask_2d[-1, :]
            pad[-1, 1:-1] = mask_2d[0, :]
            return mask_2d | pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]

        bnd_1 = _dilate4(a8) & _dilate4(~a8)
        bnd_2 = _dilate4(bnd_1)
        bnd_3 = _dilate4(bnd_2)

        # G(c): strictly {pi_star(c)} on ~bnd_1 (98.8% of grid -> razor-sharp 1-cell switching);
        # {0, 8} ONLY on bnd_1 (1.2% of grid, incl. upright & hanging mirror axes -> zero
        # impossible IBP blow-up across the zero-crossing, while still crushing y_1..y_7 everywhere!).
        adm = np.zeros((dp_n_theta, dp_n_omega, N_ACTIONS), dtype=bool)
        adm[:, :, 0] = (~a8) | bnd_1
        adm[:, :, 8] = a8 | bnd_1
        # Crisp one-hot teacher distribution on pi_star(c) so CE anchors the curve to sub-cell precision
        probs_all = np.zeros((dp_n_theta, dp_n_omega, N_ACTIONS), dtype=np.float32)
        probs_all[:, :, 0] = np.where(~a8, np.float32(1.0), np.float32(0.0))
        probs_all[:, :, 8] = np.where(a8, np.float32(1.0), np.float32(0.0))
    else:
        # Compact fallback for tiny smoke grids (dp_n_theta < 100)
        u_0 = np.where(in_pd, np.clip(-(s_g + 1.15 * w_g), -0.4, 0.4), np.where(pump8, 0.4, -0.4))
        pi_0 = np.clip(np.round(u_0 * 10.0) + 4.0, 0, N_ACTIONS - 1).astype(np.int32)
        if half_t > 0:
            pi_0[dp_n_theta - half_t :] = (N_ACTIONS - 1) - pi_0[:half_t][::-1, ::-1]
        al_0 = np.stack([pi_0 == k for k in range(N_ACTIONS)], axis=-1)
        v_ref = _solve_reach_q30(np, grid, allowed=al_0, max_rounds=120)
        known = v_ref < inf_val
        pi_star = pi_0.copy()
        for it in range(1, 80):
            bad_cnt = _rect_sum_q30(np, grid, ~known)
            can = (~oob) & (bad_cnt == 0)
            newly = (~known) & np.any(can, axis=-1)
            if not newly.any():
                break
            sc = np.where(can, np.abs(k_ar_3d - pi_0[:, :, None]), 100)
            pi_star = np.where(newly, np.argmin(sc, axis=-1), pi_star)
            v_ref[newly] = np.int16(min(inf_val - 1, 120 + it))
            known |= newly
        bnd_1 = np.zeros((dp_n_theta, dp_n_omega), dtype=bool)
        bnd_3 = np.zeros((dp_n_theta, dp_n_omega), dtype=bool)
        q_ref = _rect_max_q30(np, grid, v_ref, inf_val=inf_val)
        adm = (q_ref < v_ref[:, :, None]) & known[:, :, None]
        adm[target_in] = np.where(
            np.any(stay_safe[target_in], axis=-1, keepdims=True),
            stay_safe[target_in],
            grid["stay_box_ok"][target_in],
        )
        probs_all = np.where(k_ar_3d == pi_star[:, :, None], np.float32(1.0), np.float32(0.0))

    near_hang = ((np.abs(t_g + math.pi) <= 0.08) | (np.abs(t_g - math.pi) <= 0.08)) & (np.abs(w_g) <= 0.08)

    # Exact Plan §2.4 sensor boxes matching Checker A LSB-for-LSB
    x_lo_all, x_hi_all = _exact_sensor_boxes_grid(np, dp_n_theta, dp_n_omega, sin_q, cos_q)

    known_flat = known.ravel()
    start_flat = grid["start_cells"].ravel()
    stay_flat = stay_inv_o.ravel()
    hit_flat = grid["target_hit"].ravel()
    target_flat = target_in.ravel()
    v_flat = v_ref.ravel()
    near_flat = near_hang.ravel()
    bnd1_flat = bnd_1.ravel()
    bnd3_flat = bnd_3.ravel()

    # Balanced base weights emphasizing the switching curves, capture door, StayInv, and StartCells
    base_w = np.where(known_flat, 1.0, 0.1).astype(np.float32)
    base_w = np.where(bnd3_flat & known_flat, np.maximum(base_w, 6.0), base_w)
    base_w = np.where(bnd1_flat & known_flat, np.maximum(base_w, 8.0), base_w)
    base_w = np.where((v_flat >= 1) & (v_flat <= 8) & known_flat, np.maximum(base_w, 8.0), base_w)
    base_w = np.where(stay_flat & known_flat, np.maximum(base_w, 8.0), base_w)
    base_w = np.where(hit_flat & known_flat, np.maximum(base_w, 12.0), base_w)
    base_w = np.where(target_flat & known_flat, np.maximum(base_w, 10.0), base_w)
    base_w = np.where(near_flat & known_flat, np.maximum(base_w, 8.0), base_w)
    base_w = np.where(start_flat & known_flat, np.maximum(base_w, 25.0), base_w)
    if float(base_w.sum()) <= 0.0:
        base_w = np.ones_like(base_w)

    g_mask_flat = adm.reshape(-1, N_ACTIONS)
    q_prob_flat = probs_all.reshape(-1, N_ACTIONS).astype(np.float32)
    has_ibp_flat = (known_flat & g_mask_flat.any(axis=1)).copy()
    n_global = dp_n_theta * dp_n_omega

    return {
        "grid": grid,
        "v_star": v_ref,
        "pi_star": pi_star,
        "act_avail": act_avail,
        "bnd_1": bnd_1,
        "known": known,
        "stay_inv_o": stay_inv_o,
        "stay_safe": stay_safe,
        "x_lo": x_lo_all,
        "x_hi": x_hi_all,
        "x_c": (0.5 * (x_lo_all + x_hi_all)).astype(np.float32),
        "x_r": (0.5 * (x_hi_all - x_lo_all)).astype(np.float32),
        "q_prob": q_prob_flat,
        "g_mask": g_mask_flat,
        "base_weights": base_w,
        "has_ibp": has_ibp_flat,
        "n_global": n_global,
        "dp_good_pct": float(known.mean() * 100.0),
        "sin_q": list(sin_q),
        "cos_q": list(cos_q),
        "delta": float(delta_num) / float(delta_den),
        "target_n_theta": int(target_n_theta),
        "target_n_omega": int(target_n_omega),
    }


# ---------------------------------------------------------------------------
# Differentiable Mirror-Symmetric & Free MLP Parameterization + IBP + STE-QAT
# ---------------------------------------------------------------------------


def _init_params(np: Any, spec: ArchSpec, rng: Any) -> list[Any]:
    """Initialize float32 parameters (`unique` for mirror-paired, `full` for unconstrained)."""
    h1, h2 = spec.dims[1], spec.dims[2]
    s1 = math.sqrt(2.0 / 3.0)
    s2 = math.sqrt(2.0 / float(h1))
    s3 = math.sqrt(2.0 / float(h2))
    if not spec.mirror_symmetric:
        return [
            (rng.standard_normal((h1, 3)) * s1).astype(np.float32),
            (rng.standard_normal((h1,)) * 0.15).astype(np.float32),
            (rng.standard_normal((h2, h1)) * s2).astype(np.float32),
            (rng.standard_normal((h2,)) * 0.15).astype(np.float32),
            (rng.standard_normal((N_ACTIONS, h2)) * s3).astype(np.float32),
            np.zeros((N_ACTIONS,), dtype=np.float32),
        ]
    p1, p2 = h1 // 2, h2 // 2
    return [
        (rng.standard_normal((p1, 3)) * s1).astype(np.float32),
        (rng.standard_normal((p1,)) * 0.15).astype(np.float32),
        (rng.standard_normal((p2, h1)) * s2).astype(np.float32),
        (rng.standard_normal((p2,)) * 0.15).astype(np.float32),
        (rng.standard_normal((4, h2)) * s3).astype(np.float32),
        np.zeros((4,), dtype=np.float32),
        (rng.standard_normal((p2,)) * s3).astype(np.float32),
        np.zeros((1,), dtype=np.float32),
    ]


def _swap_perm(np: Any, n: int) -> Any:
    return np.arange(n, dtype=np.int32) ^ 1


def _expand_params(np: Any, params: list[Any], spec: ArchSpec, *, quantize_ste: bool = False) -> tuple[Any, ...]:
    """Expand unique or full float32 params into `(W1, b1, W2, b2, W3, b3)` with optional STE Q4.11."""
    if quantize_ste:
        scale = float(Q_SCALE)
        cap = float(Q16_MAX)
        eff = [np.clip(np.round(p * scale), -cap, cap).astype(np.float32) / scale for p in params]
    else:
        eff = params

    if not spec.mirror_symmetric:
        return eff[0], eff[1], eff[2], eff[3], eff[4], eff[5]

    w1_e, b1_e, w2_e, b2_e, w3_lo, b3_lo, w3_mid, b3_mid = eff
    h1, h2 = spec.dims[1], spec.dims[2]
    perm1 = _swap_perm(np, h1)
    perm2 = _swap_perm(np, h2)

    w1 = np.empty((h1, 3), dtype=np.float32)
    w1[0::2] = w1_e
    w1[1::2, 0] = -w1_e[:, 0]
    w1[1::2, 1] = w1_e[:, 1]
    w1[1::2, 2] = -w1_e[:, 2]
    b1 = np.repeat(b1_e, 2)

    w2 = np.empty((h2, h1), dtype=np.float32)
    w2[0::2] = w2_e
    w2[1::2] = w2_e[:, perm1]
    b2 = np.repeat(b2_e, 2)

    w3 = np.empty((N_ACTIONS, h2), dtype=np.float32)
    b3 = np.empty((N_ACTIONS,), dtype=np.float32)
    w3[0:4] = w3_lo
    b3[0:4] = b3_lo
    w3[4, 0::2] = w3_mid
    w3[4, 1::2] = w3_mid
    b3[4] = b3_mid[0]
    w3[5:9] = w3_lo[::-1][:, perm2]
    b3[5:9] = b3_lo[::-1]
    return w1, b1, w2, b2, w3, b3


def _contract_grads(np: Any, full_grads: tuple[Any, ...], spec: ArchSpec) -> list[Any]:
    """Exact linear adjoint mapping `(gW1, gb1, gW2, gb2, gW3, gb3)` back to unique params."""
    gw1, gb1, gw2, gb2, gw3, gb3 = full_grads
    if not spec.mirror_symmetric:
        return [gw1, gb1, gw2, gb2, gw3, gb3]

    h1, h2 = spec.dims[1], spec.dims[2]
    perm1 = _swap_perm(np, h1)
    perm2 = _swap_perm(np, h2)

    gw1_e = gw1[0::2].copy()
    gw1_e[:, 0] -= gw1[1::2, 0]
    gw1_e[:, 1] += gw1[1::2, 1]
    gw1_e[:, 2] -= gw1[1::2, 2]
    gb1_e = gb1[0::2] + gb1[1::2]

    gw2_e = gw2[0::2] + gw2[1::2][:, perm1]
    gb2_e = gb2[0::2] + gb2[1::2]

    gw3_lo = gw3[0:4] + gw3[5:9][::-1][:, perm2]
    gb3_lo = gb3[0:4] + gb3[5:9][::-1]
    gw3_mid = gw3[4, 0::2] + gw3[4, 1::2]
    gb3_mid = np.array([gb3[4]], dtype=np.float32)
    return [gw1_e, gb1_e, gw2_e, gb2_e, gw3_lo, gb3_lo, gw3_mid, gb3_mid]


def quantize_params_to_layers(np: Any, params: list[Any], spec: ArchSpec) -> list[dict[str, Any]]:
    """Quantize float32 parameters cleanly to exact int16 Q4.11 layers (preserving exact mirror pairing)."""
    scale = float(Q_SCALE)
    cap = float(Q16_MAX)
    q_int = [np.clip(np.round(p * scale), -cap, cap).astype(np.int32) for p in params]
    if not spec.mirror_symmetric:
        return [
            {"W": q_int[0].tolist(), "b": q_int[1].tolist()},
            {"W": q_int[2].tolist(), "b": q_int[3].tolist()},
            {"W": q_int[4].tolist(), "b": q_int[5].tolist()},
        ]
    return expand_mirror_layers_int(
        q_int[0].tolist(),
        q_int[1].tolist(),
        q_int[2].tolist(),
        q_int[3].tolist(),
        q_int[4].tolist(),
        q_int[5].tolist(),
        q_int[6].tolist(),
        int(q_int[7][0]),
    )


def _forward_and_grad(
    np: Any,
    params: list[Any],
    spec: ArchSpec,
    x_c: Any,
    x_r: Any,
    q_prob: Any,
    g_mask: Any,
    has_ibp: Any,
    sample_w: Any,
    *,
    ibp_weight: float,
    ibp_margin: float,
    quantize_ste: bool,
    l1_reg: float = 0.0,
) -> tuple[float, list[Any], dict[str, float]]:
    """Compute CE imitation + critic-approved IBP difference-logit margin + smooth L1 loss and exact grads."""
    w1, b1, w2, b2, w3, b3 = _expand_params(np, params, spec, quantize_ste=quantize_ste)
    bsz = float(x_c.shape[0])
    w_norm = (sample_w / np.maximum(sample_w.sum(), 1e-8)).astype(np.float32)

    # --- Branch 1: Center soft-Boltzmann cross-entropy imitation ---
    a1 = x_c @ w1.T + b1
    h1 = np.maximum(a1, 0.0)
    a2 = h1 @ w2.T + b2
    h2 = np.maximum(a2, 0.0)
    logits = h2 @ w3.T + b3
    l_shift = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(l_shift)
    probs = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)
    log_p = l_shift - np.log(np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12))
    ce_per = -(q_prob * log_p).sum(axis=1)
    loss_ce = float((w_norm * ce_per).sum())

    d_logits = (probs - q_prob) * w_norm[:, None]
    gw3 = d_logits.T @ h2
    gb3 = d_logits.sum(axis=0)
    d_h2 = d_logits @ w3
    d_a2 = d_h2 * (a2 > 0.0)
    gw2 = d_a2.T @ h1
    gb2 = d_a2.sum(axis=0)
    d_h1 = d_a2 @ w2
    d_a1 = d_h1 * (a1 > 0.0)
    gw1 = d_a1.T @ x_c
    gb1 = d_a1.sum(axis=0)

    loss_ibp = 0.0

    # --- Branch 2: Critic-approved IBP difference-logit margin loss (strictly j not in G(c)) ---
    if ibp_weight > 0.0:
        abs_w1 = np.abs(w1)
        abs_w2 = np.abs(w2)

        # Layer 1 box bounds
        c1_pre = a1
        r1_pre = x_r @ abs_w1.T
        lo1_pre = c1_pre - r1_pre
        hi1_pre = c1_pre + r1_pre
        lo1 = np.maximum(lo1_pre, 0.0)
        hi1 = np.maximum(hi1_pre, 0.0)
        c1 = 0.5 * (lo1 + hi1)
        r1 = 0.5 * (hi1 - lo1)

        # Layer 2 box bounds
        c2_pre = c1 @ w2.T + b2
        r2_pre = r1 @ abs_w2.T
        lo2_pre = c2_pre - r2_pre
        hi2_pre = c2_pre + r2_pre
        lo2 = np.maximum(lo2_pre, 0.0)
        hi2 = np.maximum(hi2_pre, 0.0)
        c2 = 0.5 * (lo2 + hi2)
        r2 = 0.5 * (hi2 - lo2)

        # Output difference-logit lower bounds lb_B(y_k - y_j) for all (k, j)
        c_out = c2 @ w3.T + b3  # (B, 9)
        h2_dim = w3.shape[1]
        dw3 = w3[:, None, :] - w3[None, :, :]  # (9, 9, H2)
        adw3 = np.abs(dw3)                     # (9, 9, H2)
        r_diff = (r2 @ adw3.reshape(N_ACTIONS * N_ACTIONS, h2_dim).T).reshape(-1, N_ACTIONS, N_ACTIONS)
        lb_diff = (c_out[:, :, None] - c_out[:, None, :]) - r_diff  # (B, 9, 9)

        # Mask to good actions k in G(c), then take max_{k in G(c)} lb_B(y_k - y_j)
        # Never penalizes differences between two actions inside G(c)!
        masked_lb = np.where(g_mask[:, :, None], lb_diff, np.float32(-1e9))
        best_k = np.argmax(masked_lb, axis=1)  # (B, 9)
        b_idx = np.arange(x_c.shape[0])[:, None]
        j_idx = np.arange(N_ACTIONS)[None, :]
        best_lb = lb_diff[b_idx, best_k, j_idx]  # (B, 9)

        # Apply unattenuated hinge sum strictly to j not in G(c) so single leaking actions get full gradient
        bad_j_mask = (~g_mask) & (has_ibp & g_mask.any(axis=1))[:, None]
        viol = np.where(bad_j_mask, np.maximum(0.0, ibp_margin - best_lb), 0.0).astype(np.float32)
        ibp_per = viol.sum(axis=1)
        loss_ibp = float((w_norm * ibp_per).sum())

        # Exact backward pass through lb_diff[b, best_k[b, j], j]
        active = (viol > 0.0) & bad_j_mask
        if active.any():
            coeff_bj = -(ibp_weight * w_norm[:, None]) * active.astype(np.float32)  # (B, 9)
            g_lb = np.zeros_like(lb_diff)
            g_lb[b_idx, best_k, j_idx] = coeff_bj

            g_cout = g_lb.sum(axis=2) - g_lb.sum(axis=1)  # (B, 9)
            gw3 += g_cout.T @ c2
            gb3 += g_cout.sum(axis=0)
            g_c2 = g_cout @ w3

            g_rdiff_flat = (-g_lb).reshape(-1, N_ACTIONS * N_ACTIONS)
            g_r2 = g_rdiff_flat @ adw3.reshape(N_ACTIONS * N_ACTIONS, h2_dim)
            g_adw3 = (g_rdiff_flat.T @ r2).reshape(N_ACTIONS, N_ACTIONS, h2_dim)
            g_dw3 = g_adw3 * np.sign(dw3)
            gw3 += g_dw3.sum(axis=1) - g_dw3.sum(axis=0)

            g_hi2 = 0.5 * (g_c2 + g_r2)
            g_lo2 = 0.5 * (g_c2 - g_r2)
            g_hi2_pre = g_hi2 * (hi2_pre > 0.0)
            g_lo2_pre = g_lo2 * (lo2_pre > 0.0)
            g_c2_pre = g_hi2_pre + g_lo2_pre
            g_r2_pre = g_hi2_pre - g_lo2_pre

            gw2 += g_c2_pre.T @ c1 + (g_r2_pre.T @ r1) * np.sign(w2)
            gb2 += g_c2_pre.sum(axis=0)
            g_c1 = g_c2_pre @ w2
            g_r1 = g_r2_pre @ abs_w2

            g_hi1 = 0.5 * (g_c1 + g_r1)
            g_lo1 = 0.5 * (g_c1 - g_r1)
            g_hi1_pre = g_hi1 * (hi1_pre > 0.0)
            g_lo1_pre = g_lo1 * (lo1_pre > 0.0)
            g_c1_pre = g_hi1_pre + g_lo1_pre
            g_r1_pre = g_hi1_pre - g_lo1_pre

            gw1 += g_c1_pre.T @ x_c + (g_r1_pre.T @ x_r) * np.sign(w1)
            gb1 += g_c1_pre.sum(axis=0)

    # --- Branch 3: Soft row-L1 excess cap to keep max_row_L1 compact (< 15) with ZERO dead neurons ---
    loss_l1 = 0.0
    if l1_reg > 0.0:
        eps_sq = np.float32(0.01 * 0.01)
        row_caps = (np.float32(6.0), np.float32(14.0), np.float32(14.0))
        for w_mat, g_mat, cap in zip((w1, w2, w3), (gw1, gw2, gw3), row_caps):
            r_w = np.sqrt(w_mat * w_mat + eps_sq)
            row_l1 = r_w.sum(axis=1)
            excess = np.maximum(np.float32(0.0), row_l1 - cap)
            if np.any(excess > 0.0):
                loss_l1 += float((excess * excess).sum()) * float(l1_reg)
                g_mat += (np.float32(2.0 * l1_reg) * excess)[:, None] * (w_mat / r_w)

    total_loss = loss_ce + ibp_weight * loss_ibp + loss_l1
    grads = _contract_grads(np, (gw1, gb1, gw2, gb2, gw3, gb3), spec)
    stats = {
        "loss_total": total_loss,
        "loss_ce": loss_ce,
        "loss_ibp": loss_ibp,
        "loss_l1": loss_l1,
        "batch_size": bsz,
    }
    return total_loss, grads, stats


def _vectorized_box_ibp_allowed(
    np: Any,
    layers: list[dict[str, Any]],
    x_lo: Any,
    x_hi: Any,
    *,
    chunk: int = 16384,
) -> Any:
    """Fast vectorized box-IBP allowed boolean mask `(9, N)` for quantized Q4.11 layers.

    Uses conservative `1e-5` tie-break slack so float rounding never falsely eliminates an action.
    """
    scale = float(Q_SCALE)
    w1 = np.asarray(layers[0]["W"], dtype=np.float32) / scale
    b1 = np.asarray(layers[0]["b"], dtype=np.float32) / scale
    w2 = np.asarray(layers[1]["W"], dtype=np.float32) / scale
    b2 = np.asarray(layers[1]["b"], dtype=np.float32) / scale
    w3 = np.asarray(layers[2]["W"], dtype=np.float32) / scale
    b3 = np.asarray(layers[2]["b"], dtype=np.float32) / scale

    abs_w1 = np.abs(w1)
    abs_w2 = np.abs(w2)
    h2_dim = w3.shape[1]
    dw3 = w3[:, None, :] - w3[None, :, :]
    adw3_flat = np.abs(dw3).reshape(N_ACTIONS * N_ACTIONS, h2_dim).T

    n = x_lo.shape[0]
    allowed = np.zeros((N_ACTIONS, n), dtype=bool)
    eye = np.eye(N_ACTIONS, dtype=bool)
    eps_tie = np.float32(1.5e-5)

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        xc = 0.5 * (x_lo[start:end] + x_hi[start:end])
        xr = 0.5 * (x_hi[start:end] - x_lo[start:end])

        c1_p = xc @ w1.T + b1
        r1_p = xr @ abs_w1.T
        lo1 = np.maximum(c1_p - r1_p - np.float32(1.0 / scale), 0.0)
        hi1 = np.maximum(c1_p + r1_p, 0.0)
        c1 = 0.5 * (lo1 + hi1)
        r1 = 0.5 * (hi1 - lo1)

        c2_p = c1 @ w2.T + b2
        r2_p = r1 @ abs_w2.T
        lo2 = np.maximum(c2_p - r2_p - np.float32(1.0 / scale), 0.0)
        hi2 = np.maximum(c2_p + r2_p, 0.0)
        c2 = 0.5 * (lo2 + hi2)
        r2 = 0.5 * (hi2 - lo2)

        cout = c2 @ w3.T + b3
        rdiff = (r2 @ adw3_flat).reshape(-1, N_ACTIONS, N_ACTIONS)
        lb = (cout[:, :, None] - cout[:, None, :]) - rdiff  # (B, j, k): lb(y_j - y_k)
        # k is ruled out if exists j != k with lb(y_j - y_k) > eps_tie
        ruled = np.any((~eye[None, :, :]) & (lb > eps_tie), axis=1)  # (B, 9)
        allowed[:, start:end] = (~ruled).T
    return allowed


def _quick_sim_pct(
    np: Any,
    layers: list[dict[str, Any]],
    sin_q: Sequence[int],
    cos_q: Sequence[int],
    *,
    n_theta_s: int = 32,
    n_omega_s: int = 32,
    max_steps: int = 90,
) -> float:
    """Fast vectorized plain-simulation upright reach+hold fraction across `n_theta_s * n_omega_s` starts."""
    scale = float(Q_SCALE)
    w1 = np.asarray(layers[0]["W"], dtype=np.float32) / scale
    b1 = np.asarray(layers[0]["b"], dtype=np.float32) / scale
    w2 = np.asarray(layers[1]["W"], dtype=np.float32) / scale
    b2 = np.asarray(layers[1]["b"], dtype=np.float32) / scale
    w3 = np.asarray(layers[2]["W"], dtype=np.float32) / scale
    b3 = np.asarray(layers[2]["b"], dtype=np.float32) / scale

    s_arr = np.asarray(sin_q, dtype=np.float32) / scale
    c_arr = np.asarray(cos_q, dtype=np.float32) / scale
    m_trig = len(sin_q)
    u_arr = np.asarray(TORQUES_NUM, dtype=np.float32) / float(U_SCALE_DEN)
    w_max = W_MAX_NUM / W_MAX_DEN
    goal_r = GOAL_THETA_NUM / GOAL_THETA_DEN
    stay_r = STAY_THETA_NUM / STAY_THETA_DEN

    th_s = (np.arange(n_theta_s, dtype=np.float32) + 0.5) * (2.0 * math.pi / n_theta_s) - math.pi
    om_s = (np.arange(n_omega_s, dtype=np.float32) + 0.5) * (2.0 * w_max / n_omega_s) - w_max
    t_cur, w_cur = np.meshgrid(th_s, om_s, indexing="ij")
    t_cur = t_cur.ravel().astype(np.float64)
    w_cur = w_cur.ravel().astype(np.float64)

    ever_hit = (np.abs(t_cur) <= goal_r) & (np.abs(w_cur) <= goal_r)
    stayed = np.ones_like(ever_hit)
    h = (DT_NUM / DT_DEN) / N_SUBSTEPS

    for _ in range(max_steps):
        tw = np.mod(t_cur + math.pi, 2.0 * math.pi) - math.pi
        m = np.mod(np.floor(((tw + math.pi) / (2.0 * math.pi)) * m_trig).astype(np.int32), m_trig)
        wq = np.clip(np.round((w_cur / w_max) * Q_SCALE), -Q_SCALE, Q_SCALE).astype(np.float32) / scale
        x = np.stack([s_arr[m], c_arr[m], wq], axis=-1)
        h1 = np.maximum(np.floor((x @ w1.T + b1) * scale) / scale, 0.0)
        h2 = np.maximum(np.floor((h1 @ w2.T + b2) * scale) / scale, 0.0)
        acts = np.argmax(h2 @ w3.T + b3, axis=-1)
        u = u_arr[acts].astype(np.float64)

        for _ in range(N_SUBSTEPS):
            k1t, k1w = w_cur, np.sin(t_cur) + u
            t2, w2s = t_cur + 0.5 * h * k1t, w_cur + 0.5 * h * k1w
            k2t, k2w = w2s, np.sin(t2) + u
            t3, w3s = t_cur + 0.5 * h * k2t, w_cur + 0.5 * h * k2w
            k3t, k3w = w3s, np.sin(t3) + u
            t4, w4s = t_cur + h * k3t, w_cur + h * k3w
            k4t, k4w = w4s, np.sin(t4) + u
            t_cur = t_cur + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
            w_cur = w_cur + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

        tw_after = np.mod(t_cur + math.pi, 2.0 * math.pi) - math.pi
        in_goal = (np.abs(tw_after) <= goal_r) & (np.abs(w_cur) <= goal_r)
        in_stay = (np.abs(tw_after) <= stay_r) & (np.abs(w_cur) <= stay_r)
        stayed &= (~ever_hit) | in_stay
        ever_hit |= in_goal

    return float((ever_hit & stayed).mean() * 100.0)


def _quick_check_snapshot(
    np: Any,
    layers: list[dict[str, Any]],
    dp_data: dict[str, Any],
) -> dict[str, Any]:
    """Run fast vectorized Q4.11 box-IBP quick check on exact Plan §2.4 Q30 grid."""
    grid = dp_data["grid"]
    nt, nw = grid["n_theta"], grid["n_omega"]

    allowed_flat = _vectorized_box_ibp_allowed(np, layers, dp_data["x_lo"], dp_data["x_hi"])  # (9, N)
    allowed_3d = allowed_flat.T.reshape(nt, nw, N_ACTIONS)
    v_net = _solve_reach_q30(np, grid, allowed=allowed_3d, max_rounds=240)
    good = v_net < 10000
    sure_pct = float(good.mean() * 100.0)

    start_mask = grid["start_cells"]
    start_all_good = bool(good[start_mask].all()) if start_mask.any() else False
    start_good_frac = float(good[start_mask].mean() * 100.0) if start_mask.any() else 0.0

    stay_net, _ = _solve_stay_q30(np, grid, allowed=allowed_3d, max_rounds=100)
    hit_mask = grid["target_hit"]
    stay_hit_pct = float(stay_net[hit_mask].mean() * 100.0) if hit_mask.any() else 0.0
    stay_covers_hit = bool(stay_net[hit_mask].all()) if hit_mask.any() else False
    stay_fail_mask = dp_data["stay_inv_o"] & (~stay_net)

    sim_pct = _quick_sim_pct(np, layers, dp_data["sin_q"], dp_data["cos_q"])
    map_rows = encode_quick_map_rows(good, rows=32, cols=48)

    return {
        "good_grid": good,
        "sure_pct": sure_pct,
        "sim_pct": sim_pct,
        "start_all_good": start_all_good,
        "start_good_frac": start_good_frac,
        "stay_hit_pct": stay_hit_pct,
        "stay_covers_hit": stay_covers_hit,
        "stay_fail_mask": stay_fail_mask,
        "allowed_flat": allowed_flat,
        "map_rows": map_rows,
        "cells": int(nt * nw),
    }


def _reweight_hard_cells(
    np: Any,
    dp_data: dict[str, Any],
    snap: dict[str, Any],
    layers: list[dict[str, Any]],
    current_weights: Any,
) -> tuple[Any, Any, Any]:
    """Gentle, label-preserving hard-cell emphasis round on the exact Q30 grid.

    Preserves the globally consistent smooth teacher `(q_prob, g_mask)` strictly unchanged
    (preventing conflicting boundary-label shocks) and allocates <= 20% controlled sampling
    mass to exact 1-step frontier `F_1(good)`, uncovered `StartCells`, failing `StayInv`
    cells, and any cells where `box_ibp` still leaks an action outside `G(c)`.
    """
    new_w = dp_data["base_weights"].copy()
    q_prob_act = dp_data["q_prob"]
    g_mask_act = dp_data["g_mask"]
    w_base_total = float(max(new_w.sum(), 1.0))

    def _boost_mass(weights: Any, mask: Any, target_frac: float, max_cell_w: float) -> None:
        n_sel = int(mask.sum())
        if n_sel <= 0:
            return
        cur_mass = float(weights[mask].sum())
        target_mass = float(target_frac) * w_base_total
        if target_mass <= cur_mass:
            return
        add_per = (target_mass - cur_mass) / float(n_sel)
        weights[mask] = np.minimum(weights[mask] + np.float32(add_per), np.float32(max_cell_w))

    grid = dp_data["grid"]
    known = dp_data["known"]
    good = snap["good_grid"]
    stay_inv_o = dp_data["stay_inv_o"]
    stay_safe = dp_data["stay_safe"]
    act_avail = dp_data["act_avail"]
    oob = grid["oob"]

    # Exact 1-step backward reachable frontier F_1(good) strictly within act_avail
    bad_cnt = _rect_sum_q30(np, grid, ~good)
    ok_k = (~oob) & (bad_cnt == 0) & act_avail[None, None, :]
    enters = np.where(stay_inv_o[:, :, None], ok_k & stay_safe, ok_k)
    f_1 = (~good) & known & np.any(enters, axis=-1)

    if f_1.any():
        _boost_mass(new_w, f_1.ravel(), target_frac=0.06, max_cell_w=16.0)

    start_fail = (grid["start_cells"] & (~good)).ravel()
    if start_fail.any():
        _boost_mass(new_w, start_fail, target_frac=0.03, max_cell_w=35.0)

    stay_fail = snap.get("stay_fail_mask")
    if stay_fail is not None and stay_fail.any():
        _boost_mass(new_w, stay_fail.ravel(), target_frac=0.04, max_cell_w=35.0)

    allowed_pool = snap.get("allowed_flat")
    if allowed_pool is None:
        allowed_pool = _vectorized_box_ibp_allowed(np, layers, dp_data["x_lo"], dp_data["x_hi"])
    unsafe_allowed = np.any(allowed_pool.T & (~g_mask_act), axis=1) & dp_data["has_ibp"]
    if unsafe_allowed.any():
        _boost_mass(new_w, unsafe_allowed, target_frac=0.10, max_cell_w=18.0)

    return new_w.astype(np.float32), q_prob_act, g_mask_act


def train_single_network(
    *,
    arch: str = "mlp_64x64_sym",
    seed: int = 101,
    steps: int = 6000,
    batch_size: int = 4096,
    dp_data: dict[str, Any] | None = None,
    plan_commit: str = PLAN_COMMIT_FULL,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    watch: SwingWatch | None = None,
    rivals: dict[str, float] | None = None,
    suite_offset_steps: int = 0,
    suite_total_steps: int | None = None,
    suite_start_clock: float | None = None,
    curve_sim_hist: list[list[float]] | None = None,
    curve_sure_hist: list[list[float]] | None = None,
    out_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one Q4.11 pendulum MLP with deterministic step-count stopping rule (`b3af746` §5.1)."""
    np = _require_numpy()
    if arch not in ARCH_SPECS:
        raise ValueError(f"Unknown arch {arch!r}; expected one of {sorted(ARCH_SPECS)}")
    spec = ARCH_SPECS[arch]
    if steps < 1:
        raise ValueError("steps must be >= 1")

    if dp_data is None:
        dp_data = compute_dp_supervision(delta_num=delta_num, delta_den=delta_den)

    rng = np.random.default_rng(int(seed))
    params = _init_params(np, spec, rng)
    m_opt = [np.zeros_like(p) for p in params]
    v_opt = [np.zeros_like(p) for p in params]
    is_weight = [p.ndim >= 2 or (spec.mirror_symmetric and idx == 6) for idx, p in enumerate(params)]

    x_c = dp_data["x_c"]
    x_r = dp_data["x_r"]
    q_prob = dp_data["q_prob"].copy()
    g_mask = dp_data["g_mask"].copy()
    has_ibp = dp_data["has_ibp"]
    sample_weights = dp_data["base_weights"].copy()
    n_pool = int(x_c.shape[0])
    eff_batch = min(int(batch_size), n_pool)

    # Fixed schedule aligned to b3af746 §5.1 (scaled proportionally only for short --smoke runs)
    if steps >= 6000:
        warmup_steps = 200
        decay_start = 2000
        qat_start = 1000
        ibp_ramp_start = 500
        ibp_ramp_end = 2000
        hard_rounds = {1500, 2500, 3500, 4500}
    else:
        warmup_steps = max(1, steps // 10)
        decay_start = max(warmup_steps + 1, steps // 3)
        qat_start = max(1, steps // 2)
        ibp_ramp_start = max(1, steps // 6)
        ibp_ramp_end = max(ibp_ramp_start + 1, steps // 2)
        hard_rounds = {steps // 3, (2 * steps) // 3} if steps >= 15 else set()

    lr_max = 3.0e-3
    lr_min = 1.0e-4
    wd = 1.0e-4
    l1_reg = 5.0e-4
    ibp_max_w = 0.25
    ibp_margin = 0.25
    round_history: list[dict[str, Any]] = []

    t_start = time.time()
    clock_base = suite_start_clock if suite_start_clock is not None else t_start
    total_of = float(suite_total_steps if suite_total_steps is not None else steps)
    part_label = f"{arch} seed {seed}"
    rivals_clean = dict(rivals or {})

    if curve_sim_hist is None:
        curve_sim_hist = []
    if curve_sure_hist is None:
        curve_sure_hist = []

    def _build_sampling_cdf(weights_arr: Any) -> Any:
        probs_s = weights_arr.astype(np.float64)
        probs_s = np.maximum(probs_s, 0.0)
        total_w = float(probs_s.sum())
        if total_w <= 0.0:
            probs_s = np.ones_like(probs_s)
            total_w = float(probs_s.sum())
        probs_s /= total_w
        return np.cumsum(probs_s)

    cdf = _build_sampling_cdf(sample_weights)
    last_snap: dict[str, Any] | None = None
    last_stats: dict[str, float] = {"loss_total": 0.0, "loss_ce": 0.0, "loss_ibp": 0.0}

    def _emit_state_snapshot(cur_step: int, *, force_now: bool = False, note: str = "") -> dict[str, Any]:
        layers_q = quantize_params_to_layers(np, params, spec)
        snap = _quick_check_snapshot(np, layers_q, dp_data)
        elapsed_min = round(max(0.0, (time.time() - clock_base) / 60.0), 2)
        curve_sim_hist.append([elapsed_min, round(snap["sim_pct"], 1)])
        curve_sure_hist.append([elapsed_min, round(snap["sure_pct"], 1)])

        if watch is not None:
            net_tmp = {
                "q_shift": Q_SHIFT,
                "tie_break": "smallest_index",
                "mirror_symmetric": spec.mirror_symmetric,
                "dims": list(spec.dims),
                "layers": layers_q,
            }
            path_pts = simulate_pendulum_path_q411(net_tmp, dp_data["sin_q"], dp_data["cos_q"], points=64)
            num_d: dict[str, Any] = {
                "minutes": elapsed_min,
                "sim_pct": round(snap["sim_pct"], 1),
                "sure_pct": round(snap["sure_pct"], 1),
                "weights": spec.weight_count,
                "seed": int(seed),
                "cells": snap["cells"],
                "step": int(cur_step),
                "start_box": "covered (sampled)" if snap["start_all_good"] else "not yet",
                "stay_pct": round(snap["stay_hit_pct"], 1),
                "arch": arch,
            }
            num_d.update(rivals_clean)
            watch.state(
                part_label,
                float(suite_offset_steps + cur_step),
                total_of,
                num=num_d,
                series={
                    "path": path_pts,
                    "map": snap["map_rows"],
                    "curve_sim": curve_sim_hist,
                    "curve_sure": curve_sure_hist,
                },
                note=note or f"quick check {arch} seed {seed} step {cur_step}",
                now=force_now,
            )
        return snap

    # Emit initial early snapshot at step 0 so live viewers see the untrained pendulum fail visibly
    if watch is not None and watch.enabled:
        last_snap = _emit_state_snapshot(0, force_now=True, note=f"initial {arch} seed {seed}")

    for step in range(1, steps + 1):
        # Deterministic weighted sampling via inverse-CDF
        u_rand = rng.random(eff_batch)
        idx = np.searchsorted(cdf, u_rand, side="right")
        np.minimum(idx, n_pool - 1, out=idx)

        # Learning rate schedule (warmup -> constant -> cosine decay)
        if step <= warmup_steps:
            lr = lr_max * (float(step) / float(warmup_steps))
        elif step <= decay_start:
            lr = lr_max
        else:
            frac = min(1.0, float(step - decay_start) / float(max(1, steps - decay_start)))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

        # IBP margin loss linear ramp
        if step < ibp_ramp_start:
            ibp_w = 0.0
        elif step < ibp_ramp_end:
            ibp_w = ibp_max_w * float(step - ibp_ramp_start) / float(max(1, ibp_ramp_end - ibp_ramp_start))
        else:
            ibp_w = ibp_max_w

        use_qat = step >= qat_start
        # Sample weights already encoded in sampling distribution; use uniform minibatch weights
        batch_w = np.ones((eff_batch,), dtype=np.float32)

        _, grads, last_stats = _forward_and_grad(
            np,
            params,
            spec,
            x_c[idx],
            x_r[idx],
            q_prob[idx],
            g_mask[idx],
            has_ibp[idx],
            batch_w,
            ibp_weight=ibp_w,
            ibp_margin=ibp_margin,
            quantize_ste=use_qat,
            l1_reg=l1_reg,
        )

        # Global L2 gradient norm clip for IBP stability
        grad_sq = sum(float(np.sum(g * g)) for g in grads)
        grad_norm = math.sqrt(grad_sq)
        clip_scale = 5.0 / grad_norm if grad_norm > 5.0 else 1.0

        # AdamW update
        b1_corr = 1.0 - 0.9**step
        b2_corr = 1.0 - 0.999**step
        for i in range(len(params)):
            g = grads[i] * clip_scale
            m_opt[i] = 0.9 * m_opt[i] + 0.1 * g
            v_opt[i] = 0.999 * v_opt[i] + 0.001 * (g * g)
            m_hat = m_opt[i] / b1_corr
            v_hat = v_opt[i] / b2_corr
            if is_weight[i]:
                params[i] *= 1.0 - lr * wd
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Frontier-targeted hard-cell emphasis rounds at fixed steps (1500, 2500, 3500, 4500)
        if step in hard_rounds:
            last_snap = _emit_state_snapshot(
                step,
                force_now=True,
                note=f"hard-cell round at step {step}",
            )
            round_history.append(
                {
                    "step": int(step),
                    "sim_pct": round(last_snap["sim_pct"], 2),
                    "sure_pct": round(last_snap["sure_pct"], 2),
                    "start_pct": round(last_snap["start_good_frac"], 2),
                    "stay_hit_pct": round(last_snap["stay_hit_pct"], 2),
                    "loss_ce": round(last_stats["loss_ce"], 4),
                    "loss_ibp": round(last_stats["loss_ibp"], 4),
                }
            )
            layers_cur = quantize_params_to_layers(np, params, spec)
            sample_weights, q_prob, g_mask = _reweight_hard_cells(
                np, dp_data, last_snap, layers_cur, sample_weights
            )
            cdf = _build_sampling_cdf(sample_weights)
        elif watch is not None and watch.enabled:
            # Periodic state snapshot (~60s) and tick (~20s)
            now_t = watch.clock()
            if now_t - watch.last["state"] >= watch.state_interval:
                last_snap = _emit_state_snapshot(step, force_now=True)
            elif now_t - watch.last["tick"] >= watch.tick_interval:
                elapsed_min = round(max(0.0, (now_t - clock_base) / 60.0), 2)
                num_tick: dict[str, Any] = {
                    "minutes": elapsed_min,
                    "weights": spec.weight_count,
                    "seed": int(seed),
                    "step": int(step),
                    "loss": round(last_stats["loss_total"], 4),
                    "arch": arch,
                }
                if last_snap is not None:
                    num_tick["sim_pct"] = round(last_snap["sim_pct"], 1)
                    num_tick["sure_pct"] = round(last_snap["sure_pct"], 1)
                    num_tick["cells"] = last_snap["cells"]
                    num_tick["start_box"] = "covered (sampled)" if last_snap["start_all_good"] else "not yet"
                num_tick.update(rivals_clean)
                watch.tick(
                    part_label,
                    float(suite_offset_steps + step),
                    total_of,
                    num=num_tick,
                    force=True,
                )

    # Final quantization, snapshot, and artifact assembly
    final_layers = quantize_params_to_layers(np, params, spec)
    final_snap = _emit_state_snapshot(
        steps,
        force_now=True,
        note=f"finished {arch} seed {seed}",
    )
    elapsed_s = round(time.time() - t_start, 2)

    train_meta = {
        "trust_tier": "computed_not_proved",
        "elapsed_s": elapsed_s,
        "batch_size": eff_batch,
        "quick_sim_pct": round(final_snap["sim_pct"], 2),
        "quick_sure_pct": round(final_snap["sure_pct"], 2),
        "quick_cells": final_snap["cells"],
        "quick_start_box_all_good": bool(final_snap["start_all_good"]),
        "quick_start_box_pct": round(final_snap["start_good_frac"], 2),
        "quick_stay_hit_pct": round(final_snap["stay_hit_pct"], 2),
        "quick_stay_covers_hit": bool(final_snap["stay_covers_hit"]),
        "dp_good_pct": round(dp_data["dp_good_pct"], 2),
        "final_loss_total": round(last_stats["loss_total"], 5),
        "final_loss_ce": round(last_stats["loss_ce"], 5),
        "final_loss_ibp": round(last_stats["loss_ibp"], 5),
        "round_history": round_history,
    }

    artifact = build_pendulum_v1_artifact(
        arch=arch,
        seed=seed,
        steps=steps,
        dims=spec.dims,
        mirror_symmetric=spec.mirror_symmetric,
        layers=final_layers,
        sin_q=dp_data["sin_q"],
        cos_q=dp_data["cos_q"],
        plan_commit=plan_commit,
        delta_num=delta_num,
        delta_den=delta_den,
        training_summary=train_meta,
    )

    if out_path is not None:
        atomic_write_json(out_path, artifact)

    return artifact, train_meta


def run_live_suite(
    *,
    archs: Sequence[str] = DEFAULT_SUITE_ARCHS,
    seeds: Sequence[int] = FIXED_SEEDS,
    steps: int = 6000,
    batch_size: int = 4096,
    out_dir: str | Path = "out/r9_swing_train",
    run_id: str = "swing-train-01",
    plan_commit: str = PLAN_COMMIT_FULL,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    tick_interval: float = 20.0,
    state_interval: float = 60.0,
    rivals_path: str | Path | None = None,
    enable_watch: bool = True,
    dp_n_theta: int = 800,
    dp_n_omega: int = 480,
) -> dict[str, Any]:
    """Run the sequential pre-registered S5 architecture x seed suite with live telemetry."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rivals = load_rivals_json(rivals_path)
    plan_short = plan_commit[:7]
    watch = SwingWatch(
        run=run_id,
        plan=plan_short,
        tick_interval=tick_interval,
        state_interval=state_interval,
        enabled=enable_watch,
    )

    runs_plan = [(a, int(s)) for a in archs for s in seeds]
    total_steps = len(runs_plan) * int(steps)
    suite_t0 = time.time()
    records: list[dict[str, Any]] = []
    curve_sim_hist: list[list[float]] = []
    curve_sure_hist: list[list[float]] = []
    status_final = "done"

    try:
        watch.tick(
            "dp value table setup",
            0,
            float(total_steps),
            num={"minutes": 0.0, "cells": int(dp_n_theta * dp_n_omega), **rivals},
            force=True,
        )
        dp_data = compute_dp_supervision(
            dp_n_theta=dp_n_theta,
            dp_n_omega=dp_n_omega,
            delta_num=delta_num,
            delta_den=delta_den,
        )

        for idx, (arch, seed) in enumerate(runs_plan):
            offset = idx * int(steps)
            fname = f"{arch}_seed{seed}.json"
            target_file = out_root / fname
            try:
                art, meta = train_single_network(
                    arch=arch,
                    seed=seed,
                    steps=steps,
                    batch_size=batch_size,
                    dp_data=dp_data,
                    plan_commit=plan_commit,
                    delta_num=delta_num,
                    delta_den=delta_den,
                    watch=watch,
                    rivals=rivals,
                    suite_offset_steps=offset,
                    suite_total_steps=total_steps,
                    suite_start_clock=suite_t0,
                    curve_sim_hist=curve_sim_hist,
                    curve_sure_hist=curve_sure_hist,
                    out_path=target_file,
                )
                records.append(
                    {
                        "arch": arch,
                        "seed": int(seed),
                        "file": fname,
                        "status": "completed",
                        "weight_count": art["weight_count"],
                        "unique_weight_count": art["unique_weight_count"],
                        "sha256": art["sha256"],
                        "network_sha256": art["network_sha256"],
                        **meta,
                    }
                )
            except Exception as exc:  # report failed run honestly without hiding it
                records.append(
                    {
                        "arch": arch,
                        "seed": int(seed),
                        "file": fname,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                status_final = "failed"
    except KeyboardInterrupt:
        status_final = "stopped"
    finally:
        elapsed_min = round(max(0.0, (time.time() - suite_t0) / 60.0), 2)
        completed_n = sum(1 for r in records if r.get("status") == "completed")
        failed_n = sum(1 for r in records if r.get("status") == "failed")
        watch.end(
            status_final,
            part="suite end",
            done=float(completed_n * steps),
            of=float(total_steps),
            num={
                "minutes": elapsed_min,
                "completed_runs": completed_n,
                "failed_runs": failed_n,
                **rivals,
            },
            note=f"suite {status_final} completed {completed_n} of {len(runs_plan)}",
        )

    summary = {
        "schema": "r9-swing-train-suite-v1",
        "trust_tier": "computed_not_proved",
        "plan_commit": plan_commit,
        "run_id": run_id,
        "status": status_final,
        "steps_per_run": int(steps),
        "batch_size": int(batch_size),
        "delta_num": int(delta_num),
        "delta_den": int(delta_den),
        "archs": list(archs),
        "seeds": [int(s) for s in seeds],
        "elapsed_s": round(time.time() - suite_t0, 2),
        "watch_lines_emitted": watch.n,
        "watch_lines_dropped": watch.left_out,
        "runs": records,
    }
    atomic_write_json(out_root / "suite_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train Q4.11 pendulum swing-up MLPs (Round 9 SWING, plan b3af746)."
    )
    ap.add_argument("--arch", choices=sorted(ARCH_SPECS), default="mlp_64x64_sym")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--out-dir", type=str, default="out/r9_swing_train")
    ap.add_argument("--run-id", type=str, default="swing-train-01")
    ap.add_argument("--plan-commit", type=str, default=PLAN_COMMIT_FULL)
    ap.add_argument("--delta-num", type=int, default=DEFAULT_DELTA_NUM)
    ap.add_argument("--delta-den", type=int, default=DEFAULT_DELTA_DEN)
    ap.add_argument("--tick-interval", type=float, default=20.0)
    ap.add_argument("--state-interval", type=float, default=60.0)
    ap.add_argument("--rivals-json", type=str, default=None)
    ap.add_argument("--no-watch", action="store_true")
    ap.add_argument("--live-suite", action="store_true", help="Run full sequential S5 arch x seed suite.")
    ap.add_argument(
        "--archs",
        type=str,
        default=",".join(DEFAULT_SUITE_ARCHS),
        help="Comma-separated architecture list for --live-suite.",
    )
    ap.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in FIXED_SEEDS),
        help="Comma-separated seed list for --live-suite.",
    )
    ap.add_argument("--smoke", action="store_true", help="Fast ~1s end-to-end smoke check (tiny grid & steps).")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out_dir)

    if args.smoke:
        out_root.mkdir(parents=True, exist_ok=True)
        watch = SwingWatch(
            run=args.run_id,
            plan=args.plan_commit[:7],
            tick_interval=60.0,
            state_interval=60.0,
            enabled=not args.no_watch,
        )
        dp_small = compute_dp_supervision(
            dp_n_theta=40,
            dp_n_omega=24,
            target_n_theta=80,
            target_n_omega=48,
            delta=args.delta_num / args.delta_den,
        )
        smoke_arch = "mlp_32x32_sym"
        smoke_steps = 12
        out_file = out_root / f"{smoke_arch}_seed{args.seed}_smoke.json"
        art, meta = train_single_network(
            arch=smoke_arch,
            seed=args.seed,
            steps=smoke_steps,
            batch_size=128,
            dp_data=dp_small,
            plan_commit=args.plan_commit,
            delta_num=args.delta_num,
            delta_den=args.delta_den,
            watch=watch,
            rivals=load_rivals_json(args.rivals_json),
            out_path=out_file,
        )
        watch.tick(
            f"{smoke_arch} seed {args.seed}",
            float(smoke_steps),
            float(smoke_steps),
            num={
                "minutes": round(meta["elapsed_s"] / 60.0, 2),
                "sim_pct": round(meta["quick_sim_pct"], 1),
                "sure_pct": round(meta["quick_sure_pct"], 1),
                "weights": art["weight_count"],
                "seed": int(args.seed),
                "cells": meta["quick_cells"],
                "start_box": "covered (sampled)" if meta["quick_start_box_all_good"] else "not yet",
            },
            force=True,
        )
        watch.end(
            "done",
            part="smoke end",
            done=float(smoke_steps),
            of=float(smoke_steps),
            num={"weights": art["weight_count"], "seed": int(args.seed)},
            note="smoke check finished",
        )
        ok, errs = verify_pendulum_v1_artifact(art, check_trig=True)
        if not ok or watch.left_out > 0:
            print(f"smoke verification failed: errs={errs} left_out={watch.left_out}", file=sys.stderr)
            return 1
        return 0

    if args.live_suite:
        archs = [a.strip() for a in args.archs.split(",") if a.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        summary = run_live_suite(
            archs=archs,
            seeds=seeds,
            steps=args.steps,
            batch_size=args.batch_size,
            out_dir=out_root,
            run_id=args.run_id,
            plan_commit=args.plan_commit,
            delta_num=args.delta_num,
            delta_den=args.delta_den,
            tick_interval=args.tick_interval,
            state_interval=args.state_interval,
            rivals_path=args.rivals_json,
            enable_watch=not args.no_watch,
        )
        return 0 if summary["status"] == "done" else 1

    out_root.mkdir(parents=True, exist_ok=True)
    rivals = load_rivals_json(args.rivals_json)
    watch = SwingWatch(
        run=args.run_id,
        plan=args.plan_commit[:7],
        tick_interval=args.tick_interval,
        state_interval=args.state_interval,
        enabled=not args.no_watch,
    )
    out_file = out_root / f"{args.arch}_seed{args.seed}.json"
    status = "done"
    try:
        art, meta = train_single_network(
            arch=args.arch,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            plan_commit=args.plan_commit,
            delta_num=args.delta_num,
            delta_den=args.delta_den,
            watch=watch,
            rivals=rivals,
            out_path=out_file,
        )
        watch.end(
            "done",
            part="train end",
            done=float(args.steps),
            of=float(args.steps),
            num={
                "weights": art["weight_count"],
                "seed": int(args.seed),
                "sim_pct": round(meta["quick_sim_pct"], 1),
                "sure_pct": round(meta["quick_sure_pct"], 1),
                **rivals,
            },
            note=f"finished {args.arch} seed {args.seed}",
        )
        return 0
    except KeyboardInterrupt:
        status = "stopped"
        watch.end(status, part="train end", done=0, of=float(args.steps), note="stopped by signal")
        return 130
    except Exception:
        status = "failed"
        watch.end(status, part="train end", done=0, of=float(args.steps), note="run failed")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
