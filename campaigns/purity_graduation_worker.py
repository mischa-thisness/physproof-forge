#!/usr/bin/env python3
"""Bounded Colab-Verified PhysProof Zero-Mathlib Purity Graduation Worker.

Pure Python >= 3.10 standard library (zero third-party dependencies, zero PII /
local workstation home paths / personal emails / secret leakage).

Executes a bounded, fail-closed overnight proof-purity graduation pass inside
an isolated clone/worktree outside the user's live `PhysProof` checkout:

  1. Isolated Worktree & Rolling Review Branch (`nightly/purity-graduation`):
       - Strictly refuses to run if `--worktree-dir` equals or overlaps
         `--source-repo`.
       - NEVER mutates `--source-repo` and NEVER pushes `main`. Only with `--push-branch-remote`
         it pushes the `nightly/*` branch to that remote (`--force-with-lease`).
       - Syncs against `origin/main` (rebasing unmerged nightly commits or
         archiving on conflict) so consecutive nights make monotonic progress
         down the live frontier instead of repeating work.
  2. Live Import-Graph Frontier Analysis (directly from `.lean` sources):
       - Computes full transitive external imports (non-`PhysProof`/`Init`/`Std`/
         `Lean`), transitive `Mathlib`/`TauCeti` imports, and reverse-dependent
         `assert_no_sorry` safety guards directly from the worktree.
       - Prioritizes:
           (Tier 1) Pure Zero-External unlocks (`0` Mathlib, `0` TauCeti,
                    `0` OAI, `0` EllipticPdes) including transitively unlocked
                    downstream modules;
           (Tier 2) 1-hop Zero-Mathlib/TauCeti graduations;
           (Tier 3) Near-zero (`<= 5` blockers) Mathlib surface reductions.
  3. Deterministic Lean Upgrade (`Mathlib.Util.AssertNoSorry` -> `AssertPureKernel`):
       - Removes `import Mathlib.Util.AssertNoSorry` (including Lean v4.37.0
         `module` / `public meta import` headers).
       - Upgrades `assert_no_sorry <ident>` to `assert_pure_kernel <ident>`
         (stronger 3-axiom + zero-`sorryAx` + zero-`ofReduceBool` kernel gate),
         deduplicating any identifier that already has `assert_pure_kernel`.
       - Verifies `0` hygiene violations and `0` immutable-path touches via
         `check_lean_hygiene.py`.
  4. Real Lean Kernel Verification on Google Colab (`U1` High-RAM CPU):
       - Checks Tri-Ultra CU reserve floor (`>= 5,500 CU`) before provisioning.
       - Invokes `physproof-colab` on a dedicated isolated `exp-*` session
         (never touching sibling sessions) with `--no-gcs-cache --no-save-cache`
         to compile all edited modules, newly unlocked modules, and direct
         reverse dependents.
       - Automatically bisects per file if a batch fails (reverting any file
         rejected by `assert_pure_kernel` and recording its SHA-256 in a local
         rejected cache so future nights skip it until its source changes).
         A failure without a Lean error (sign-in, network, VM) is reported as
         `unverified` instead: reverted, never cached, retried next time.
       - Always stops the Colab VM in a `finally:` block (`0.00 CU/hr` leak).
  5. Local Commit, Zero-PII `room=engine` Telemetry & Morning Digest:
       - Commits ONLY kernel-verified files on `nightly/purity-graduation`.
       - Emits zero-PII Gate Stepper telemetry to `POST /?room=engine`.
       - Writes JSON receipt + concise Markdown morning digest.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import ctypes
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
    reserve_floor_violations,
)
from campaigns.overnight_sidecar import (
    DEFAULT_DESK_PRESENCE_URL,
    probe_desk_presence,
    probe_tri_ultra_slots_from_bitflux,
)
from campaigns.paid_session import PaidSession, exit_on_sigterm
from campaigns.purity_overnight_runner import (
    DEFAULT_LIVE_ENDPOINT,
    MAX_INGEST_BYTES,
    MAX_INGEST_ROWS,
    _assert_clean_public_json,
    _redact_secrets,
    build_engine_room_url_and_headers,
    resolve_engine_ingest_token,
)
from guards.pple_receipt import PII_AND_PATH_PATTERNS
from guards.rsi_guard import is_immutable_path

SCHEMA_GRADUATION_REPORT = "physproof-purity-graduation-report/v1"
DEFAULT_BRANCH = "nightly/purity-graduation"
DEFAULT_ORIGIN_URL = "https://github.com/mischa-thisness/PhysProof.git"
DEFAULT_SESSION = "exp-night-purity-u1"
DEFAULT_SLOT = "u1"
DEFAULT_BATCH_SIZE = 5
DEFAULT_EXPIRY_DRAIN_BATCH_SIZE = 12
DEFAULT_EXPIRY_DRAIN_THRESHOLD_CU = 500.0
DEFAULT_MAX_REVERSE_DEPS_TO_BUILD = 12
# A new Colab machine needs up to about 100 minutes to compile the library before it reaches the edited files.
DEFAULT_MAX_MINUTES = 150
MAX_RDEP_DIRECT_IMPORTS = 15
MAX_RDEP_PROJECT_CONE = 45
UMBRELLA_TARGET_EXCLUSIONS = frozenset({
    "PhysProof.All",
    "PhysProof.Validation.HeadlineScopeLedger",
    "PhysProof.Validation.UnificationWavesCertificate",
})
UMBRELLA_TARGET_PREFIXES = (
    "PhysProof.Validation.Shards.",
)
DEFAULT_WORKTREE_DIR = "V:/forge-nightly/worktrees/PhysProof"
DEFAULT_REJECTED_CACHE = "V:/forge-nightly/purity_rejected_cache.json"
DEFAULT_GIT_AUTHOR_NAME = "Mischa"
DEFAULT_GIT_AUTHOR_EMAIL = "360525990+mischa-thisness@users.noreply.github.com"

ASSERT_NO_SORRY_MOD = "Mathlib.Util.AssertNoSorry"
ASSERT_PURE_KERNEL_MOD = "PhysProof.Util.AssertPureKernel"
LINUX_VMA_PREFLIGHT_CEILING = 55_000
LEAN_V437_VMAS_PER_MODULE = 5
_INFILE_LINT_RE = re.compile(r"^\s*#lint\b", re.MULTILINE)

_IMPORT_LINE_RE = re.compile(
    r"^((?:public\s+|meta\s+)*import\s+)([A-Za-z0-9_'.]+)\s*$"
)
_ASSERT_NO_SORRY_LINE_RE = re.compile(
    r"^(\s*)assert_no_sorry\s+([A-Za-z0-9_'.]+)\s*$"
)
_ASSERT_PURE_KERNEL_LINE_RE = re.compile(
    r"^(\s*)assert_pure_kernel\s+([A-Za-z0-9_'.]+)\s*$"
)
_ASSERT_NO_SORRY_TOKEN_RE = re.compile(r"\bassert_no_sorry\b")
_NAMESPACE_OPEN_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.']+)\s*$")
_NAMESPACE_END_RE = re.compile(r"^\s*end\s+([A-Za-z0-9_.']+)\s*$")
_SCOPE_OPEN_RE = re.compile(
    r"^\s*(?:namespace\s+(?P<ns>\S+)|(?:@\[[^\]]*\]\s*)?(?:(?:public|noncomputable|meta)\s+)*section(?:\s+\S+)?|mutual)"
    r"\s*(?:--.*)?$"
)
_SCOPE_END_RE = re.compile(r"^\s*end(?:\s+(?P<name>(?!--)\S+))?\s*(?:--.*)?$")
_MODULE_HEADER_RE = re.compile(r"^\s*module\s*$")
# A positioned Lean error, as printed by `lean` (`X.lean:3:0: error: ...`) or `lake` (`error: X.lean:3:0: ...`).
_LEAN_ERROR_RE = re.compile(
    r"(?:^|[\s/])(?P<lean>PhysProof/[^\s:]+\.lean):\d+:\d+:\s*error\b"
    r"|^\s*error:\s+(?:\S*/)?(?P<lake>PhysProof/[^\s:]+\.lean):\d+:\d+:"
)
# Positioned errors that only mean a dependency was never built on the VM, not that the source is wrong.
_LEAN_MISSING_DEP_RE = re.compile(r"object file .* does not exist|unknown module prefix")


class PurityGraduationError(RuntimeError):
    """Fail-closed error for the purity graduation worker."""


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextlib.contextmanager
def _windows_system_wake_lock() -> Any:
    """Hold Windows `ES_SYSTEM_REQUIRED` (strictly without `ES_DISPLAY_REQUIRED`) during Colab builds.

    Prevents Windows unattended-sleep (`UNATTENDSLEEP`) from suspending the host mid-run after a
    Wake-on-LAN wake while keeping all displays dark; releases cleanly in `finally:`.
    """
    held = False
    if sys.platform == "win32":
        try:
            k32 = getattr(ctypes, "windll", None)
            if k32 is not None:
                res = k32.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
                held = bool(res)
        except Exception:
            held = False
    try:
        yield held
    finally:
        if held and sys.platform == "win32":
            try:
                k32 = getattr(ctypes, "windll", None)
                if k32 is not None:
                    k32.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass


def _scrub_public_text(text: str) -> str:
    """Redact tokens, personal emails, private IPs, and local home paths from log excerpts."""
    out = _redact_secrets(text)
    for tag, rx in PII_AND_PATH_PATTERNS:
        out = rx.sub(f"[REDACTED_{tag.upper()}]", out)
    return out


@dataclass(frozen=True)
class ModuleInfo:
    module_name: str
    rel_path: str
    sha256: str
    is_module_syntax: bool
    direct_imports: tuple[str, ...]
    direct_external: tuple[str, ...]
    uses_assert_no_sorry: bool
    uses_assert_pure_kernel: bool


@dataclass(frozen=True)
class GraduationCandidate:
    module_name: str
    rel_path: str
    sha256: str
    tier: int  # 1 = true zero-external unlock, 2 = zero-mathlib/tauceti unlock, 3 = near-zero shrink
    tier_label: str
    score: float
    unlocked_zero_external: tuple[str, ...]
    unlocked_zero_mathlib: tuple[str, ...]
    direct_reverse_deps: tuple[str, ...]
    transitive_external_before: tuple[str, ...]
    transitive_ml_tc_before: tuple[str, ...]
    role: str = "direct_importer"  # "direct_importer" | "transitive_caller"
    co_graduated_for: tuple[str, ...] = ()
    required_co_callers: tuple[str, ...] = ()


@dataclass(frozen=True)
class TransformResult:
    changed: bool
    new_text: str
    upgraded_theorems: tuple[str, ...]
    deduplicated_theorems: tuple[str, ...]
    added_pure_kernel_import: bool
    removed_assert_no_sorry_import: bool
    error: str | None = None


def _is_std_or_local_import(imp: str) -> bool:
    return (
        imp.startswith("PhysProof.")
        or imp in ("PhysProof", "Init", "Std", "Lean")
        or imp.startswith(("Init.", "Std.", "Lean."))
    )


def _is_mathlib_or_tauceti(imp: str) -> bool:
    return imp == "Mathlib" or imp.startswith("Mathlib.") or imp == "TauCeti" or imp.startswith("TauCeti.")


def _default_source_repo() -> Path:
    env_p = os.environ.get("PHYSPROOF_SOURCE_REPO", "").strip()
    if env_p:
        return Path(env_p)
    return Path(__file__).resolve().parents[2] / "PhysProof"


def _default_hygiene_script() -> Path:
    env_p = os.environ.get("PHYSPROOF_HYGIENE_SCRIPT", "").strip()
    if env_p:
        return Path(env_p)
    return Path(__file__).resolve().parents[2] / "physproof-live" / "scripts" / "check_lean_hygiene.py"


def _default_colab_script() -> Path:
    env_p = os.environ.get("PHYSPROOF_COLAB_SCRIPT", "").strip()
    if env_p:
        return Path(env_p)
    return Path.home() / ".local" / "bin" / "physproof-colab.py"


def _validate_isolated_worktree(source_repo: Path, worktree_dir: Path) -> None:
    """Fail closed if worktree_dir equals or overlaps source_repo."""
    src = source_repo.resolve()
    wt = worktree_dir.resolve()
    if src == wt:
        raise PurityGraduationError("worktree_dir must not equal source_repo")
    try:
        wt.relative_to(src)
        raise PurityGraduationError("worktree_dir must not reside inside source_repo")
    except ValueError:
        pass
    try:
        src.relative_to(wt)
        raise PurityGraduationError("source_repo must not reside inside worktree_dir")
    except ValueError:
        pass


def _validate_session_name(session: str) -> str:
    s = session.strip()
    if not s or not s.startswith("exp-"):
        raise PurityGraduationError(
            f"Isolated Colab session name must start with 'exp-' (got {session!r}); never reuse sibling sessions"
        )
    if not re.fullmatch(r"exp-[a-z0-9][a-z0-9_-]{1,40}", s):
        raise PurityGraduationError(f"Invalid Colab session name: {session!r}")
    return s


def _run_git(
    repo: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    timeout: int = 120,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    proc = runner_fn(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = _scrub_public_text((proc.stderr or proc.stdout or "").strip()[:300])
        raise PurityGraduationError(f"git {' '.join(args)} failed (rc={proc.returncode}): {detail}")
    return proc


def scan_physproof_graph(repo_root: Path) -> dict[str, ModuleInfo]:
    """Scan all `PhysProof/**/*.lean` modules in `repo_root` directly from disk."""
    pp_dir = repo_root / "PhysProof"
    if not pp_dir.is_dir():
        raise PurityGraduationError("PhysProof/ directory not found in worktree")

    modules: dict[str, ModuleInfo] = {}
    for lean_path in sorted(pp_dir.rglob("*.lean")):
        if ".lake" in lean_path.parts or ".git" in lean_path.parts:
            continue
        rel_posix = lean_path.relative_to(repo_root).as_posix()
        mod_name = ".".join(lean_path.relative_to(repo_root).with_suffix("").parts)
        raw_bytes = lean_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()

        first_nonempty = next((ln.strip() for ln in lines if ln.strip()), "")
        is_mod = bool(_MODULE_HEADER_RE.match(first_nonempty))

        direct_imports: list[str] = []
        for ln in lines:
            m = _IMPORT_LINE_RE.match(ln.strip())
            if m:
                direct_imports.append(m.group(2))
        direct_ext = tuple(sorted({imp for imp in direct_imports if not _is_std_or_local_import(imp)}))

        modules[mod_name] = ModuleInfo(
            module_name=mod_name,
            rel_path=rel_posix,
            sha256=sha,
            is_module_syntax=is_mod,
            direct_imports=tuple(direct_imports),
            direct_external=direct_ext,
            uses_assert_no_sorry=bool(_ASSERT_NO_SORRY_TOKEN_RE.search(text)),
            uses_assert_pure_kernel=bool(_ASSERT_PURE_KERNEL_LINE_RE.search(text)),
        )
    return modules


def compute_frontier_metrics(
    modules: dict[str, ModuleInfo],
    *,
    exclude_assert_no_sorry_on: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Compute transitive external & Mathlib/TauCeti closures and summary counts."""
    trans_ext: dict[str, frozenset[str]] = {}
    trans_ml_tc: dict[str, frozenset[str]] = {}
    reverse_deps: dict[str, set[str]] = defaultdict(set)

    for m_name, info in modules.items():
        for imp in info.direct_imports:
            if imp in modules:
                reverse_deps[imp].add(m_name)

    def _compute(m: str, stack: set[str]) -> tuple[frozenset[str], frozenset[str]]:
        if m in trans_ext:
            return trans_ext[m], trans_ml_tc[m]
        if m in stack:
            return frozenset(), frozenset()
        stack.add(m)
        info = modules[m]
        ext_set: set[str] = set()
        ml_set: set[str] = set()
        for imp in info.direct_imports:
            if imp == ASSERT_NO_SORRY_MOD and m in exclude_assert_no_sorry_on:
                continue
            if imp in modules:
                ce, cm = _compute(imp, stack)
                ext_set |= ce
                ml_set |= cm
            elif not _is_std_or_local_import(imp):
                ext_set.add(imp)
                if _is_mathlib_or_tauceti(imp):
                    ml_set.add(imp)
        stack.discard(m)
        fe = frozenset(ext_set)
        fm = frozenset(ml_set)
        trans_ext[m] = fe
        trans_ml_tc[m] = fm
        return fe, fm

    for m in sorted(modules):
        _compute(m, set())

    zero_external = sorted(m for m, s in trans_ext.items() if len(s) == 0)
    zero_mathlib = sorted(m for m, s in trans_ml_tc.items() if len(s) == 0)
    one_hop_external = sorted(m for m, s in trans_ext.items() if len(s) == 1)
    one_hop_mathlib = sorted(m for m, s in trans_ml_tc.items() if len(s) == 1)
    near_zero_ml = sorted(m for m, s in trans_ml_tc.items() if 1 <= len(s) <= 5)

    return {
        "total_modules": len(modules),
        "true_zero_external_count": len(zero_external),
        "zero_mathlib_count": len(zero_mathlib),
        "one_hop_external_count": len(one_hop_external),
        "one_hop_mathlib_count": len(one_hop_mathlib),
        "near_zero_mathlib_le5_count": len(near_zero_ml),
        "zero_external_set": frozenset(zero_external),
        "zero_mathlib_set": frozenset(zero_mathlib),
        "trans_ext": trans_ext,
        "trans_ml_tc": trans_ml_tc,
        "reverse_deps": {k: tuple(sorted(v)) for k, v in reverse_deps.items()},
    }


def select_graduation_batch(
    modules: dict[str, ModuleInfo],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rejected_sha_by_rel: dict[str, str] | None = None,
    immutable_rel_paths: frozenset[str] = frozenset(),
    enforce_rsi_immutable_paths: bool = True,
    allow_co_graduation: bool = False,
) -> tuple[list[GraduationCandidate], dict[str, Any]]:
    """Rank and select a bounded, reverse-dep-safe nightly batch of AssertNoSorry candidates.

    When `allow_co_graduation=True`, candidates whose downstream consumers invoke
    `assert_no_sorry` via transitive import (without importing `Mathlib.Util.AssertNoSorry`
    directly) are bundled atomically with those non-immutable callers if the combined
    cluster fits within `batch_size`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    rejected = rejected_sha_by_rel or {}
    base = compute_frontier_metrics(modules)
    trans_ext: dict[str, frozenset[str]] = base["trans_ext"]
    trans_ml_tc: dict[str, frozenset[str]] = base["trans_ml_tc"]
    reverse_deps: dict[str, tuple[str, ...]] = base["reverse_deps"]

    def _is_immutable_rel(rel_path: str) -> bool:
        return rel_path in immutable_rel_paths or (
            enforce_rsi_immutable_paths and is_immutable_path(rel_path)
        )

    # Pre-filter direct Mathlib.Util.AssertNoSorry importers.
    direct_importers = [
        m for m, info in sorted(modules.items())
        if ASSERT_NO_SORRY_MOD in info.direct_external
    ]

    # Pre-check which candidates would leave an un-imported transitive assert_no_sorry caller.
    def _unsafe_trans_rdeps(mod_name: str, batch_set: frozenset[str]) -> list[str]:
        unsafe: list[str] = []
        for rd in reverse_deps.get(mod_name, ()):
            if rd in batch_set:
                continue
            rinfo = modules[rd]
            if rinfo.uses_assert_no_sorry and ASSERT_NO_SORRY_MOD not in rinfo.direct_external:
                unsafe.append(rd)
        return unsafe

    # Compute full Tier-1 pure cone: mutable modules whose transitive_external == {AssertNoSorry}.
    tier1_direct = frozenset(
        m
        for m in direct_importers
        if not _is_immutable_rel(modules[m].rel_path)
        and trans_ext[m] == frozenset({ASSERT_NO_SORRY_MOD})
    )

    candidates: list[GraduationCandidate] = []
    skipped: list[dict[str, str]] = []
    co_grad_eligible_count = 0

    for m in direct_importers:
        info = modules[m]
        if _is_immutable_rel(info.rel_path):
            skipped.append({"module": m, "reason": "immutable_path"})
            continue
        if rejected.get(info.rel_path) == info.sha256:
            skipped.append({"module": m, "reason": "previously_rejected_same_sha256"})
            continue

        after_one = compute_frontier_metrics(modules, exclude_assert_no_sorry_on=frozenset({m}))
        # Check reverse-dependent safety (allow mutual safety within Tier-1 cone).
        probe_set = tier1_direct if m in tier1_direct else frozenset({m})
        unsafe_direct = _unsafe_trans_rdeps(m, probe_set)
        co_callers: tuple[str, ...] = ()

        if unsafe_direct:
            if not allow_co_graduation:
                skipped.append({"module": m, "reason": f"transitive_assert_no_sorry_rdeps:{','.join(unsafe_direct[:3])}"})
                continue
            # Collect direct transitive callers + any deeper downstream callers that lose AssertNoSorry.
            needed_callers: set[str] = set(unsafe_direct)
            after_ext = after_one["trans_ext"]
            for d_mod, d_info in modules.items():
                if d_mod == m or d_mod in probe_set:
                    continue
                if (
                    d_info.uses_assert_no_sorry
                    and ASSERT_NO_SORRY_MOD not in d_info.direct_external
                    and ASSERT_NO_SORRY_MOD in trans_ext[d_mod]
                    and ASSERT_NO_SORRY_MOD not in after_ext[d_mod]
                ):
                    needed_callers.add(d_mod)
            sorted_callers = sorted(needed_callers)
            imm_hit = next((d for d in sorted_callers if _is_immutable_rel(modules[d].rel_path)), None)
            if imm_hit is not None:
                skipped.append({"module": m, "reason": f"immutable_transitive_rdep:{imm_hit}"})
                continue
            rej_hit = next((d for d in sorted_callers if rejected.get(modules[d].rel_path) == modules[d].sha256), None)
            if rej_hit is not None:
                skipped.append({"module": m, "reason": f"rejected_transitive_rdep:{rej_hit}"})
                continue
            if 1 + len(sorted_callers) > batch_size:
                skipped.append({
                    "module": m,
                    "reason": f"co_graduation_cluster_exceeds_batch_size:{1 + len(sorted_callers)}>{batch_size}",
                })
                continue
            co_callers = tuple(sorted_callers)
            co_grad_eligible_count += 1

        # Measure marginal unlocks (for Tier-1, measure marginal + cone synergy).
        new_zext = sorted(after_one["zero_external_set"] - base["zero_external_set"])
        new_zml = sorted(after_one["zero_mathlib_set"] - base["zero_mathlib_set"])

        ext_before = trans_ext[m]
        ml_before = trans_ml_tc[m]
        cluster_penalty = 0.25 * len(co_callers)

        if ext_before == frozenset({ASSERT_NO_SORRY_MOD}):
            tier = 1
            tier_label = "true_zero_external_unlock"
            # Prefer roots (like Brainfuck) before downstream dependents, plus count of unlocks.
            score = 300.0 + 10.0 * len(new_zext) + 2.0 * len(reverse_deps.get(m, ())) - cluster_penalty
        elif ml_before == frozenset({ASSERT_NO_SORRY_MOD}):
            tier = 2
            tier_label = "zero_mathlib_graduation"
            score = 200.0 + 10.0 * len(new_zml) + 1.0 * len(reverse_deps.get(m, ())) - cluster_penalty
        elif len(ml_before) <= 5 and {i for i in info.direct_external if _is_mathlib_or_tauceti(i)} == {ASSERT_NO_SORRY_MOD}:
            tier = 3
            tier_label = "near_zero_surface_shrink"
            score = 100.0 + (6 - len(ml_before)) * 5.0 + 0.5 * len(reverse_deps.get(m, ())) - cluster_penalty
        else:
            continue

        candidates.append(
            GraduationCandidate(
                module_name=m,
                rel_path=info.rel_path,
                sha256=info.sha256,
                tier=tier,
                tier_label=tier_label,
                score=round(score, 2),
                unlocked_zero_external=tuple(new_zext),
                unlocked_zero_mathlib=tuple(new_zml),
                direct_reverse_deps=reverse_deps.get(m, ()),
                transitive_external_before=tuple(sorted(ext_before)),
                transitive_ml_tc_before=tuple(sorted(ml_before)),
                role="direct_importer",
                required_co_callers=co_callers,
            )
        )

    candidates.sort(key=lambda c: (c.tier, -c.score, c.module_name))

    if not allow_co_graduation:
        selected = candidates[:batch_size]
        selected_set = frozenset(c.module_name for c in selected)
        safe_selected: list[GraduationCandidate] = []
        for c in selected:
            unsafe = _unsafe_trans_rdeps(c.module_name, selected_set)
            if unsafe:
                skipped.append({"module": c.module_name, "reason": f"batch_boundary_rdep:{','.join(unsafe[:3])}"})
            else:
                safe_selected.append(c)
        co_graduated_callers_count = 0
    else:
        chosen_mods: set[str] = set()
        chosen_direct: list[GraduationCandidate] = []
        co_caller_parents: dict[str, list[str]] = defaultdict(list)

        for c in candidates:
            if len(chosen_mods) >= batch_size:
                break
            cluster_mods = {c.module_name, *c.required_co_callers}
            needed = cluster_mods - chosen_mods
            if len(chosen_mods) + len(needed) > batch_size:
                continue
            chosen_mods |= needed
            chosen_direct.append(c)
            for caller in c.required_co_callers:
                co_caller_parents[caller].append(c.module_name)

        direct_names = {c.module_name for c in chosen_direct}
        assembled: list[GraduationCandidate] = list(chosen_direct)
        for caller in sorted(co_caller_parents):
            if caller in direct_names:
                continue
            cinfo = modules[caller]
            assembled.append(
                GraduationCandidate(
                    module_name=caller,
                    rel_path=cinfo.rel_path,
                    sha256=cinfo.sha256,
                    tier=min(c.tier for c in chosen_direct if caller in c.required_co_callers),
                    tier_label="co_graduated_transitive_caller",
                    score=0.0,
                    unlocked_zero_external=(),
                    unlocked_zero_mathlib=(),
                    direct_reverse_deps=reverse_deps.get(caller, ()),
                    transitive_external_before=tuple(sorted(trans_ext[caller])),
                    transitive_ml_tc_before=tuple(sorted(trans_ml_tc[caller])),
                    role="transitive_caller",
                    co_graduated_for=tuple(sorted(co_caller_parents[caller])),
                )
            )

        # Final fail-closed batch boundary verification: never emit a direct importer with an unbundled caller.
        selected_set = frozenset(c.module_name for c in assembled)
        dropped_parents: set[str] = set()
        safe_direct: list[GraduationCandidate] = []
        for c in chosen_direct:
            unsafe = _unsafe_trans_rdeps(c.module_name, selected_set)
            if unsafe:
                dropped_parents.add(c.module_name)
                skipped.append({"module": c.module_name, "reason": f"batch_boundary_rdep:{','.join(unsafe[:3])}"})
            else:
                safe_direct.append(c)
        safe_direct_names = {c.module_name for c in safe_direct}
        safe_selected = list(safe_direct)
        co_graduated_callers_count = 0
        for c in assembled:
            if c.role != "transitive_caller":
                continue
            remaining_parents = tuple(p for p in c.co_graduated_for if p in safe_direct_names and p not in dropped_parents)
            if remaining_parents:
                safe_selected.append(
                    GraduationCandidate(
                        module_name=c.module_name,
                        rel_path=c.rel_path,
                        sha256=c.sha256,
                        tier=c.tier,
                        tier_label=c.tier_label,
                        score=c.score,
                        unlocked_zero_external=c.unlocked_zero_external,
                        unlocked_zero_mathlib=c.unlocked_zero_mathlib,
                        direct_reverse_deps=c.direct_reverse_deps,
                        transitive_external_before=c.transitive_external_before,
                        transitive_ml_tc_before=c.transitive_ml_tc_before,
                        role="transitive_caller",
                        co_graduated_for=remaining_parents,
                    )
                )
                co_graduated_callers_count += 1

    # Compute exact projected unlocks of the combined selected batch (direct importers stripping AssertNoSorry).
    batch_direct_names = frozenset(c.module_name for c in safe_selected if c.role == "direct_importer")
    projected = compute_frontier_metrics(modules, exclude_assert_no_sorry_on=batch_direct_names)
    meta = {
        "eligible_total": len(candidates),
        "co_graduation_enabled": bool(allow_co_graduation),
        "co_graduation_eligible_clusters": co_grad_eligible_count,
        "co_graduated_callers_selected": co_graduated_callers_count,
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:10],
        "before_frontier": {
            "total_modules": base["total_modules"],
            "true_zero_external": base["true_zero_external_count"],
            "zero_mathlib": base["zero_mathlib_count"],
            "one_hop_external": base["one_hop_external_count"],
            "one_hop_mathlib": base["one_hop_mathlib_count"],
            "near_zero_mathlib_le5": base["near_zero_mathlib_le5_count"],
        },
        "projected_after_frontier": {
            "total_modules": projected["total_modules"],
            "true_zero_external": projected["true_zero_external_count"],
            "zero_mathlib": projected["zero_mathlib_count"],
            "one_hop_external": projected["one_hop_external_count"],
            "one_hop_mathlib": projected["one_hop_mathlib_count"],
            "near_zero_mathlib_le5": projected["near_zero_mathlib_le5_count"],
        },
        "projected_newly_zero_external": sorted(projected["zero_external_set"] - base["zero_external_set"]),
        "projected_newly_zero_mathlib": sorted(projected["zero_mathlib_set"] - base["zero_mathlib_set"]),
    }
    return safe_selected, meta


def _enclosing_namespaces(lines: Sequence[str]) -> list[str]:
    """The namespace each line is in, so that `main` in `A` and `main` in `B` stay two theorems."""
    scopes: list[str | None] = []  # None is a section or a mutual block.
    out: list[str] = []
    for ln in lines:
        out.append(".".join(s for s in scopes if s is not None))
        m_open, m_end = _SCOPE_OPEN_RE.match(ln), _SCOPE_END_RE.match(ln)
        if m_open:
            scopes.extend(m_open.group("ns").split(".") if m_open.group("ns") else [None])
        elif m_end and scopes:
            in_section = scopes[-1] is None
            if in_section or m_end.group("name"):
                del scopes[-(1 if in_section else len(m_end.group("name").split("."))) :]
    return out


def transform_lean_assert_no_sorry(
    text: str,
    *,
    allow_transitive_caller: bool = False,
) -> TransformResult:
    """Deterministically remove `Mathlib.Util.AssertNoSorry` and upgrade to `assert_pure_kernel`.

    When `allow_transitive_caller=True`, modules that rely on a transitive `AssertNoSorry`
    import (without importing `Mathlib.Util.AssertNoSorry` directly) are also upgraded by
    rewriting `assert_no_sorry` invocations to `assert_pure_kernel` and inserting
    `import PhysProof.Util.AssertPureKernel` into the import header if absent.
    """
    had_trailing_nl = text.endswith("\n")
    lines = text.splitlines()

    first_nonempty = next((ln.strip() for ln in lines if ln.strip()), "")
    is_module = bool(_MODULE_HEADER_RE.match(first_nonempty))

    # Pass 1: discover existing imports and existing assert_pure_kernel identifiers.
    has_ans_import = False
    has_apk_import = False
    existing_apk_idents: set[tuple[str, str]] = set()
    ans_import_prefix = "import "
    namespaces = _enclosing_namespaces(lines)

    for ln, ns in zip(lines, namespaces):
        m_imp = _IMPORT_LINE_RE.match(ln.strip())
        if m_imp:
            prefix, mod = m_imp.group(1), m_imp.group(2)
            if mod == ASSERT_NO_SORRY_MOD:
                has_ans_import = True
                ans_import_prefix = prefix
            elif mod == ASSERT_PURE_KERNEL_MOD:
                has_apk_import = True
        m_apk = _ASSERT_PURE_KERNEL_LINE_RE.match(ln)
        if m_apk:
            existing_apk_idents.add((ns, m_apk.group(2)))

    if not has_ans_import and not allow_transitive_caller:
        return TransformResult(
            changed=False,
            new_text=text,
            upgraded_theorems=(),
            deduplicated_theorems=(),
            added_pure_kernel_import=False,
            removed_assert_no_sorry_import=False,
        )

    # Pass 2: upgrade/deduplicate assert_no_sorry lines.
    upgraded: list[str] = []
    deduped: list[str] = []
    body_lines: list[str] = []
    dedup_removed_after: set[int] = set()
    for ln, ns in zip(lines, namespaces):
        m_ans = _ASSERT_NO_SORRY_LINE_RE.match(ln)
        if m_ans:
            indent, ident = m_ans.group(1), m_ans.group(2)
            if (ns, ident) in existing_apk_idents:
                deduped.append(ident)
                dedup_removed_after.add(len(body_lines) - 1)
                continue
            existing_apk_idents.add((ns, ident))
            upgraded.append(ident)
            body_lines.append(f"{indent}assert_pure_kernel {ident}")
            continue
        body_lines.append(ln)

    # Pass 2b: strip any `namespace X ... end X` shell that became empty strictly because
    # Pass 2 deduplicated its `assert_no_sorry` line(s).
    if deduped:
        cleaned_body: list[str] = []
        i = 0
        n_body = len(body_lines)
        while i < n_body:
            m_open = _NAMESPACE_OPEN_RE.match(body_lines[i])
            if m_open:
                ns_name = m_open.group(1)
                j = i + 1
                while j < n_body and not body_lines[j].strip():
                    j += 1
                m_end = _NAMESPACE_END_RE.match(body_lines[j]) if j < n_body else None
                if m_end and m_end.group(1) == ns_name and any(k in dedup_removed_after for k in range(i, j)):
                    # Skip the newly emptied namespace shell and at most one trailing blank line.
                    i = j + 1
                    if i < n_body and not body_lines[i].strip() and (not cleaned_body or not cleaned_body[-1].strip()):
                        i += 1
                    continue
            cleaned_body.append(body_lines[i])
            i += 1
        body_lines = cleaned_body

    if not has_ans_import and not upgraded and not deduped:
        # Still check for unparsed assert_no_sorry tokens on transitive callers (fail closed).
        for ln in body_lines:
            stripped = ln.strip()
            if stripped.startswith("--") or stripped.startswith("/-"):
                continue
            if _ASSERT_NO_SORRY_TOKEN_RE.search(stripped):
                return TransformResult(
                    changed=False,
                    new_text=text,
                    upgraded_theorems=(),
                    deduplicated_theorems=(),
                    added_pure_kernel_import=False,
                    removed_assert_no_sorry_import=False,
                    error=f"unparsed_assert_no_sorry_token:{stripped[:80]}",
                )
        return TransformResult(
            changed=False,
            new_text=text,
            upgraded_theorems=(),
            deduplicated_theorems=(),
            added_pure_kernel_import=False,
            removed_assert_no_sorry_import=False,
        )

    need_apk_import = bool(upgraded or existing_apk_idents) and not has_apk_import

    # Pass 3: update import block (drop Mathlib.Util.AssertNoSorry, insert AssertPureKernel if needed).
    new_lines: list[str] = []
    inserted_apk = False
    removed_ans = False
    remaining_imports = 0
    last_import_idx = -1

    for ln in body_lines:
        m_imp = _IMPORT_LINE_RE.match(ln.strip())
        if m_imp and m_imp.group(2) == ASSERT_NO_SORRY_MOD:
            removed_ans = True
            if need_apk_import and not inserted_apk:
                imp_prefix = "public meta import " if is_module else ans_import_prefix
                new_lines.append(f"{imp_prefix}{ASSERT_PURE_KERNEL_MOD}")
                inserted_apk = True
                remaining_imports += 1
                last_import_idx = len(new_lines) - 1
            continue
        if m_imp:
            remaining_imports += 1
            last_import_idx = len(new_lines)
        new_lines.append(ln)

    # Transitive callers lack `import Mathlib.Util.AssertNoSorry`; insert AssertPureKernel cleanly.
    if need_apk_import and not inserted_apk:
        imp_line = f"{'public meta import ' if is_module else 'import '}{ASSERT_PURE_KERNEL_MOD}"
        if last_import_idx >= 0:
            new_lines.insert(last_import_idx + 1, imp_line)
        elif is_module:
            idx = next((i for i, ln in enumerate(new_lines) if _MODULE_HEADER_RE.match(ln.strip())), 0)
            new_lines.insert(idx + 1, "")
            new_lines.insert(idx + 2, imp_line)
        else:
            new_lines.insert(0, imp_line)
        inserted_apk = True
        remaining_imports += 1

    # If removing an unused AssertNoSorry left zero imports at all, add `import Init`
    # so the mandatory `/-! Title — Summary. -/` module docstring remains strictly below an import.
    if removed_ans and remaining_imports == 0:
        init_line = "public import Init" if is_module else "import Init"
        if is_module:
            # Insert right after `module` line (and optional blank line).
            idx = next((i for i, ln in enumerate(new_lines) if _MODULE_HEADER_RE.match(ln.strip())), 0)
            new_lines.insert(idx + 1, "")
            new_lines.insert(idx + 2, init_line)
        else:
            new_lines.insert(0, init_line)

    # Clean leading blank lines introduced if the first import line was dropped.
    while new_lines and not new_lines[0].strip():
        new_lines.pop(0)

    out_text = "\n".join(new_lines) + ("\n" if had_trailing_nl else "")

    # Fail closed if any unparsed `assert_no_sorry` token remains outside comments/strings.
    for ln in new_lines:
        stripped = ln.strip()
        if stripped.startswith("--") or stripped.startswith("/-"):
            continue
        if _ASSERT_NO_SORRY_TOKEN_RE.search(stripped):
            return TransformResult(
                changed=False,
                new_text=text,
                upgraded_theorems=(),
                deduplicated_theorems=(),
                added_pure_kernel_import=False,
                removed_assert_no_sorry_import=False,
                error=f"unparsed_assert_no_sorry_token:{stripped[:80]}",
            )

    return TransformResult(
        changed=(out_text != text),
        new_text=out_text,
        upgraded_theorems=tuple(upgraded),
        deduplicated_theorems=tuple(deduped),
        added_pure_kernel_import=inserted_apk,
        removed_assert_no_sorry_import=removed_ans,
    )


def prepare_isolated_worktree(
    *,
    source_repo: Path,
    worktree_dir: Path,
    branch: str = DEFAULT_BRANCH,
    origin_url: str | None = None,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Ensure an isolated clone exists at `worktree_dir` on rolling `branch` synced to `origin/main`."""
    _validate_isolated_worktree(source_repo, worktree_dir)
    if not (source_repo / "PhysProof.lean").is_file():
        raise PurityGraduationError("source_repo does not appear to be PhysProof (missing PhysProof.lean)")

    resolved_origin = origin_url
    if not resolved_origin:
        orig_p = _run_git(source_repo, ["remote", "get-url", "origin"], check=False, runner_fn=runner_fn)
        if orig_p.returncode == 0 and orig_p.stdout.strip():
            resolved_origin = orig_p.stdout.strip()

    cloned_now = False
    if not (worktree_dir / ".git").exists():
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)
        if worktree_dir.exists() and (not worktree_dir.is_dir() or any(worktree_dir.iterdir())):
            raise PurityGraduationError(
                "worktree_dir already holds files and is not a git checkout; choose an empty or new folder"
            )
        proc = runner_fn(
            ["git", "clone", "--no-hardlinks", str(source_repo), str(worktree_dir)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise PurityGraduationError(f"git clone failed: {_scrub_public_text((proc.stderr or proc.stdout)[:240])}")
        # Point origin to canonical upstream URL if source_repo has one (keeps local test repos offline).
        if resolved_origin:
            _run_git(worktree_dir, ["remote", "set-url", "origin", resolved_origin], runner_fn=runner_fn)
        cloned_now = True

    # Inherit safe first-name-only git identity (prefer source repo config, fallback to noreply).
    name_p = _run_git(source_repo, ["config", "user.name"], check=False, runner_fn=runner_fn)
    email_p = _run_git(source_repo, ["config", "user.email"], check=False, runner_fn=runner_fn)
    author_name = (name_p.stdout.strip() if name_p.returncode == 0 else "") or DEFAULT_GIT_AUTHOR_NAME
    author_email = (email_p.stdout.strip() if email_p.returncode == 0 else "") or DEFAULT_GIT_AUTHOR_EMAIL
    if not author_email.endswith("@users.noreply.github.com"):
        author_email = DEFAULT_GIT_AUTHOR_EMAIL
    _run_git(worktree_dir, ["config", "user.name", author_name], runner_fn=runner_fn)
    _run_git(worktree_dir, ["config", "user.email", author_email], runner_fn=runner_fn)

    # Clean any interrupted working tree state.
    _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
    _run_git(worktree_dir, ["clean", "-fd"], runner_fn=runner_fn)

    # Read-only fetch from origin/main (fallback to local source_repo main if offline).
    fetch_ok = False
    fetch_p = _run_git(worktree_dir, ["fetch", "origin", "main"], check=False, timeout=90, runner_fn=runner_fn)
    if fetch_p.returncode == 0:
        fetch_ok = True
        base_ref = "origin/main"
    else:
        src_p = _run_git(worktree_dir, ["fetch", str(source_repo), "main:refs/remotes/origin/main"], check=False, timeout=60, runner_fn=runner_fn)
        base_ref = "origin/main" if src_p.returncode == 0 else "HEAD"

    base_sha = _run_git(worktree_dir, ["rev-parse", base_ref], runner_fn=runner_fn).stdout.strip()

    # Check whether rolling branch already exists with unmerged nightly commits.
    branch_exists = _run_git(worktree_dir, ["rev-parse", "--verify", f"refs/heads/{branch}"], check=False, runner_fn=runner_fn).returncode == 0
    rebased = False
    archived_branch: str | None = None

    if not branch_exists:
        _run_git(worktree_dir, ["checkout", "-B", branch, base_ref], runner_fn=runner_fn)
    else:
        ahead_p = _run_git(worktree_dir, ["rev-list", "--count", f"{base_ref}..{branch}"], check=False, runner_fn=runner_fn)
        ahead = int(ahead_p.stdout.strip()) if ahead_p.returncode == 0 and ahead_p.stdout.strip().isdigit() else 0
        if ahead == 0:
            _run_git(worktree_dir, ["checkout", "-B", branch, base_ref], runner_fn=runner_fn)
        else:
            _run_git(worktree_dir, ["checkout", branch], runner_fn=runner_fn)
            rb = _run_git(worktree_dir, ["rebase", base_ref], check=False, runner_fn=runner_fn)
            if rb.returncode == 0:
                rebased = True
            else:
                _run_git(worktree_dir, ["rebase", "--abort"], check=False, runner_fn=runner_fn)
                stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
                short_old = _run_git(worktree_dir, ["rev-parse", "--short", branch], runner_fn=runner_fn).stdout.strip()
                archived_branch = f"nightly/purity-archive-{stamp}-{short_old}"
                _run_git(worktree_dir, ["branch", "-f", archived_branch, branch], runner_fn=runner_fn)
                _run_git(worktree_dir, ["checkout", "-B", branch, base_ref], runner_fn=runner_fn)

    head_sha = _run_git(worktree_dir, ["rev-parse", "HEAD"], runner_fn=runner_fn).stdout.strip()
    ahead_after = _run_git(worktree_dir, ["rev-list", "--count", f"{base_ref}..HEAD"], check=False, runner_fn=runner_fn)
    commits_ahead = int(ahead_after.stdout.strip()) if ahead_after.returncode == 0 and ahead_after.stdout.strip().isdigit() else 0

    return {
        "worktree_label": worktree_dir.name,
        "branch": branch,
        "cloned_now": cloned_now,
        "fetch_origin_ok": fetch_ok,
        "origin_main_sha": base_sha,
        "head_sha_before": head_sha,
        "commits_ahead_before": commits_ahead,
        "rebased_onto_origin_main": rebased,
        "archived_conflicting_branch": archived_branch,
    }


def check_vma_preflight_ceiling(
    modules: dict[str, Any],
    target_modules: Sequence[str],
    *,
    external_baseline_modules: int = 0,
    ceiling: int = LINUX_VMA_PREFLIGHT_CEILING,
    vmas_per_module: int = LEAN_V437_VMAS_PER_MODULE,
) -> dict[str, Any]:
    """Fail-closed static Linux `vm.max_map_count` preflight gate (`5 * |cone| <= 55,000`).

    Estimates worst-case Lean v4.37.0 `.olean/.olean.server/.olean.private/.sig/.ir` VMA footprint
    for a target module cone before committing any vendored import expansion or root gate bundle.
    """
    visited: set[str] = set()
    ext_visited: set[str] = set()
    stack = list(target_modules)
    while stack:
        mod = stack.pop()
        if mod in visited:
            continue
        visited.add(mod)
        info = modules.get(mod)
        if info is None:
            continue
        for dep in getattr(info, "direct_imports", ()):
            if dep in modules:
                if dep not in visited:
                    stack.append(dep)
            else:
                ext_visited.add(dep)
    cone_module_count = len(visited) + len(ext_visited) + max(0, int(external_baseline_modules))
    estimated_vmas = cone_module_count * vmas_per_module
    return {
        "ok": estimated_vmas <= ceiling,
        "ceiling": ceiling,
        "vmas_per_module": vmas_per_module,
        "project_modules_in_cone": len(visited),
        "direct_external_roots_in_cone": len(ext_visited),
        "external_baseline_modules": max(0, int(external_baseline_modules)),
        "estimated_vmas": estimated_vmas,
        "headroom_vmas": ceiling - estimated_vmas,
    }


def check_module_sealing_preflight(
    worktree_dir: Path,
    sealed_rel_paths: Sequence[str],
    *,
    vendor_audit_passed: bool = False,
) -> dict[str, Any]:
    """Enforce Council CNL-20261220-BEA0 Tier-4 `module` sealing discipline.

    Every newly `module`-sealed file whose private proofs become invisible to downstream root
    linters MUST carry an in-file `#lint` invocation AND pass `--vendor-audit`.
    """
    missing_infile_lint: list[str] = []
    sealed_checked: list[str] = []
    for rel in sealed_rel_paths:
        p = worktree_dir / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        head_lines = [ln.strip() for ln in txt.splitlines()[:12] if ln.strip() and not ln.strip().startswith("/-")]
        if head_lines and _MODULE_HEADER_RE.match(head_lines[0]):
            sealed_checked.append(rel)
            if not _INFILE_LINT_RE.search(txt):
                missing_infile_lint.append(rel)
    errors: list[str] = []
    if sealed_checked and not vendor_audit_passed:
        errors.append("tier4_module_sealing_requires_vendor_audit")
    if missing_infile_lint:
        errors.append(f"tier4_module_missing_infile_lint: {sorted(missing_infile_lint)}")
    return {
        "ok": len(errors) == 0,
        "sealed_modules_checked": sealed_checked,
        "missing_infile_lint": sorted(missing_infile_lint),
        "vendor_audit_passed": bool(vendor_audit_passed),
        "errors": errors,
    }


def run_static_preflight(
    *,
    worktree_dir: Path,
    modules: dict[str, ModuleInfo],
    applied: Sequence[GraduationCandidate],
    build_targets: Sequence[str],
) -> dict[str, Any]:
    """Run both preflight gates on one batch before anything is built.

    Lean loads one import cone per compiled module, so each target is checked on its own. Modules
    behind an external import are not in this graph, so the estimate is a lower bound.
    """
    targets = list(dict.fromkeys([*(c.module_name for c in applied), *build_targets]))
    cones = {t: check_vma_preflight_ceiling(modules, [t]) for t in targets}
    too_big = sorted(t for t, cone in cones.items() if not cone["ok"])
    sealing = check_module_sealing_preflight(
        worktree_dir,
        [c.rel_path for c in applied if c.module_name not in modules or not modules[c.module_name].is_module_syntax],
    )
    return {
        "ok": not too_big and sealing["ok"],
        "vma_ceiling": LINUX_VMA_PREFLIGHT_CEILING,
        "max_estimated_vmas": max((cone["estimated_vmas"] for cone in cones.values()), default=0),
        "modules_over_vma_ceiling": too_big,
        "module_sealing": sealing,
    }


def run_hygiene_gate(
    *,
    worktree_dir: Path,
    hygiene_script: Path,
    changed_rel_paths: Sequence[str],
    vendor_audit: bool = False,
    python_exe: str = sys.executable,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run `check_lean_hygiene.py` on the isolated worktree (fail-closed)."""
    if not hygiene_script.is_file():
        return {"ok": False, "error": "hygiene_script_not_found", "returncode": 2}

    cmd = [
        python_exe,
        "-X",
        "utf8",
        str(hygiene_script),
        "--physproof-dir",
        str(worktree_dir),
    ]
    if vendor_audit:
        cmd.append("--vendor-audit")
    if changed_rel_paths:
        cmd.extend(["--check-immutable-paths", *changed_rel_paths])

    proc = runner_fn(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    tail = _scrub_public_text(((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-500:])
    return {
        "ok": proc.returncode == 0,
        "returncode": int(proc.returncode),
        "summary_tail": tail,
    }


def _load_rejected_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("entries"), dict):
            return dict(doc["entries"])
    except (OSError, ValueError):
        pass
    return {}


def _save_rejected_cache(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "physproof-purity-rejected-cache/v1",
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entries": entries,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_u1_expiry_drain(
    slots: Sequence[Any],
    *,
    requested_slot: str,
    base_batch_size: int,
    cu_gate_ok: bool,
    threshold_cu: float = DEFAULT_EXPIRY_DRAIN_THRESHOLD_CU,
    drain_batch_size: int = DEFAULT_EXPIRY_DRAIN_BATCH_SIZE,
) -> dict[str, Any]:
    """Activate bounded U1 Expiry-Drain Mode when expiring 45d CU > threshold and U1 is idle."""
    u1_slot = None
    for s in slots:
        raw_slot = str(getattr(s, "slot", "") or "").strip().lower()
        badge = str(getattr(s, "badge", "") or "").strip().upper()
        if raw_slot == "u1" or badge == "U1":
            u1_slot = s
            break

    exp_45d = float(getattr(u1_slot, "expiring_45d_cu", 0.0) or 0.0) if u1_slot is not None else 0.0
    days_left = getattr(u1_slot, "days_until_next_expiry", None) if u1_slot is not None else None
    u1_auth = bool(getattr(u1_slot, "authenticated", False)) if u1_slot is not None else False
    active_sess = getattr(u1_slot, "active_sessions", ()) if u1_slot is not None else ()
    u1_active_count = (
        len(active_sess)
        if isinstance(active_sess, (list, tuple, set, frozenset))
        else int(getattr(u1_slot, "active_sessions_count", 0) or 0)
    )

    enabled = (
        bool(cu_gate_ok)
        and u1_auth
        and u1_active_count == 0
        and threshold_cu > 0.0
        and exp_45d > threshold_cu
        and drain_batch_size > base_batch_size
        and requested_slot in ("auto", "u1")
    )
    if not cu_gate_ok:
        reason = "cu_floor_blocked"
    elif drain_batch_size <= base_batch_size or threshold_cu <= 0.0:
        reason = "disabled_by_config"
    elif requested_slot not in ("auto", "u1"):
        reason = f"pinned_non_u1_slot:{requested_slot}"
    elif not u1_auth:
        reason = "u1_unauthenticated"
    elif u1_active_count > 0:
        reason = f"u1_busy:{u1_active_count}_active"
    elif exp_45d <= threshold_cu:
        reason = "u1_expiring_below_threshold"
    else:
        reason = "u1_expiring_45d_surplus_idle"

    return {
        "active": enabled,
        "reason": reason,
        "requested_slot": requested_slot,
        "effective_slot": "u1" if enabled else requested_slot,
        "base_batch_size": int(base_batch_size),
        "effective_batch_size": int(drain_batch_size if enabled else base_batch_size),
        "threshold_cu": round(float(threshold_cu), 2),
        "u1_expiring_45d_cu": round(exp_45d, 2),
        "u1_days_until_next_expiry": days_left,
        "u1_active_sessions_count": int(u1_active_count),
    }


def resolve_colab_slot(slots: Sequence[Any], requested_slot: str) -> str:
    """Turn `auto` into one signed-in slot for the whole run.

    `physproof-colab` only knows `u1`/`u2`/`u3`, and build, check and stop are separate processes, so the
    slot has to be fixed once here or teardown could target a different account than the build.
    """
    if requested_slot != "auto":
        return requested_slot
    ready = [
        s
        for s in slots
        if bool(getattr(s, "authenticated", False)) and float(getattr(s, "spendable_cu", 0.0) or 0.0) > 0.0
    ]
    if not ready:
        return DEFAULT_SLOT
    # Idle first, then the CU that expire soonest, then the largest spendable balance.
    best = min(
        ready,
        key=lambda s: (
            len(getattr(s, "active_sessions", ()) or ()),
            -float(getattr(s, "expiring_45d_cu", 0.0) or 0.0),
            -float(s.spendable_cu),
        ),
    )
    return str(best.slot).strip().lower()


def has_lean_verdict(output: str, rel_path: str | None = None) -> bool:
    """True only if Lean itself reported an error (in `rel_path`, when given).

    A non-zero exit alone also covers sign-in, network, VM and out-of-memory failures. Those say nothing
    about the source, so they must never be recorded as a kernel rejection.
    """
    for line in output.splitlines():
        m = _LEAN_ERROR_RE.search(line)
        if not m or _LEAN_MISSING_DEP_RE.search(line):
            continue
        found = m.group("lean") or m.group("lake")
        # The Colab checkout is itself named PhysProof, so absolute paths repeat the prefix.
        if rel_path is None or found == rel_path or found.endswith("/" + rel_path):
            return True
    return False


def check_cu_floor(slots: Sequence[Any]) -> dict[str, Any]:
    """Verify the combined Tri-Ultra CU balance and the U1 floor before Colab launch.

    The floor of the slot that a run really uses is checked by `reserve_floor_violations`.
    """
    pool_rows: list[dict[str, Any]] = []
    total_cu = 0.0
    u1_cu = 0.0
    for s in slots:
        bal = float(getattr(s, "balance_cu", 0.0))
        raw_slot = str(getattr(s, "slot", "") or "").strip().lower()
        pool = str(getattr(s, "badge", "") or raw_slot.upper())
        auth = bool(getattr(s, "authenticated", False))
        active_sess = getattr(s, "active_sessions", ())
        active = len(active_sess) if isinstance(active_sess, (list, tuple, set, frozenset)) else int(getattr(s, "active_sessions_count", 0))
        total_cu += bal
        if pool == "U1" or raw_slot == "u1":
            u1_cu = bal
        pool_rows.append(
            {
                "compute_pool": pool,
                "authenticated": auth,
                "balance_cu": round(bal, 2),
                "spendable_cu": round(float(getattr(s, "spendable_cu", 0.0)), 2),
                "active_sessions_count": active,
            }
        )
    ok = (total_cu >= TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU) and (u1_cu >= PER_SLOT_RESERVE_FLOOR_CU["u1"])
    return {
        "ok": ok,
        "total_cu": round(total_cu, 2),
        "fleet_floor_cu": TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
        "u1_cu": round(u1_cu, 2),
        "u1_floor_cu": PER_SLOT_RESERVE_FLOOR_CU["u1"],
        "pools": pool_rows,
    }


def run_colab_kernel_verification(
    *,
    worktree_dir: Path,
    colab_script: Path,
    slot: str,
    session: str,
    edited_candidates: Sequence[GraduationCandidate],
    build_targets: Sequence[str],
    modules: dict[str, ModuleInfo] | None = None,
    max_minutes: int = DEFAULT_MAX_MINUTES,
    python_exe: str = sys.executable,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Compile and verify the edited batch on Google Colab High-RAM CPU with guaranteed teardown."""
    safe_session = _validate_session_name(session)
    if not colab_script.is_file():
        return {
            "ok": False,
            "error": "physproof_colab_script_not_found",
            "verified_modules": [],
            "rejected_modules": [],
            "unverified_modules": [],
            "colab_stopped": False,
        }

    base_cmd = [
        python_exe,
        "-X",
        "utf8",
        str(colab_script),
        "--slot",
        slot,
        "-s",
        safe_session,
        "--repo",
        str(worktree_dir),
        "--no-gcs-cache",
    ]

    machine = PaidSession(slot=slot, name=safe_session, runner=runner_fn)
    machine.adopt(start_unclear=True)
    t0 = time.monotonic()
    colab_started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    verified: list[GraduationCandidate] = []
    rejected: list[dict[str, str]] = []
    unverified: list[dict[str, str]] = []  # Reverted without a Lean verdict; never cached as rejected.
    build_stdout_tail = ""
    bisected = False
    lean_error_elsewhere = False  # The final build failed, but in none of the edited files.
    timed_out = False
    timeout_detail: str | None = None
    colab_stopped = False
    wake_lock_held = False
    wake_lock_acquired_utc: str | None = None
    wake_lock_released_utc: str | None = None
    stop_rc: int | None = None

    def _exc_tail(exc: subprocess.TimeoutExpired) -> str:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return _scrub_public_text((out_s + "\n" + err_s).strip()[-800:])

    try:
        with _windows_system_wake_lock() as _held:
            wake_lock_held = bool(_held)
            if wake_lock_held:
                wake_lock_acquired_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Step 1: Try full batch build first (fast path — single sync + single lake build).
            batch_cmd = [
                *base_cmd,
                "build",
                "--no-save-cache",
                "--max-minutes",
                str(max_minutes),
                *build_targets,
            ]
            batch_timeout_s = max(300, max_minutes * 60 + 180)
            try:
                p_batch = runner_fn(
                    batch_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=batch_timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                timeout_detail = f"batch_build_timeout_{batch_timeout_s}s"
                build_stdout_tail = _exc_tail(exc) or timeout_detail
                for c in edited_candidates:
                    _run_git(worktree_dir, ["checkout", "--", c.rel_path], check=False, runner_fn=runner_fn)
                p_batch = None

            if p_batch is None:
                pass
            else:
                combined = ((p_batch.stdout or "") + "\n" + (p_batch.stderr or "")).strip()
                build_stdout_tail = _scrub_public_text(combined[-800:])

                if p_batch.returncode == 0:
                    verified = list(edited_candidates)
                elif len(edited_candidates) == 1:
                    c = edited_candidates[0]
                    _run_git(worktree_dir, ["checkout", "--", c.rel_path], runner_fn=runner_fn)
                    own_verdict = has_lean_verdict(combined, c.rel_path)
                    lean_error_elsewhere = has_lean_verdict(combined) and not own_verdict
                    (rejected if own_verdict else unverified).append(
                        {
                            "module": c.module_name,
                            "rel_path": c.rel_path,
                            "sha256": c.sha256,
                            "reason": _scrub_public_text(combined[-300:]) or f"colab_build_rc_{p_batch.returncode}",
                        }
                    )
                else:
                    # Step 2: Per-file bisection on the already-booted Colab VM (zero extra boot overhead).
                    bisected = True
                    passing: list[GraduationCandidate] = []
                    colab_down = False
                    for c in edited_candidates:
                        if colab_down:
                            _run_git(worktree_dir, ["checkout", "--", c.rel_path], runner_fn=runner_fn)
                            unverified.append(
                                {
                                    "module": c.module_name,
                                    "rel_path": c.rel_path,
                                    "sha256": c.sha256,
                                    "reason": "not_checked:colab_unavailable",
                                }
                            )
                            continue
                        chk_cmd = [*base_cmd, "check", "--no-sync", c.rel_path]
                        try:
                            p_chk = runner_fn(
                                chk_cmd,
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=900,
                                check=False,
                            )
                        except subprocess.TimeoutExpired as exc:
                            timed_out = True
                            timeout_detail = f"bisect_check_timeout_{c.module_name}"
                            build_stdout_tail = _exc_tail(exc) or timeout_detail
                            _run_git(worktree_dir, ["checkout", "--", c.rel_path], check=False, runner_fn=runner_fn)
                            unverified.append(
                                {
                                    "module": c.module_name,
                                    "rel_path": c.rel_path,
                                    "sha256": c.sha256,
                                    "reason": "not_checked:check_timeout",
                                }
                            )
                            continue
                        if p_chk.returncode == 0:
                            passing.append(c)
                        else:
                            chk_out = ((p_chk.stdout or "") + "\n" + (p_chk.stderr or "")).strip()
                            chk_err = _scrub_public_text(chk_out[-300:])
                            chk_verdict = has_lean_verdict(chk_out, c.rel_path)
                            # Neither the batch nor this check reached Lean: Colab is down, so stop trying.
                            colab_down = not (chk_verdict or passing or has_lean_verdict(combined))
                            _run_git(worktree_dir, ["checkout", "--", c.rel_path], runner_fn=runner_fn)
                            (rejected if chk_verdict else unverified).append(
                                {
                                    "module": c.module_name,
                                    "rel_path": c.rel_path,
                                    "sha256": c.sha256,
                                    "reason": chk_err or f"colab_check_rc_{p_chk.returncode}",
                                }
                            )

                    # Enforce co-graduation atomicity: if a transitive caller fails, revert its parent(s) too.
                    passing_names = {c.module_name for c in passing}
                    rejected_names = {r["module"] for r in rejected}
                    atomic_passing: list[GraduationCandidate] = []
                    for c in passing:
                        if c.role == "direct_importer" and c.required_co_callers:
                            missing = [rc for rc in c.required_co_callers if rc not in passing_names]
                            if missing:
                                _run_git(worktree_dir, ["checkout", "--", c.rel_path], check=False, runner_fn=runner_fn)
                                caller_rejected = any(rc in rejected_names for rc in missing)
                                why = "co_graduated_caller_rejected" if caller_rejected else "co_graduated_caller_unverified"
                                (rejected if caller_rejected else unverified).append(
                                    {
                                        "module": c.module_name,
                                        "rel_path": c.rel_path,
                                        "sha256": c.sha256,
                                        "reason": f"{why}:{','.join(missing[:3])}",
                                    }
                                )
                                continue
                        atomic_passing.append(c)
                    passing = atomic_passing

                    # Re-verify the clean passing subset + its reverse dependents with a fresh sync + lake build.
                    if passing:
                        sub_targets = _collect_build_targets(
                            passing,
                            modules=modules,
                            max_rdeps=DEFAULT_MAX_REVERSE_DEPS_TO_BUILD,
                        )
                        try:
                            p_sub = runner_fn(
                                [*base_cmd, "build", "--no-save-cache", "--max-minutes", str(max_minutes), *sub_targets],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=batch_timeout_s,
                                check=False,
                            )
                        except subprocess.TimeoutExpired as exc:
                            timed_out = True
                            timeout_detail = f"subset_build_timeout_{batch_timeout_s}s"
                            build_stdout_tail = _exc_tail(exc) or timeout_detail
                            for c in passing:
                                _run_git(worktree_dir, ["checkout", "--", c.rel_path], check=False, runner_fn=runner_fn)
                            p_sub = None
                        if p_sub is not None:
                            sub_out = ((p_sub.stdout or "") + "\n" + (p_sub.stderr or "")).strip()
                            build_stdout_tail = _scrub_public_text(sub_out[-800:])
                            if p_sub.returncode == 0:
                                verified = passing
                            else:
                                # Fail closed: revert all remaining files if subset build still fails.
                                # Each file passed its own check, so only an error in the file itself rejects it.
                                sub_rejected = {c.rel_path for c in passing if has_lean_verdict(sub_out, c.rel_path)}
                                lean_error_elsewhere = has_lean_verdict(sub_out) and not sub_rejected
                                for c in passing:
                                    _run_git(worktree_dir, ["checkout", "--", c.rel_path], runner_fn=runner_fn)
                                    (rejected if c.rel_path in sub_rejected else unverified).append(
                                        {
                                            "module": c.module_name,
                                            "rel_path": c.rel_path,
                                            "sha256": c.sha256,
                                            "reason": f"subset_build_failed_rc_{p_sub.returncode}",
                                        }
                                    )
    finally:
        if wake_lock_held:
            wake_lock_released_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Mandatory fail-safe teardown: always stop our dedicated exp-* session.
        try:
            p_stop = runner_fn(
                [*base_cmd, "stop"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=False,
            )
            stop_rc = int(p_stop.returncode)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(f"[purity] stop: {type(exc).__name__}", file=sys.stderr, flush=True)
        colab_stopped = stop_rc == 0 and not timed_out
        if not colab_stopped:
            # Ask the client itself, which also shows a machine that is already gone.
            stopped = machine.stop()
            colab_stopped = stopped.confirmed
            if not colab_stopped:
                print(machine.warning(stopped), file=sys.stderr, flush=True)

    colab_finished_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "ok": len(verified) > 0 and colab_stopped,
        "kernel_verified": len(verified) > 0,
        "slot": slot.upper(),
        "session": safe_session,
        "colab_started_utc": colab_started_utc,
        "colab_finished_utc": colab_finished_utc,
        "targets_requested": list(build_targets),
        "verified_modules": [c.module_name for c in verified],
        "verified_rel_paths": [c.rel_path for c in verified],
        "rejected_modules": rejected,
        "unverified_modules": unverified,
        "bisected": bisected,
        "lean_error_elsewhere": lean_error_elsewhere,
        "timed_out": timed_out,
        "timeout_detail": timeout_detail,
        "elapsed_s": elapsed_s,
        "est_cu_burned": round((elapsed_s / 3600.0) * 0.26, 4),
        "colab_stopped": colab_stopped,
        "wake_lock_held": wake_lock_held,
        "wake_lock_acquired_utc": wake_lock_acquired_utc,
        "wake_lock_released_utc": wake_lock_released_utc,
        "stop_returncode": stop_rc,
        "build_log_tail": build_stdout_tail,
    }


def _project_cone_exceeds(
    modules: dict[str, ModuleInfo],
    root: str,
    limit: int,
) -> bool:
    visited: set[str] = set()
    stack = [root]
    while stack:
        mod = stack.pop()
        if mod in visited:
            continue
        visited.add(mod)
        if len(visited) > limit:
            return True
        info = modules.get(mod)
        if info is None:
            continue
        for dep in info.direct_imports:
            if dep in modules and dep not in visited:
                stack.append(dep)
    return False


def _is_umbrella_reverse_dep(
    mod_name: str,
    modules: dict[str, ModuleInfo] | None = None,
    *,
    max_direct_imports: int = MAX_RDEP_DIRECT_IMPORTS,
    max_project_cone: int = MAX_RDEP_PROJECT_CONE,
) -> bool:
    """Exclude monolithic aggregator targets whose import cones blow up bounded Colab builds."""
    if not mod_name or mod_name in UMBRELLA_TARGET_EXCLUSIONS:
        return True
    if any(mod_name.startswith(pfx) for pfx in UMBRELLA_TARGET_PREFIXES):
        return True
    if modules is not None and mod_name in modules:
        if len(modules[mod_name].direct_imports) > max_direct_imports:
            return True
        if _project_cone_exceeds(modules, mod_name, max_project_cone):
            return True
    return False


def _collect_build_targets(
    candidates: Sequence[GraduationCandidate],
    *,
    newly_unlocked: Sequence[str] = (),
    modules: dict[str, ModuleInfo] | None = None,
    max_rdeps: int = DEFAULT_MAX_REVERSE_DEPS_TO_BUILD,
) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _add(m: str) -> None:
        if m and m not in seen and m != "PhysProof.All":
            seen.add(m)
            targets.append(m)

    for c in candidates:
        _add(c.module_name)
    for m in newly_unlocked:
        _add(m)
    rdep_added = 0
    for c in candidates:
        for rd in c.direct_reverse_deps:
            if rdep_added >= max_rdeps:
                break
            if rd not in seen and not _is_umbrella_reverse_dep(rd, modules):
                _add(rd)
                rdep_added += 1
    return targets


def emit_graduation_telemetry(
    *,
    report: dict[str, Any],
    endpoint: str = DEFAULT_LIVE_ENDPOINT,
    token: str | None = None,
    session_id: str | None = None,
    dry_run: bool = False,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_s: int = 15,
) -> dict[str, Any]:
    """Emit zero-PII `room=engine` telemetry describing tonight's purity graduation pass."""
    sid = session_id or f"purity-grad-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d')}"
    ts_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)

    verified_mods = list(report.get("verified_modules") or [])
    unlocked_ext = list(report.get("newly_zero_external") or [])
    unlocked_ml = list(report.get("newly_zero_mathlib") or [])
    lead = verified_mods[0] if verified_mods else (
        (report.get("selected_candidates") or [{}])[0].get("module_name", "PhysProof.All")
    )

    events: list[dict[str, Any]] = [
        {
            "kind": "status",
            "module": lead,
            "ts": ts_ms,
            "text": (
                f"[PURITY-WORKER|mode={report.get('mode')}] status={report.get('status')} "
                f"verified={len(verified_mods)} newly_zero_ext={len(unlocked_ext)} "
                f"newly_zero_ml={len(unlocked_ml)} branch={report.get('branch')}"
            ),
        }
    ]
    for idx, mod in enumerate(verified_mods[:10], start=1):
        events.append(
            {
                "kind": "lean",
                "module": mod,
                "ts": ts_ms + idx,
                "text": (
                    f"[GRADUATED] {mod} upgraded Mathlib.Util.AssertNoSorry -> "
                    f"PhysProof.Util.AssertPureKernel (Colab Lean v4.37.0 PASS)"
                ),
            }
        )
    if unlocked_ext:
        events.append(
            {
                "kind": "status",
                "module": lead,
                "ts": ts_ms + len(events) + 1,
                "text": (
                    f"[ZERO-EXTERNAL-UNLOCK] +{len(unlocked_ext)} true zero-external module(s): "
                    + ", ".join(unlocked_ext[:8])
                ),
            }
        )

    if len(events) > MAX_INGEST_ROWS:
        events = events[:MAX_INGEST_ROWS]

    batch = {
        "session_id": sid,
        "active": False,
        "active_module": lead,
        "model": "PurityGraduationWorker",
        "events": events,
    }
    encoded = json.dumps(batch, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_INGEST_BYTES:
        raise PurityGraduationError("Telemetry batch exceeds 256 KiB limit")
    _assert_clean_public_json(encoded, context="purity_graduation_telemetry")

    if dry_run:
        url, headers = build_engine_room_url_and_headers(endpoint, token=None)
        return {
            "ok": True,
            "dry_run": True,
            "room": "engine",
            "url": url,
            "session_id": sid,
            "event_count": len(events),
            "payload_bytes": len(encoded.encode("utf-8")),
        }

    resolved_token = token.strip() if isinstance(token, str) and token.strip() else resolve_engine_ingest_token()
    url, headers = build_engine_room_url_and_headers(endpoint, resolved_token)
    req = urllib.request.Request(url, data=encoded.encode("utf-8"), method="POST", headers=headers)
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:240]
        raise PurityGraduationError(f"room=engine ingest HTTP {exc.code}: {_redact_secrets(body)}") from None
    except Exception as exc:
        raise PurityGraduationError(f"room=engine ingest network error: {_redact_secrets(str(exc)[:240])}") from None

    return {
        "ok": True,
        "dry_run": False,
        "room": "engine",
        "url": url,
        "session_id": sid,
        "event_count": len(events),
        "payload_bytes": len(encoded.encode("utf-8")),
        "response": parsed,
    }


def push_nightly_branch(
    *,
    worktree_dir: Path,
    source_repo: Path,
    branch: str,
    remote: str,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Safely push a verified `nightly/*` branch to a mirror remote (e.g. `zima`). NEVER pushes `main`."""
    clean_remote = (remote or "").strip()
    if not clean_remote:
        return {"ok": False, "skipped": True, "remote": "", "branch": branch, "pushed_to_main": False}
    if branch in ("main", "master") or not branch.startswith("nightly/"):
        raise PurityGraduationError(
            f"Refusing to push branch {branch!r}: only isolated `nightly/*` branches may be pushed (never main)"
        )
    has_rem = _run_git(worktree_dir, ["remote", "get-url", clean_remote], check=False, runner_fn=runner_fn)
    if has_rem.returncode != 0:
        src_rem = _run_git(source_repo, ["remote", "get-url", clean_remote], check=False, runner_fn=runner_fn)
        rem_url = (src_rem.stdout or "").strip()
        if src_rem.returncode != 0 or not rem_url:
            return {
                "ok": False,
                "remote": clean_remote,
                "branch": branch,
                "pushed_to_main": False,
                "error": f"remote {clean_remote!r} not configured on source_repo",
            }
        _run_git(worktree_dir, ["remote", "add", clean_remote, rem_url], check=False, runner_fn=runner_fn)

    # No fetch here: the tracking ref is what our last push left there, and --force-with-lease compares
    # the remote with it. A fetch would accept commits of somebody else, and the push would drop them.
    p = _run_git(
        worktree_dir,
        ["push", "--force-with-lease", clean_remote, f"HEAD:refs/heads/{branch}"],
        check=False,
        timeout=60,
        runner_fn=runner_fn,
    )
    detail = _scrub_public_text(((p.stdout or "") + "\n" + (p.stderr or "")).strip()[-240:])
    return {
        "ok": p.returncode == 0,
        "remote": clean_remote,
        "branch": branch,
        "pushed_to_main": False,
        "returncode": int(p.returncode),
        "detail": detail,
    }


def render_morning_digest_markdown(report: dict[str, Any]) -> str:
    """Render a concise zero-PII Markdown digest for morning review."""
    before = report.get("frontier_before") or {}
    after = report.get("frontier_after") or {}
    colab = report.get("colab_verification") or {}
    lines = [
        f"# PhysProof Overnight Purity Graduation Digest ({report.get('generated_utc', '')})",
        "",
        f"- **Status:** `{report.get('status')}` (`mode={report.get('mode')}`, `kernel_verified={bool(report.get('kernel_verified'))}`)",
        f"- **Isolated Branch:** `{report.get('branch')}` · Commit: `{report.get('commit_sha') or 'none'}` (`pushed_to_main=false`, live checkout untouched)",
        f"- **True Zero-External Modules:** `{before.get('true_zero_external', '?')} -> {after.get('true_zero_external', '?')}` (`+{len(report.get('newly_zero_external') or [])}`)",
        f"- **Zero-Mathlib Modules:** `{before.get('zero_mathlib', '?')} -> {after.get('zero_mathlib', '?')}` (`+{len(report.get('newly_zero_mathlib') or [])}`)",
    ]
    if colab:
        lines.append(
            f"- **Colab Verification:** slot `{colab.get('slot')}` · session `{colab.get('session')}` · "
            f"`elapsed={colab.get('elapsed_s')}s` · `est_cu={colab.get('est_cu_burned')} CU` · `stopped={colab.get('colab_stopped')}`"
        )
    bpush = report.get("branch_push") or {}
    if bpush and not bpush.get("skipped"):
        lines.append(
            f"- **Nightly Branch Mirror:** `{bpush.get('remote')}/{bpush.get('branch')}` · `ok={bool(bpush.get('ok'))}` (`pushed_to_main=false`)"
        )
    drain = report.get("expiry_drain") or {}
    if drain.get("active"):
        lines.append(
            f"- **U1 Expiry-Drain Mode:** `ACTIVE` (`u1_expiring_45d={drain.get('u1_expiring_45d_cu')} CU` > "
            f"`{drain.get('threshold_cu')} CU`, `batch_size={drain.get('base_batch_size')} -> {drain.get('effective_batch_size')}`, slot `u1`)"
        )
    verified = report.get("verified_modules") or []
    if verified:
        lines.extend(["", "## Kernel-Verified Edited Modules"])
        for m in verified:
            lines.append(f"- `{m}`")
    unlocked = report.get("newly_zero_external") or []
    if unlocked:
        lines.extend(["", "## Newly Unlocked True Zero-External Modules"])
        for m in unlocked:
            lines.append(f"- `{m}`")
    rejected = report.get("rejected_modules") or []
    if rejected:
        lines.extend(["", "## Rejected / Reverted Modules (Fail-Closed)"])
        for r in rejected:
            lines.append(f"- `{r.get('module')}`: {r.get('reason', 'unknown')[:140]}")
    unverified = report.get("unverified_modules") or []
    if unverified:
        lines.extend(["", "## Not Checked (No Lean Verdict; Will Be Retried)"])
        for r in unverified:
            lines.append(f"- `{r.get('module')}`: {r.get('reason', 'unknown')[:140]}")
    if report.get("diff_stat"):
        lines.extend(["", "## Diff Summary", "```text", str(report["diff_stat"]).strip(), "```"])
    return "\n".join(lines) + "\n"


def run_purity_graduation(
    *,
    source_repo: Path,
    worktree_dir: Path,
    hygiene_script: Path,
    colab_script: Path,
    rejected_cache_path: Path,
    branch: str = DEFAULT_BRANCH,
    slot: str = DEFAULT_SLOT,
    session: str = DEFAULT_SESSION,
    batch_size: int = DEFAULT_BATCH_SIZE,
    allow_co_graduation: bool = True,
    expiry_drain_batch_size: int = DEFAULT_EXPIRY_DRAIN_BATCH_SIZE,
    expiry_drain_threshold_cu: float = DEFAULT_EXPIRY_DRAIN_THRESHOLD_CU,
    execute: bool = False,
    emit_telemetry: bool = False,
    push_branch_remote: str | None = None,
    endpoint: str = DEFAULT_LIVE_ENDPOINT,
    desk_presence_url: str = DEFAULT_DESK_PRESENCE_URL,
    max_minutes: int = DEFAULT_MAX_MINUTES,
    runner_fn: Callable[..., Any] = subprocess.run,
    slots_probe_fn: Callable[[], list[Any]] = probe_tri_ultra_slots_from_bitflux,
    desk_probe_fn: Callable[[str], Any] = probe_desk_presence,
) -> dict[str, Any]:
    """Run one bounded purity-graduation pass (dry-run or live Colab-verified execute)."""
    _validate_isolated_worktree(source_repo, worktree_dir)
    safe_session = _validate_session_name(session)
    generated_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    desk = desk_probe_fn(desk_presence_url)
    slots = slots_probe_fn()
    cu_check = check_cu_floor(slots)
    expiry_drain = evaluate_u1_expiry_drain(
        slots,
        requested_slot=slot,
        base_batch_size=batch_size,
        cu_gate_ok=bool(cu_check["ok"]),
        threshold_cu=expiry_drain_threshold_cu,
        drain_batch_size=expiry_drain_batch_size,
    )
    effective_slot = resolve_colab_slot(slots, str(expiry_drain["effective_slot"]))
    expiry_drain["effective_slot"] = effective_slot
    cu_check["violations"] = reserve_floor_violations(slots, effective_slot)
    cu_check["ok"] = cu_check["ok"] and not cu_check["violations"]
    effective_batch_size = int(expiry_drain["effective_batch_size"])

    wt_info = prepare_isolated_worktree(
        source_repo=source_repo,
        worktree_dir=worktree_dir,
        branch=branch,
        runner_fn=runner_fn,
    )

    modules_before = scan_physproof_graph(worktree_dir)
    rejected_cache = _load_rejected_cache(rejected_cache_path)
    rejected_sha_map = {k: str(v.get("sha256", "")) for k, v in rejected_cache.items() if isinstance(v, dict)}

    selected, select_meta = select_graduation_batch(
        modules_before,
        batch_size=effective_batch_size,
        rejected_sha_by_rel=rejected_sha_map,
        allow_co_graduation=allow_co_graduation,
    )

    report: dict[str, Any] = {
        "schema": SCHEMA_GRADUATION_REPORT,
        "generated_utc": generated_utc,
        "mode": "execute" if execute else "dry_run",
        "status": "NO_CANDIDATES",
        "kernel_verified": False,
        "branch": branch,
        "worktree_label": worktree_dir.name,
        "pushed_to_main": False,
        "source_repo_mutated": False,
        "worktree_prep": wt_info,
        "desk_presence": {
            "normalized_state": getattr(desk, "normalized_state", "UNKNOWN"),
            "qualification": getattr(desk, "qualification", "unknown"),
            "sleep_mode": bool(getattr(desk, "sleep_mode", False)),
            "wireless_docked": bool(getattr(desk, "wireless_docked", False)),
            "audio_muted": bool(getattr(desk, "audio_muted", False)),
            "displays_asleep": bool(getattr(desk, "displays_asleep", False)),
        },
        "cu_gate": cu_check,
        "expiry_drain": expiry_drain,
        "selection_meta": select_meta,
        "frontier_before": select_meta["before_frontier"],
        "frontier_after": select_meta["before_frontier"],
        "selected_candidates": [
            {
                "module_name": c.module_name,
                "rel_path": c.rel_path,
                "role": c.role,
                "tier": c.tier,
                "tier_label": c.tier_label,
                "score": c.score,
                "required_co_callers": list(c.required_co_callers),
                "co_graduated_for": list(c.co_graduated_for),
                "direct_reverse_deps": list(c.direct_reverse_deps[:8]),
            }
            for c in selected
        ],
        "transformed_files": [],
        "hygiene_gate": None,
        "colab_verification": None,
        "verified_modules": [],
        "rejected_modules": [],
        "unverified_modules": [],
        "newly_zero_external": [],
        "newly_zero_mathlib": [],
        "commit_sha": None,
        "diff_stat": "",
    }

    if not selected:
        if emit_telemetry:
            report["telemetry_dispatch"] = emit_graduation_telemetry(
                report=report, endpoint=endpoint, dry_run=(not execute)
            )
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_empty")
        return report

    # Apply deterministic source transformations inside the isolated worktree.
    applied: list[GraduationCandidate] = []
    transform_logs: list[dict[str, Any]] = []
    failed_transform_mods: set[str] = set()
    for c in selected:
        fpath = worktree_dir / c.rel_path
        orig_text = fpath.read_text(encoding="utf-8")
        tr = transform_lean_assert_no_sorry(
            orig_text,
            allow_transitive_caller=(c.role == "transitive_caller"),
        )
        if tr.error:
            failed_transform_mods.add(c.module_name)
            report["rejected_modules"].append(
                {"module": c.module_name, "rel_path": c.rel_path, "sha256": c.sha256, "reason": tr.error}
            )
            continue
        if tr.changed:
            fpath.write_text(tr.new_text, encoding="utf-8", newline="\n")
            applied.append(c)
            transform_logs.append(
                {
                    "module_name": c.module_name,
                    "rel_path": c.rel_path,
                    "role": c.role,
                    "upgraded_theorems": list(tr.upgraded_theorems),
                    "deduplicated_theorems": list(tr.deduplicated_theorems),
                    "added_pure_kernel_import": tr.added_pure_kernel_import,
                    "removed_assert_no_sorry_import": tr.removed_assert_no_sorry_import,
                }
            )
        elif c.role == "transitive_caller":
            failed_transform_mods.add(c.module_name)

    # Atomicity guard: if any required transitive caller failed to transform, revert its parent(s).
    if failed_transform_mods:
        applied_names = {c.module_name for c in applied}
        reverted_parents: set[str] = set()
        kept_applied: list[GraduationCandidate] = []
        for c in applied:
            if c.role == "direct_importer" and c.required_co_callers:
                missing = [rc for rc in c.required_co_callers if rc not in applied_names]
                if missing:
                    _run_git(worktree_dir, ["checkout", "--", c.rel_path], check=False, runner_fn=runner_fn)
                    reverted_parents.add(c.module_name)
                    report["rejected_modules"].append(
                        {
                            "module": c.module_name,
                            "rel_path": c.rel_path,
                            "sha256": c.sha256,
                            "reason": f"co_graduated_caller_transform_failed:{','.join(missing[:3])}",
                        }
                    )
                    continue
            kept_applied.append(c)
        applied = kept_applied
        if reverted_parents:
            transform_logs = [t for t in transform_logs if t["module_name"] not in reverted_parents]
    report["transformed_files"] = transform_logs

    if not applied:
        report["status"] = "NO_TRANSFORMABLE_FILES"
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_no_apply")
        return report

    build_targets = _collect_build_targets(
        applied,
        newly_unlocked=select_meta.get("projected_newly_zero_external") or (),
        modules=modules_before,
        max_rdeps=DEFAULT_MAX_REVERSE_DEPS_TO_BUILD,
    )
    preflight = run_static_preflight(
        worktree_dir=worktree_dir,
        modules=modules_before,
        applied=applied,
        build_targets=build_targets,
    )
    report["preflight_gate"] = preflight
    if not preflight["ok"]:
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = "BLOCKED_BY_PREFLIGHT_GATE"
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_preflight_fail")
        return report

    # Run local hygiene gate BEFORE Colab or dry-run exit.
    hyg = run_hygiene_gate(
        worktree_dir=worktree_dir,
        hygiene_script=hygiene_script,
        changed_rel_paths=[c.rel_path for c in applied],
        runner_fn=runner_fn,
    )
    report["hygiene_gate"] = hyg
    if not hyg["ok"]:
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = "BLOCKED_BY_HYGIENE_GATE"
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_hyg_fail")
        return report

    if not execute:
        # Compute projected diff stat & frontier, then reset isolated worktree cleanly.
        diff_stat = _run_git(worktree_dir, ["diff", "--stat"], runner_fn=runner_fn).stdout.strip()
        modules_preview = scan_physproof_graph(worktree_dir)
        after_preview = compute_frontier_metrics(modules_preview)
        before_full = compute_frontier_metrics(modules_before)
        report["diff_stat"] = diff_stat
        report["frontier_after"] = {
            "total_modules": after_preview["total_modules"],
            "true_zero_external": after_preview["true_zero_external_count"],
            "zero_mathlib": after_preview["zero_mathlib_count"],
            "one_hop_external": after_preview["one_hop_external_count"],
            "one_hop_mathlib": after_preview["one_hop_mathlib_count"],
            "near_zero_mathlib_le5": after_preview["near_zero_mathlib_le5_count"],
        }
        report["newly_zero_external"] = sorted(after_preview["zero_external_set"] - before_full["zero_external_set"])
        report["newly_zero_mathlib"] = sorted(after_preview["zero_mathlib_set"] - before_full["zero_mathlib_set"])
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = "DRY_RUN_READY"
        if emit_telemetry:
            report["telemetry_dispatch"] = emit_graduation_telemetry(
                report=report, endpoint=endpoint, dry_run=True
            )
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_dry_run")
        return report

    # Execute mode: fail closed if Tri-Ultra CU reserve floor is breached.
    if not cu_check["ok"]:
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = "BLOCKED_BY_CU_FLOOR"
        if emit_telemetry:
            report["telemetry_dispatch"] = emit_graduation_telemetry(
                report=report, endpoint=endpoint, dry_run=False
            )
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_cu_fail")
        return report

    # Real Lean v4.37.0 kernel verification on Google Colab High-RAM CPU.
    colab_res = run_colab_kernel_verification(
        worktree_dir=worktree_dir,
        colab_script=colab_script,
        slot=effective_slot,
        session=safe_session,
        edited_candidates=applied,
        build_targets=build_targets,
        modules=modules_before,
        max_minutes=max_minutes,
        runner_fn=runner_fn,
    )
    report["colab_verification"] = colab_res
    report["verified_modules"] = list(colab_res["verified_modules"])
    report["rejected_modules"].extend(colab_res["rejected_modules"])
    report["unverified_modules"] = list(colab_res["unverified_modules"])

    # Persist only files Lean itself rejected, so future nights skip them until their source changes.
    if colab_res["rejected_modules"]:
        for r in colab_res["rejected_modules"]:
            rejected_cache[str(r["rel_path"])] = {
                "module": r["module"],
                "sha256": r["sha256"],
                "reason": str(r["reason"])[:240],
                "recorded_utc": generated_utc,
            }
        _save_rejected_cache(rejected_cache_path, rejected_cache)

    if not colab_res["verified_modules"]:
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = (
            "COLAB_BUILD_TIMEOUT"
            if colab_res.get("timed_out")
            else "COLAB_UNVERIFIED"
            if colab_res["unverified_modules"] or not colab_res["rejected_modules"]
            else "ALL_CANDIDATES_REJECTED_BY_KERNEL"
        )
        if emit_telemetry:
            report["telemetry_dispatch"] = emit_graduation_telemetry(
                report=report, endpoint=endpoint, dry_run=False
            )
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_all_rejected")
        return report

    # Re-run hygiene gate on the final verified subset, then commit on the rolling nightly branch.
    hyg_post = run_hygiene_gate(
        worktree_dir=worktree_dir,
        hygiene_script=hygiene_script,
        changed_rel_paths=colab_res["verified_rel_paths"],
        runner_fn=runner_fn,
    )
    report["hygiene_gate_post"] = hyg_post
    if not hyg_post["ok"]:
        _run_git(worktree_dir, ["reset", "--hard", "HEAD"], runner_fn=runner_fn)
        report["status"] = "BLOCKED_BY_POST_HYGIENE_GATE"
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_post_hyg_fail")
        return report

    modules_after = scan_physproof_graph(worktree_dir)
    before_full = compute_frontier_metrics(modules_before)
    after_full = compute_frontier_metrics(modules_after)
    newly_zext = sorted(after_full["zero_external_set"] - before_full["zero_external_set"])
    newly_zml = sorted(after_full["zero_mathlib_set"] - before_full["zero_mathlib_set"])

    report["frontier_after"] = {
        "total_modules": after_full["total_modules"],
        "true_zero_external": after_full["true_zero_external_count"],
        "zero_mathlib": after_full["zero_mathlib_count"],
        "one_hop_external": after_full["one_hop_external_count"],
        "one_hop_mathlib": after_full["one_hop_mathlib_count"],
        "near_zero_mathlib_le5": after_full["near_zero_mathlib_le5_count"],
    }
    report["newly_zero_external"] = newly_zext
    report["newly_zero_mathlib"] = newly_zml
    report["diff_stat"] = _run_git(worktree_dir, ["diff", "--stat"], runner_fn=runner_fn).stdout.strip()

    _run_git(worktree_dir, ["add", "--", *colab_res["verified_rel_paths"]], runner_fn=runner_fn)
    subject = (
        f"refactor(purity): graduate {len(colab_res['verified_modules'])} module(s) "
        f"from Mathlib.Util.AssertNoSorry to AssertPureKernel"
    )
    body_lines = [
        f"Overnight Colab-verified purity graduation ({generated_utc}):",
        f"- Verified edited modules ({len(colab_res['verified_modules'])}): " + ", ".join(colab_res["verified_modules"]),
        f"- Newly zero-external (+{len(newly_zext)}): " + (", ".join(newly_zext) if newly_zext else "none"),
        f"- Newly zero-Mathlib (+{len(newly_zml)}): " + (", ".join(newly_zml) if newly_zml else "none"),
        f"- Colab verification: slot={colab_res['slot']} session={colab_res['session']} "
        f"elapsed={colab_res['elapsed_s']}s est_cu={colab_res['est_cu_burned']} stopped={colab_res['colab_stopped']}",
        "- Hygiene gate: check_lean_hygiene.py PASS (0 violations, 0 immutable-path touches)",
    ]
    _run_git(
        worktree_dir,
        ["commit", "-m", subject, "-m", "\n".join(body_lines)],
        runner_fn=runner_fn,
    )
    commit_sha = _run_git(worktree_dir, ["rev-parse", "HEAD"], runner_fn=runner_fn).stdout.strip()

    report["commit_sha"] = commit_sha
    report["kernel_verified"] = True
    report["status"] = "VERIFIED_AND_COMMITTED"

    if push_branch_remote:
        report["branch_push"] = push_nightly_branch(
            worktree_dir=worktree_dir,
            source_repo=source_repo,
            branch=branch,
            remote=push_branch_remote,
            runner_fn=runner_fn,
        )

    if emit_telemetry:
        report["telemetry_dispatch"] = emit_graduation_telemetry(
            report=report, endpoint=endpoint, dry_run=False
        )

    _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_grad_final")
    return report


def _append_run_event_log(path: Path, report: dict[str, Any]) -> None:
    """Append a compact zero-PII run summary row to an append-only JSONL run log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    colab = report.get("colab_verification") or {}
    before = report.get("frontier_before") or {}
    after = report.get("frontier_after") or {}
    row = {
        "schema": "physproof-overnight-run-event/v1",
        "run_started_utc": report.get("run_started_utc"),
        "run_finished_utc": report.get("run_finished_utc"),
        "run_elapsed_s": report.get("run_elapsed_s"),
        "mode": report.get("mode"),
        "status": report.get("status"),
        "kernel_verified": bool(report.get("kernel_verified")),
        "branch": report.get("branch"),
        "commit_sha": report.get("commit_sha"),
        "verified_modules": list(report.get("verified_modules") or []),
        "rejected_count": len(report.get("rejected_modules") or []),
        "unverified_count": len(report.get("unverified_modules") or []),
        "newly_zero_external_count": len(report.get("newly_zero_external") or []),
        "newly_zero_mathlib_count": len(report.get("newly_zero_mathlib") or []),
        "true_zero_external_before": before.get("true_zero_external"),
        "true_zero_external_after": after.get("true_zero_external"),
        "desk_presence": report.get("desk_presence"),
        "colab_slot": colab.get("slot"),
        "colab_session": colab.get("session"),
        "colab_started_utc": colab.get("colab_started_utc"),
        "colab_finished_utc": colab.get("colab_finished_utc"),
        "colab_elapsed_s": colab.get("elapsed_s"),
        "colab_est_cu": colab.get("est_cu_burned"),
        "colab_stopped": colab.get("colab_stopped"),
        "wake_lock_held": colab.get("wake_lock_held"),
        "wake_lock_acquired_utc": colab.get("wake_lock_acquired_utc"),
        "wake_lock_released_utc": colab.get("wake_lock_released_utc"),
    }
    encoded = json.dumps(row, sort_keys=True)
    _assert_clean_public_json(encoded, context="purity_grad_event_log_row")
    with path.open("a", encoding="utf-8") as f:
        f.write(encoded + "\n")


# A second try gives the same answer or needs a person first, so the service that starts this script
# should not restart it (systemd: RestartPreventExitStatus=3).
EXIT_DO_NOT_RETRY = 3


def exit_code(report: dict[str, Any], *, execute: bool) -> int:
    colab = report.get("colab_verification")
    if colab and not colab["colab_stopped"]:
        return EXIT_DO_NOT_RETRY
    # The same build would fail again on the same error, which is in a file this run did not edit.
    if colab and colab.get("lean_error_elsewhere"):
        return EXIT_DO_NOT_RETRY
    # After a timeout, a retry on another new machine would only hit the same limit.
    if report["status"] in (
        "BLOCKED_BY_PREFLIGHT_GATE",
        "BLOCKED_BY_HYGIENE_GATE",
        "BLOCKED_BY_POST_HYGIENE_GATE",
        "COLAB_BUILD_TIMEOUT",
    ):
        return EXIT_DO_NOT_RETRY
    return 0 if report["status"] in ("VERIFIED_AND_COMMITTED" if execute else "DRY_RUN_READY", "NO_CANDIDATES") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bounded Colab-Verified PhysProof Zero-Mathlib Purity Graduation Worker"
    )
    parser.add_argument("--source-repo", type=Path, default=_default_source_repo())
    parser.add_argument("--worktree-dir", type=Path, default=Path(DEFAULT_WORKTREE_DIR))
    parser.add_argument("--hygiene-script", type=Path, default=_default_hygiene_script())
    parser.add_argument("--colab-script", type=Path, default=_default_colab_script())
    parser.add_argument("--rejected-cache", type=Path, default=Path(DEFAULT_REJECTED_CACHE))
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--slot", default=DEFAULT_SLOT, choices=("u1", "u2", "u3", "auto"))
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--expiry-drain-batch-size", type=int, default=DEFAULT_EXPIRY_DRAIN_BATCH_SIZE)
    parser.add_argument("--expiry-drain-threshold-cu", type=float, default=DEFAULT_EXPIRY_DRAIN_THRESHOLD_CU)
    parser.add_argument("--no-co-graduate", action="store_true", help="Disable atomic co-graduation of transitive assert_no_sorry callers")
    parser.add_argument("--max-minutes", type=int, default=DEFAULT_MAX_MINUTES)
    parser.add_argument("--desk-presence-url", default=os.environ.get("DESK_PRESENCE_STATUS_URL", DEFAULT_DESK_PRESENCE_URL))
    parser.add_argument("--endpoint", default=DEFAULT_LIVE_ENDPOINT)
    parser.add_argument("--execute", action="store_true", help="Run live Colab Lean verification and commit to isolated nightly branch")
    parser.add_argument("--dry-run", action="store_true", help="Preview batch selection and local hygiene without Colab execution")
    parser.add_argument("--emit-telemetry", action="store_true", help="Emit zero-PII room=engine telemetry")
    parser.add_argument(
        "--push-branch-remote",
        default="",
        help="Optional git remote (e.g. 'zima') to mirror verified nightly/* branch onto (never pushes main)",
    )
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--digest-out", type=Path, default=None)
    parser.add_argument("--event-log", type=Path, default=None, help="Optional append-only JSONL run log path")
    args = parser.parse_args(argv)
    exit_on_sigterm()

    t_run = time.monotonic()
    run_started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    do_execute = bool(args.execute) and not bool(args.dry_run)
    report = run_purity_graduation(
        source_repo=args.source_repo,
        worktree_dir=args.worktree_dir,
        hygiene_script=args.hygiene_script,
        colab_script=args.colab_script,
        rejected_cache_path=args.rejected_cache,
        branch=args.branch,
        slot=args.slot,
        session=args.session,
        batch_size=args.batch_size,
        allow_co_graduation=(not bool(args.no_co_graduate)),
        expiry_drain_batch_size=args.expiry_drain_batch_size,
        expiry_drain_threshold_cu=args.expiry_drain_threshold_cu,
        execute=do_execute,
        emit_telemetry=bool(args.emit_telemetry),
        push_branch_remote=(str(args.push_branch_remote or "").strip() or None),
        endpoint=args.endpoint,
        desk_presence_url=args.desk_presence_url,
        max_minutes=args.max_minutes,
    )
    report["run_started_utc"] = run_started_utc
    report["run_finished_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report["run_elapsed_s"] = round(time.monotonic() - t_run, 2)

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(rendered, encoding="utf-8")
    if args.digest_out:
        args.digest_out.parent.mkdir(parents=True, exist_ok=True)
        args.digest_out.write_text(render_morning_digest_markdown(report), encoding="utf-8")
    if args.event_log:
        _append_run_event_log(args.event_log, report)

    print(rendered, end="")
    return exit_code(report, execute=do_execute)


if __name__ == "__main__":
    raise SystemExit(main())
