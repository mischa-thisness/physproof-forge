#!/usr/bin/env python3
"""Off-kernel shared-environment `vjeux/slean` REPL seed prober for `/theorem-solve`.

Layer 6.5 (`physproof-forge`) Zone-1 untrusted tactic & proof-seed prober:
- Holds ONE imported Lean 4 / Mathlib / PhysProof environment in RAM (`~3.8 GiB` vs `22.6 GiB`
  for 8 separate processes) and evaluates parallel `/theorem-solve` candidate seeds via
  `slean`'s built-in `lean repl` snapshot rollback (`{"cmd": ..., "env": base_env_id}`)
  at `~35 ms` median per seed.
- Optionally verifies `#print axioms <decl>` inside each candidate's ephemeral child `env`
  against `standard` (`propext`, `Classical.choice`, `Quot.sound`) or `zero_axiom` (`CIC_0`, `{}`).
- Strictly ZERO kernel authority (`kernel_authority == 0`, `trust_class == "C_off_kernel_probe"`):
  never edits `lean-toolchain`, and every winning candidate MUST still clear canonical stock
  `leanprover/lean4:v4.37.0`, `RootGates.lean`, and blind 3-mode `/lean-audit`.
- Pure Python >= 3.10 standard library (`0` third-party dependencies).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

DEFAULT_LEAN_VERSION = "4.37.0"
SLEAN_TAG_BY_LEAN: dict[str, str] = {
    "4.37.0": "v4.37.0-slean.1.7.0",
    "4.36.0": "v4.36.0-slean.1.7.0",
    "4.35.0": "v4.35.0-slean.1.7.0",
    "4.34.1": "v4.34.1-slean.1.7.0",
    "4.33.1": "v4.33.1-slean.1.7.0",
}
STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
ZERO_AXIOMS: frozenset[str] = frozenset()
LEAN_VER_RE = re.compile(r"v?(4\.\d+\.\d+(?:-rc\d+)?)")
DECL_HEAD_RE = re.compile(
    r"^\s*(?:noncomputable\s+|private\s+|protected\s+)*(?:theorem|lemma|def|abbrev)\s+([A-Za-z0-9_'.]+)",
    re.MULTILINE,
)
PRINT_AXIOMS_LIST_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")
DOES_NOT_DEPEND_RE = re.compile(r"does not depend on any axioms")


@dataclasses.dataclass(frozen=True)
class SeedSpec:
    seed_id: str
    code: str
    decl_name: str | None = None


@dataclasses.dataclass(frozen=True)
class SeedProbeVerdict:
    seed_id: str
    accepted: bool
    elapsed_ms: float
    has_error: bool
    has_sorry: bool
    hidden_sorry: bool
    decl_name: str | None
    axioms: tuple[str, ...]
    disallowed_axioms: tuple[str, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    child_env_id: int | None
    trust_class: str = "C_off_kernel_probe"
    kernel_authority: int = 0
    requires_stock_lean_verification: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "accepted": self.accepted,
            "elapsed_ms": self.elapsed_ms,
            "has_error": self.has_error,
            "has_sorry": self.has_sorry,
            "hidden_sorry": self.hidden_sorry,
            "decl_name": self.decl_name,
            "axioms": list(self.axioms),
            "disallowed_axioms": list(self.disallowed_axioms),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "child_env_id": self.child_env_id,
            "trust_class": self.trust_class,
            "kernel_authority": self.kernel_authority,
            "requires_stock_lean_verification": self.requires_stock_lean_verification,
        }


def resolve_stock_lean_version(repo_dir: str | pathlib.Path | None = None) -> str:
    """Read target Lean version from `<repo>/lean-toolchain` (fallback: 4.37.0)."""
    candidates: list[pathlib.Path] = []
    if repo_dir is not None:
        candidates.append(pathlib.Path(repo_dir) / "lean-toolchain")
    here = pathlib.Path(__file__).resolve().parents[1]
    candidates.append(here.parent / "PhysProof" / "lean-toolchain")
    candidates.append(here.parent / "physproof-system" / "lean-toolchain")
    for tc_file in candidates:
        if tc_file.is_file():
            raw = tc_file.read_text(encoding="utf-8", errors="ignore").strip()
            m = LEAN_VER_RE.search(raw)
            if m:
                return m.group(1)
    return DEFAULT_LEAN_VERSION


def _elan_path_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(pathlib.Path.home() / ".elan" / "bin")
    path_parts = env.get("PATH", "").split(os.pathsep)
    if elan_bin not in path_parts:
        env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    return env


def list_installed_elan_toolchains(env: dict[str, str] | None = None) -> list[str]:
    run_env = _elan_path_env(env)
    elan_exe = shutil.which("elan", path=run_env.get("PATH"))
    if not elan_exe:
        return []
    proc = subprocess.run(
        [elan_exe, "toolchain", "list"],
        env=run_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    out: list[str] = []
    for line in proc.stdout.splitlines():
        tok = line.strip().split()[0] if line.strip() else ""
        if tok and not tok.startswith("("):
            out.append(tok)
    return out


def resolve_slean_toolchain(
    repo_dir: str | pathlib.Path | None = None,
    explicit_toolchain: str | None = None,
    installed_toolchains: Sequence[str] | None = None,
) -> str:
    """Resolve installed or pinned `vjeux/slean` toolchain matching `lean-toolchain`."""
    if explicit_toolchain and explicit_toolchain.strip():
        return explicit_toolchain.strip()
    lean_ver = resolve_stock_lean_version(repo_dir)
    preferred_tag = SLEAN_TAG_BY_LEAN.get(lean_ver, f"v{lean_ver}-slean.1.7.0")
    preferred = f"vjeux/slean:{preferred_tag}"
    installed = list(installed_toolchains) if installed_toolchains is not None else list_installed_elan_toolchains()
    if preferred in installed:
        return preferred
    prefix = f"vjeux/slean:v{lean_ver}-slean."
    matching = [tc for tc in installed if tc.startswith(prefix)]
    if matching:
        return sorted(matching)[-1]
    return preferred


def extract_first_decl_name(code: str) -> str | None:
    m = DECL_HEAD_RE.search(code)
    return m.group(1) if m else None


def parse_print_axioms_message(text: str) -> list[str]:
    if DOES_NOT_DEPEND_RE.search(text):
        return []
    m = PRINT_AXIOMS_LIST_RE.search(text)
    if not m:
        return []
    raw_items = [x.strip() for x in m.group(1).split(",")]
    return [x for x in raw_items if x]


def read_framed_json_object(stream: Any) -> dict[str, Any]:
    """Read one JSON object from `lean repl` stdout with string-aware brace tracking."""
    buf: list[str] = []
    depth = 0
    in_string = False
    escape = False
    started = False

    while True:
        line = stream.readline()
        if line == "":
            if not buf:
                raise EOFError("slean repl closed stdout before emitting JSON response")
            break
        if not started and not line.strip():
            continue
        started = True
        buf.append(line)
        for ch in line:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
        if started and depth <= 0 and not in_string:
            break

    raw = "".join(buf).strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from slean repl, got {type(parsed).__name__}")
    return parsed


class SleanReplSession:
    """Persistent shared-environment `slean repl` client with snapshot rollback (`env: base_id`)."""

    def __init__(
        self,
        *,
        repo_dir: str | pathlib.Path | None = None,
        use_lake: bool = True,
        slean_toolchain: str | None = None,
        repl_cmd: Sequence[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.repo_dir = pathlib.Path(repo_dir).resolve() if repo_dir is not None else pathlib.Path.cwd()
        self.use_lake = use_lake
        self.slean_toolchain = resolve_slean_toolchain(self.repo_dir, slean_toolchain)
        if repl_cmd is not None:
            self.cmd = list(repl_cmd)
        elif self.use_lake:
            self.cmd = ["elan", "run", self.slean_toolchain, "lake", "env", "lean", "repl"]
        else:
            self.cmd = ["elan", "run", self.slean_toolchain, "lean", "repl"]
        default_extra = {"SLEAN_CDN": "0"}
        if extra_env:
            default_extra.update(extra_env)
        self.env = _elan_path_env(default_extra)
        self._proc: subprocess.Popen[str] | None = None
        self.base_env_id: int | None = None

    def start(self) -> "SleanReplSession":
        if self._proc is not None:
            return self
        self._proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.repo_dir),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except Exception:
                pass

    def __enter__(self) -> "SleanReplSession":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def send_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None:
            self.start()
        assert self._proc is not None
        if self._proc.poll() is not None:
            stderr_tail = ""
            if self._proc.stderr:
                try:
                    stderr_tail = self._proc.stderr.read()[-1000:]
                except Exception:
                    pass
            raise RuntimeError(f"slean repl exited prematurely (rc={self._proc.returncode}): {stderr_tail}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n\n")
        self._proc.stdin.flush()
        return read_framed_json_object(self._proc.stdout)

    def import_header(self, imports: Sequence[str] | str) -> tuple[int, float]:
        """Import shared modules once and record `base_env_id` for O(1) seed rollback."""
        if isinstance(imports, str):
            header_cmd = imports.strip()
        else:
            lines = []
            for item in imports:
                s = item.strip()
                if not s:
                    continue
                lines.append(s if s.startswith(("import ", "open ", "set_option ")) else f"import {s}")
            header_cmd = "\n".join(lines)
        if not header_cmd:
            header_cmd = "#eval 0"
        t0 = time.monotonic()
        resp = self.send_raw({"cmd": header_cmd})
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        msgs = resp.get("messages") or []
        errs = [str(m.get("data", "")) for m in msgs if m.get("severity") == "error"]
        if errs:
            raise RuntimeError(f"Failed to import shared header in slean repl: {'; '.join(errs)}")
        env_id = resp.get("env")
        if not isinstance(env_id, int):
            raise RuntimeError(f"slean repl did not return integer env handle on import: {resp!r}")
        self.base_env_id = env_id
        return env_id, elapsed_ms

    def probe_seed(
        self,
        seed: SeedSpec,
        *,
        env_id: int | None = None,
        tier: str = "standard",
        check_axioms: bool = True,
    ) -> SeedProbeVerdict:
        if tier not in ("standard", "zero_axiom"):
            raise ValueError(f"Unsupported axiom tier={tier!r}; expected 'standard' or 'zero_axiom'")
        allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
        parent_env = self.base_env_id if env_id is None else env_id
        req: dict[str, Any] = {"cmd": seed.code}
        if parent_env is not None:
            req["env"] = parent_env

        t0 = time.monotonic()
        resp = self.send_raw(req)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        msgs = resp.get("messages") or []
        sorries = resp.get("sorries") or []
        cheat = resp.get("cheat") if isinstance(resp.get("cheat"), dict) else None
        child_env = resp.get("env") if isinstance(resp.get("env"), int) else None

        errors: list[str] = []
        warnings: list[str] = []
        has_sorry = bool(sorries)
        for m in msgs:
            sev = str(m.get("severity", ""))
            data = str(m.get("data", "")).strip()
            if sev == "error":
                errors.append(data)
            elif sev == "warning":
                warnings.append(data)
                if "declaration uses 'sorry'" in data or "declaration uses `sorry`" in data:
                    has_sorry = True

        hidden_sorry = bool(cheat and cheat.get("hiddenSorry"))
        if cheat and cheat.get("kernel"):
            errors.append(f"(cheat kernel replay) {cheat['kernel']}")

        decl_name = seed.decl_name or extract_first_decl_name(seed.code)
        axioms_found: set[str] = set()
        if cheat and isinstance(cheat.get("axioms"), list):
            for ax in cheat["axioms"]:
                axioms_found.add(str(ax))

        if check_axioms and not errors and child_env is not None and decl_name:
            ax_resp = self.send_raw({"cmd": f"#print axioms {decl_name}", "env": child_env})
            for m in ax_resp.get("messages") or []:
                sev = str(m.get("severity", ""))
                data = str(m.get("data", "")).strip()
                if sev == "error":
                    errors.append(data)
                else:
                    for ax in parse_print_axioms_message(data):
                        axioms_found.add(ax)

        if "sorryAx" in axioms_found:
            has_sorry = True

        disallowed = sorted(ax for ax in axioms_found if ax not in allowed)
        has_error = bool(errors)
        accepted = (not has_error) and (not has_sorry) and (not hidden_sorry) and (not disallowed)

        return SeedProbeVerdict(
            seed_id=seed.seed_id,
            accepted=accepted,
            elapsed_ms=elapsed_ms,
            has_error=has_error,
            has_sorry=has_sorry,
            hidden_sorry=hidden_sorry,
            decl_name=decl_name,
            axioms=tuple(sorted(axioms_found)),
            disallowed_axioms=tuple(disallowed),
            errors=tuple(errors),
            warnings=tuple(warnings),
            child_env_id=child_env,
        )


def probe_seed_batch(
    *,
    imports: Sequence[str] | str,
    seeds: Sequence[SeedSpec],
    repo_dir: str | pathlib.Path | None = None,
    use_lake: bool = True,
    tier: str = "standard",
    check_axioms: bool = True,
    slean_toolchain: str | None = None,
    repl_cmd: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Import header once in `slean repl` and evaluate/rank all candidate `/theorem-solve` seeds."""
    with SleanReplSession(
        repo_dir=repo_dir,
        use_lake=use_lake,
        slean_toolchain=slean_toolchain,
        repl_cmd=repl_cmd,
    ) as session:
        base_env_id, import_ms = session.import_header(imports)
        t_batch0 = time.monotonic()
        verdicts: list[SeedProbeVerdict] = [
            session.probe_seed(seed, env_id=base_env_id, tier=tier, check_axioms=check_axioms) for seed in seeds
        ]
        batch_ms = round((time.monotonic() - t_batch0) * 1000.0, 2)

    ranked = sorted(
        verdicts,
        key=lambda v: (
            0 if v.accepted else 1,
            1 if v.has_error else 0,
            1 if (v.has_sorry or v.hidden_sorry) else 0,
            len(v.disallowed_axioms),
            v.elapsed_ms,
        ),
    )
    latencies = [v.elapsed_ms for v in verdicts] or [0.0]
    return {
        "schema": "physproof-slean-repl-probe/v1",
        "trust_class": "C_off_kernel_probe",
        "kernel_authority": 0,
        "requires_stock_lean_verification": True,
        "slean_toolchain": session.slean_toolchain,
        "tier": tier,
        "base_env_id": base_env_id,
        "import_ms": import_ms,
        "batch_seeds_ms": batch_ms,
        "mean_seed_ms": round(statistics.mean(latencies), 2),
        "median_seed_ms": round(statistics.median(latencies), 2),
        "accepted_seed_ids": [v.seed_id for v in ranked if v.accepted],
        "ranked_seed_ids": [v.seed_id for v in ranked],
        "verdicts": [v.to_dict() for v in verdicts],
    }


def _parse_inline_seed(spec_str: str, idx: int) -> SeedSpec:
    if "=" in spec_str:
        sid, code = spec_str.split("=", 1)
        if sid.strip() and not sid.strip().startswith(("theorem ", "lemma ", "def ")):
            return SeedSpec(seed_id=sid.strip(), code=code.strip())
    return SeedSpec(seed_id=f"seed_{idx}", code=spec_str.strip())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Probe multiple /theorem-solve tactic seeds inside one shared off-kernel slean repl session."
    )
    ap.add_argument("--repo", default=".", help="Target Lean repository root (default: current directory)")
    ap.add_argument("--no-lake", action="store_true", help="Run standalone `lean repl` without `lake env`")
    ap.add_argument("--import", dest="imports", action="append", default=[], help="Module to import once (repeatable)")
    ap.add_argument("--seed", dest="inline_seeds", action="append", default=[], help="Inline seed `<id>=<lean_code>`")
    ap.add_argument("--seeds-json", default=None, help="JSON file containing `[{\"seed_id\": ..., \"code\": ...}]`")
    ap.add_argument("--tier", choices=("standard", "zero_axiom"), default="standard", help="Axiom policy tier")
    ap.add_argument("--no-check-axioms", action="store_true", help="Skip automatic `#print axioms` child-env check")
    ap.add_argument("--slean-toolchain", default=None, help="Explicit elan slean toolchain override")
    args = ap.parse_args(argv)

    seeds: list[SeedSpec] = []
    if args.seeds_json:
        raw_list = json.loads(pathlib.Path(args.seeds_json).read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw_list, start=1):
            seeds.append(
                SeedSpec(
                    seed_id=str(entry.get("seed_id") or f"seed_{idx}"),
                    code=str(entry["code"]),
                    decl_name=entry.get("decl_name"),
                )
            )
    for idx, raw_seed in enumerate(args.inline_seeds, start=len(seeds) + 1):
        seeds.append(_parse_inline_seed(raw_seed, idx))

    if not seeds:
        ap.error("Provide at least one candidate via --seed or --seeds-json.")

    report = probe_seed_batch(
        imports=args.imports,
        seeds=seeds,
        repo_dir=args.repo,
        use_lake=not args.no_lake,
        tier=args.tier,
        check_axioms=not args.no_check_axioms,
        slean_toolchain=args.slean_toolchain,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["accepted_seed_ids"] else 1


if __name__ == "__main__":
    sys.exit(main())
