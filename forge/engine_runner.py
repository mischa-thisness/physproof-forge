#!/usr/bin/env python3
"""Manual Real-Kernel Runner & Pre-Registered Head-to-Head Harness (`forge/engine_runner.py`).

Pure Python >= 3.10 standard-library module (`dependencies = []`,
`KERNEL_AUTHORITY == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`,
`SUB_NEON_OPEN_WEIGHTS_DISABLED == True`).

Provides:
  1. `LocalThreeKernelVerifier`: executes canonical stock `Lean v4.37.0`
     (respecting `r6-lake-lean.sh` / shared machine slot locks when available),
     built-in `leanexport` (`lean4export 3.1.0`) for BOTH candidate and pinned
     reference statement closures, `guards.ndjson_pin`, `guards.kernel_primitives`,
     a second independent proof kernel (unmodified `nanoda_lib 0.4.33` `kernel.wasm`),
     and the `#![no_std]` structure/hash/flag checker `noetheron.wasm`;
  2. `HeadToHeadProtocol` + `evaluate_head_to_head_comparison`: fail-closed
     pre-registered comparison of `forge/engine_loop.py` vs a single worker on
     unseen targets at matched token/attempt budget, identical canonical model,
     and paired exact McNemar testing, reporting exact reproducible metrics
     honestly even when the loop shows zero or negative gain;
  3. Manual CLI (`probe-attempt`, `compare-h2h`) enforcing `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`
     and append-only zero-PII `physproof-engine-attempt/v1` JSONL logging.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Linux primary
    fcntl = None  # type: ignore[assignment]

from campaigns.physproof_bench_arena import (
    WAVE2_FRONTIER_TARGETS,
    resolve_default_noetheron_wasm,
    run_noetheron_bdag_wasm,
)
from forge.bdag_exporter import export_ndjson_to_bdag
from forge.engine_loop import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    PROMOTION_GATE_KEYS,
    REQUIRED_ATTEMPT_GATE_KEYS,
    SCHEMA_ENGINE_ATTEMPT,
    SUB_NEON_OPEN_WEIGHTS_DISABLED,
    TRUST_TIER_CLASS_C,
    AttemptReceiptError,
    AttemptReceiptLog,
    CandidateSeed,
    EngineLoopError,
    ThreeKernelEvidence,
    assert_autonomous_rsi_allowed,
    assert_engine_model_allowed,
    build_attempt_receipt,
    estimate_tokens_utf8_div4,
    scrub_local_paths,
    summarize_attempt_receipts,
    validate_attempt_receipt,
    validate_candidate_seed_detailed,
    verify_three_kernel_promotion_gate,
)
from forge.nanoda_fastpath import (
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    run_nanoda_kernel,
)
from forge.prover_swarm import (
    BENCHMARK_TARGETS,
    DEFAULT_STOCK_LEAN_VERSION,
    ProverTarget,
    make_prover_target,
    parse_print_axioms_strict,
)
from forge.sim_ledger import HeldOutLeakageError
from forge.slean_repl_prober import STANDARD_AXIOMS, ZERO_AXIOMS, SeedSpec
from guards.kernel_primitives import prepare_primitive_audit
from guards.ndjson_pin import audit_closure, compare_challenge_closures, parse_ndjson_lines
from guards.pple_receipt import assert_zero_pii

SCHEMA_ENGINE_RUNNER: str = "physproof-engine-runner/v1"
SCHEMA_HEAD_TO_HEAD_PROTOCOL: str = "physproof-engine-h2h-protocol/v1"
SCHEMA_HEAD_TO_HEAD_REPORT: str = "physproof-engine-h2h-report/v1"

OPEN_BENCHMARK_TARGET_IDS: tuple[str, ...] = (
    "p15_gram_diag_dom_nat",
    "p5_symplectic_area_bilinear",
    "frontier_grid_cauchy_schwarz_2d_nat",
    "frontier_causet_diamond_vol_nat",
)

ALLOWED_H2H_SUCCESS_RULES: frozenset[str] = frozenset(
    {
        "kernel_verified_strict",
        "three_kernel_and_blind_audit_promoted",
    }
)


class HeadToHeadFairnessError(EngineLoopError):
    """Fail-closed exception raised when a head-to-head comparison violates pre-registered fairness rules."""


def get_open_benchmark_targets() -> tuple[ProverTarget, ...]:
    """Return the 4 open Wave-3 benchmark targets in canonical order."""
    by_id: dict[str, ProverTarget] = {t.target_id: t for t in BENCHMARK_TARGETS}
    for t in WAVE2_FRONTIER_TARGETS:
        by_id[t.target_id] = t
    missing = [tid for tid in OPEN_BENCHMARK_TARGET_IDS if tid not in by_id]
    if missing:
        raise EngineLoopError(f"Missing canonical open benchmark targets: {missing}")
    return tuple(by_id[tid] for tid in OPEN_BENCHMARK_TARGET_IDS)


def _extract_candidate_diagnostics(clean_out: str, candidate_filename: str, max_chars: int = 600) -> str:
    """Prioritize errors/axioms from `candidate_filename` over replayed upstream Lake warnings."""
    lines = clean_out.splitlines()
    error_blocks: list[str] = []
    other_blocks: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        is_error = (": error" in ln) or (candidate_filename in ln and "error:" in ln)
        is_axiom = ("depends on axioms:" in ln) or ("does not depend on any axioms" in ln)
        is_other_cand = (candidate_filename in ln) and (": warning:" not in ln)
        if is_error or is_axiom or is_other_cand:
            dest = error_blocks if (is_error or is_axiom) else other_blocks
            dest.append(ln)
            j = i + 1
            while j < len(lines) and (
                lines[j].startswith((" ", "\t", "⊢"))
                or lines[j] == ""
            ) and len(dest) < 40:
                if lines[j] == "" and dest and dest[-1] == "":
                    break
                dest.append(lines[j])
                j += 1
            i = j
            continue
        i += 1
    focused = error_blocks if error_blocks else other_blocks
    if focused:
        joined = "\n".join(focused).strip()
        return joined[:max_chars] if len(joined) <= max_chars else joined[-max_chars:]
    return clean_out[-max_chars:]


def _reference_axiom_from_statement(statement_code: str) -> str:
    """Convert a pinned `theorem`/`lemma` statement header into a standalone `axiom` declaration."""
    stripped = statement_code.strip()
    converted, count = re.subn(
        r"^(?:(?:noncomputable|private|protected)\s+)*(?:theorem|lemma)\b",
        "axiom",
        stripped,
        count=1,
    )
    if count != 1:
        raise EngineLoopError(f"Could not convert statement header into reference axiom: {stripped[:120]!r}")
    return converted


def locate_stock_lean_toolchain_bin(version: str = DEFAULT_STOCK_LEAN_VERSION) -> tuple[Path, Path, Path]:
    """Locate canonical stock `lean`, `leanexport`, and `lib/lean` for Lean `v4.37.0`."""
    tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{version}"
    lean_bin = tc_root / "bin" / "lean"
    leanexport_bin = tc_root / "bin" / "leanexport"
    std_lib = tc_root / "lib" / "lean"
    if not lean_bin.is_file():
        in_path = shutil.which("lean")
        if in_path:
            lean_bin = Path(in_path)
            tc_root = lean_bin.parent.parent
            leanexport_bin = tc_root / "bin" / "leanexport"
            std_lib = tc_root / "lib" / "lean"
    if not lean_bin.is_file():
        raise EngineLoopError(f"Canonical stock Lean v{version} binary not found at {tc_root}")
    return lean_bin, leanexport_bin, std_lib


@contextmanager
def _shared_lean_slot_lock(lock_dir: Path | None, max_slots: int = 8) -> Iterator[None]:
    """Acquire one slot from the shared Round-6 machine lock directory when present."""
    if lock_dir is None or fcntl is None or not lock_dir.is_dir():
        yield
        return
    effective_slots = max(1, min(8, int(max_slots)))
    cap_file = lock_dir.parent / "MAX_LOCAL_LEAN"
    if cap_file.is_file():
        try:
            cap_val = int(cap_file.read_text(encoding="utf-8").strip())
            if 1 <= cap_val <= 8:
                effective_slots = min(effective_slots, cap_val)
        except (OSError, ValueError):
            pass
    slot_fh = None
    try:
        while slot_fh is None:
            disp_fh = (lock_dir / "dispatch.lock").open("a+")
            try:
                fcntl.flock(disp_fh.fileno(), fcntl.LOCK_EX)
                for idx in range(effective_slots):
                    cand_fh = (lock_dir / f"slot-{idx}.lock").open("a+")
                    try:
                        fcntl.flock(cand_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        slot_fh = cand_fh
                        break
                    except BlockingIOError:
                        cand_fh.close()
            finally:
                fcntl.flock(disp_fh.fileno(), fcntl.LOCK_UN)
                disp_fh.close()
            if slot_fh is None:
                time.sleep(0.5)
        yield
    finally:
        if slot_fh is not None:
            try:
                fcntl.flock(slot_fh.fileno(), fcntl.LOCK_UN)
            finally:
                slot_fh.close()


@dataclass
class LocalThreeKernelVerifier:
    """Real local verifier running stock Lean v4.37.0 + `leanexport` + `nanoda_lib` + `noetheron.wasm`."""

    lean_version: str = DEFAULT_STOCK_LEAN_VERSION
    physproof_env_dir: Path | None = None
    lake_lean_wrapper: Path | None = None
    lock_dir: Path | None = None
    kernel_wasm_path: Path | None = None
    noetheron_wasm_path: Path | None = None
    timeout_s: int = 120
    scratch_root: Path | None = None

    def _run_lean_cic0(self, target: ProverTarget, candidate_code: str) -> dict[str, Any]:
        lean_bin, leanexport_bin, std_lib = locate_stock_lean_toolchain_bin(self.lean_version)
        env = os.environ.copy()
        env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"

        parent_dir = str(self.scratch_root) if self.scratch_root is not None else None
        if parent_dir:
            Path(parent_dir).mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="pp-eng-cic0-", dir=parent_dir) as td:
            td_p = Path(td)
            mod_name = "EngineCand"
            lean_file = td_p / f"{mod_name}.lean"
            olean_file = td_p / f"{mod_name}.olean"
            lean_file.write_text(
                f"{candidate_code.rstrip()}\n\n#print axioms {target.decl_name}\n",
                encoding="utf-8",
            )

            with _shared_lean_slot_lock(self.lock_dir):
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        [str(lean_bin), "-R", ".", "-o", olean_file.name, lean_file.name],
                        cwd=str(td_p),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                    rc = int(proc.returncode)
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                except subprocess.TimeoutExpired:
                    rc = 124
                    combined = f"lean_timeout_after_{self.timeout_s}s"
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            clean_out = scrub_local_paths(combined).strip()
            ax_ok, axioms, ax_err = parse_print_axioms_strict(combined, target.decl_name)
            disallowed = sorted(a for a in axioms if a not in ZERO_AXIOMS)
            verified = (rc == 0) and ax_ok and (not disallowed) and ("sorryAx" not in axioms)
            errors: list[str] = []
            if rc != 0:
                errors.append(clean_out[-500:] if clean_out else f"lean_rc_{rc}")
            if not ax_ok:
                errors.append(ax_err)
            if disallowed:
                errors.append(f"disallowed_axioms:{disallowed}")

            stock_eval = {
                "checked": True,
                "rc": rc,
                "verified": verified,
                "elapsed_ms": elapsed_ms,
                "axioms": axioms if ax_ok else [],
                "errors": errors,
                "raw_output_tail": clean_out[-600:],
            }

            ndjson_text: str | None = None
            ref_ndjson_text: str | None = None
            nanoda_report: dict[str, Any] | None = None
            noetheron_report: dict[str, Any] | None = None
            dual_errors: list[str] = []

            if verified and olean_file.is_file() and leanexport_bin.is_file():
                exp_env = dict(env)
                exp_env["LEAN_PATH"] = f"{td_p}{os.pathsep}{std_lib}"
                with _shared_lean_slot_lock(self.lock_dir):
                    exp = subprocess.run(
                        [str(leanexport_bin), mod_name, "--", target.decl_name],
                        cwd=str(td_p),
                        env=exp_env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                if exp.returncode == 0 and exp.stdout.startswith('{"meta":'):
                    ndjson_text = exp.stdout
                else:
                    dual_errors.append(f"leanexport_candidate_failed:rc={exp.returncode}:{scrub_local_paths(exp.stderr)[-240:]}")

                ref_mod = "EngineRef"
                ref_file = td_p / f"{ref_mod}.lean"
                ref_olean = td_p / f"{ref_mod}.olean"
                ref_file.write_text(_reference_axiom_from_statement(target.statement_code) + "\n", encoding="utf-8")
                with _shared_lean_slot_lock(self.lock_dir):
                    ref_p = subprocess.run(
                        [str(lean_bin), "-R", ".", "-o", ref_olean.name, ref_file.name],
                        cwd=str(td_p),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                    if ref_p.returncode == 0 and ref_olean.is_file():
                        exp_ref = subprocess.run(
                            [str(leanexport_bin), ref_mod, "--", target.decl_name],
                            cwd=str(td_p),
                            env=exp_env,
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=self.timeout_s,
                            check=False,
                        )
                        if exp_ref.returncode == 0 and exp_ref.stdout.startswith('{"meta":'):
                            ref_ndjson_text = exp_ref.stdout
                        else:
                            dual_errors.append(f"leanexport_ref_failed:rc={exp_ref.returncode}")
                    else:
                        dual_errors.append(f"ref_compile_failed:rc={ref_p.returncode}")

            if ndjson_text is not None:
                kwasm = self.kernel_wasm_path or resolve_default_kernel_wasm()
                nwasm = self.noetheron_wasm_path or resolve_default_noetheron_wasm()
                try:
                    prims = prepare_primitive_audit(ndjson_text)
                    if prims.violations:
                        dual_errors.append(f"kernel_primitives_violations:{prims.violations}")
                    else:
                        if prims.audit_text:
                            run_nanoda_kernel(prims.audit_text, prims.audit_targets[-1], kernel_wasm_path=kwasm)
                        if prims.string_text:
                            run_nanoda_kernel(prims.string_text, prims.string_targets[-1], kernel_wasm_path=kwasm)
                        nout = run_nanoda_kernel(prims.kernel_text, target.decl_name, kernel_wasm_path=kwasm)
                        nrep = dict(nout.get("report") or {})
                        nanoda_report = {
                            "ok": bool(nrep.get("ok")),
                            "proves_target": bool(nrep.get("proves_target")),
                            "changed_builtins": list(nrep.get("changed_builtins") or []),
                            "axioms": list(nrep.get("axioms") or []),
                            "decls_checked": int(nrep.get("decls_checked", 0)),
                            "raw_bytes": int(nout.get("raw_bytes", len(ndjson_text.encode("utf-8")))),
                            "wasm_elapsed_ms": float(nout.get("wasm_elapsed_ms", 0.0)),
                        }
                except (NanodaFastPathError, ValueError, RuntimeError) as exc:
                    dual_errors.append(f"nanoda_error:{scrub_local_paths(str(exc))[:240]}")
                    nanoda_report = {"ok": False, "proves_target": False, "changed_builtins": [], "raw_bytes": 0, "wasm_elapsed_ms": 0.0}

                try:
                    nd_path = td_p / "cand.ndjson"
                    nd_path.write_text(ndjson_text, encoding="utf-8")
                    bdag_bytes, _stats = export_ndjson_to_bdag(nd_path)
                    noetheron_report = run_noetheron_bdag_wasm(bdag_bytes, noetheron_wasm_path=nwasm)
                except Exception as exc:
                    dual_errors.append(f"noetheron_error:{scrub_local_paths(str(exc))[:240]}")
                    noetheron_report = {"ok": False, "rc": -1, "flags": -1, "h_sig": "", "wasm_elapsed_ms": 0.0}

            return {
                "stock_eval": stock_eval,
                "ndjson_text": ndjson_text,
                "reference_ndjson_text": ref_ndjson_text,
                "nanoda_report": nanoda_report,
                "noetheron_report": noetheron_report,
                "dual_errors": dual_errors,
            }

    def _run_lean_standard(self, target: ProverTarget, candidate_code: str) -> dict[str, Any]:
        if self.physproof_env_dir is None or not self.physproof_env_dir.is_dir():
            raise EngineLoopError(
                "Standard-tier verification with imports requires `physproof_env_dir` pointing to a hydrated Lake workspace."
            )
        parent_dir = str(self.scratch_root) if self.scratch_root is not None else None
        if parent_dir:
            Path(parent_dir).mkdir(parents=True, exist_ok=True)

        hdr = "\n".join(f"import {m}" for m in target.imports) + ("\n\n" if target.imports else "")
        src = f"{hdr}{candidate_code.rstrip()}\n\n#print axioms {target.decl_name}\n"

        with tempfile.TemporaryDirectory(prefix="pp-eng-std-", dir=parent_dir) as td:
            lean_file = Path(td) / "EngineStdCand.lean"
            lean_file.write_text(src, encoding="utf-8")

            if self.lake_lean_wrapper is not None and self.lake_lean_wrapper.is_file():
                cmd = [str(self.lake_lean_wrapper), str(self.physproof_env_dir), str(lean_file)]
                cwd = str(self.physproof_env_dir)
                use_extra_lock = False
            else:
                lean_bin, _, _ = locate_stock_lean_toolchain_bin(self.lean_version)
                lake_bin = lean_bin.parent / "lake"
                cmd = [str(lake_bin), "lean", str(lean_file)]
                cwd = str(self.physproof_env_dir)
                use_extra_lock = True

            env = os.environ.copy()
            elan_bin = str(Path.home() / ".elan" / "bin")
            if elan_bin not in env.get("PATH", "").split(os.pathsep):
                env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
            env["LAKE_ARTIFACT_CACHE"] = "false"
            env["LAKE_RESTORE_ARTIFACTS"] = "false"

            lock_ctx = _shared_lean_slot_lock(self.lock_dir) if use_extra_lock else _shared_lean_slot_lock(None)
            with lock_ctx:
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=cwd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                    rc = int(proc.returncode)
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                except subprocess.TimeoutExpired:
                    rc = 124
                    combined = f"lake_lean_timeout_after_{self.timeout_s}s"
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        clean_out = scrub_local_paths(combined).strip()
        diag_tail = _extract_candidate_diagnostics(clean_out, "EngineStdCand.lean", max_chars=700)
        ax_ok, axioms, ax_err = parse_print_axioms_strict(combined, target.decl_name)
        disallowed = sorted(a for a in axioms if a not in STANDARD_AXIOMS)
        verified = (rc == 0) and ax_ok and (not disallowed) and ("sorryAx" not in axioms)
        errors: list[str] = []
        if rc != 0:
            errors.append(diag_tail[-500:] if diag_tail else f"lake_lean_rc_{rc}")
        if not ax_ok:
            errors.append(ax_err)
        if disallowed:
            errors.append(f"disallowed_axioms:{disallowed}")

        return {
            "stock_eval": {
                "checked": True,
                "rc": rc,
                "verified": verified,
                "elapsed_ms": elapsed_ms,
                "axioms": axioms if ax_ok else [],
                "errors": errors,
                "raw_output_tail": diag_tail,
            },
            "ndjson_text": None,
            "reference_ndjson_text": None,
            "nanoda_report": None,
            "noetheron_report": None,
            "dual_errors": [],
        }

    def evaluate_candidate(self, target: ProverTarget, candidate_code: str) -> dict[str, Any]:
        """Run full local kernel verification (pure-`CIC_0` 2-kernel+BDAG or `standard` `lake lean`)."""
        if target.tier == "zero_axiom" and not target.imports:
            return self._run_lean_cic0(target, candidate_code)
        if target.tier == "standard" or target.imports:
            return self._run_lean_standard(target, candidate_code)
        raise EngineLoopError(f"Unsupported target tier {target.tier!r}")

    def make_slean_compatible_prober(self) -> Callable[[ProverTarget, Sequence[SeedSpec]], dict[str, Any]]:
        """Adapter exposing local stock Lean verification through `engine_loop.py`'s prober hook."""

        def _probe(target: ProverTarget, specs: Sequence[SeedSpec]) -> dict[str, Any]:
            verdicts: list[dict[str, Any]] = []
            accepted_ids: list[str] = []
            latencies: list[float] = []
            for spec in specs:
                res = self.evaluate_candidate(target, spec.code)
                se = res["stock_eval"]
                ok = bool(se.get("verified"))
                ms = float(se.get("elapsed_ms", 0.0))
                latencies.append(ms)
                if ok:
                    accepted_ids.append(spec.seed_id)
                verdicts.append(
                    {
                        "seed_id": spec.seed_id,
                        "accepted": ok,
                        "elapsed_ms": ms,
                        "axioms": list(se.get("axioms") or []),
                        "errors": list(se.get("errors") or []),
                        "prober_backend": "local_stock_lean_v4_37",
                    }
                )
            latencies_sorted = sorted(latencies)
            med = latencies_sorted[len(latencies_sorted) // 2] if latencies_sorted else 0.0
            return {
                "prober_backend": "local_stock_lean_v4_37",
                "accepted_seed_ids": accepted_ids,
                "median_seed_ms": med,
                "verdicts": verdicts,
            }

        return _probe

    def make_three_kernel_evaluator(
        self,
        *,
        claimant_id: str,
        blind_audits_provider: Callable[[ProverTarget, CandidateSeed], Sequence[Mapping[str, Any]]] | None = None,
        root_gates_passed: bool = False,
    ) -> Callable[[ProverTarget, CandidateSeed], ThreeKernelEvidence]:
        """Build a real local `ThreeKernelEvidence` evaluator for `run_closed_loop_engine_episode`."""

        def _eval(target: ProverTarget, seed: CandidateSeed) -> ThreeKernelEvidence:
            res = self.evaluate_candidate(target, seed.candidate_code)
            audits: Sequence[Mapping[str, Any]] = ()
            if blind_audits_provider is not None:
                audits = list(blind_audits_provider(target, seed))
            return ThreeKernelEvidence(
                claimant_id=claimant_id,
                stock_eval=res["stock_eval"],
                root_gates_passed=bool(root_gates_passed),
                ndjson_text=res["ndjson_text"],
                reference_ndjson_text=res["reference_ndjson_text"],
                nanoda_report=res["nanoda_report"],
                noetheron_report=res["noetheron_report"],
                blind_audits=audits,
            )

        return _eval


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Paired Exact McNemar Statistical Test & Automated Compiler-Only Repair
# ---------------------------------------------------------------------------
def exact_mcnemar_two_sided(
    b_engine_loop_only: int,
    c_single_worker_only: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute the two-sided exact binomial McNemar p-value on paired discordant counts `(b, c)`.

    Under H_0 (symmetric discordant probabilities, p = 1/2), conditional on
    m = b + c discordant pairs, B ~ Binomial(m, 1/2), and
        p_two_sided = min(1, 2 * sum_{i=0}^{min(b, c)} comb(m, i) / 2^m)   (1.0 if m == 0).
    """
    if (
        isinstance(b_engine_loop_only, bool)
        or not isinstance(b_engine_loop_only, int)
        or b_engine_loop_only < 0
        or isinstance(c_single_worker_only, bool)
        or not isinstance(c_single_worker_only, int)
        or c_single_worker_only < 0
    ):
        raise HeadToHeadFairnessError(
            "exact_mcnemar_two_sided requires non-negative integer discordant counts "
            f"(got b={b_engine_loop_only!r}, c={c_single_worker_only!r})"
        )
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise HeadToHeadFairnessError(f"exact_mcnemar_two_sided alpha must lie in (0, 1) (got {alpha!r})")

    m = b_engine_loop_only + c_single_worker_only
    if m == 0:
        p_val = 1.0
    else:
        k = min(b_engine_loop_only, c_single_worker_only)
        tail_num = sum(math.comb(m, i) for i in range(k + 1))
        p_val = min(1.0, (2 * tail_num) / float(1 << m))

    return {
        "test": "paired_exact_mcnemar_two_sided",
        "b_engine_loop_only": b_engine_loop_only,
        "c_single_worker_only": c_single_worker_only,
        "discordant_pairs": m,
        "p_value_two_sided": round(p_val, 8),
        "alpha": float(alpha),
        "significant_at_alpha": bool(m > 0 and p_val < float(alpha)),
    }


def format_raw_compiler_diagnostics(
    *,
    stock_raw_output_tail: str = "",
    stock_errors: Sequence[str] = (),
    prefilter_errors: Sequence[str] = (),
    dual_errors: Sequence[str] = (),
    failure_reason: str = "",
) -> str:
    """Build a deterministic, arm-identical raw diagnostics string strictly from verifier output."""
    parts: list[str] = []
    clean_pre = [scrub_local_paths(str(e)).strip() for e in prefilter_errors if str(e).strip()]
    if clean_pre:
        parts.append("PREFILTER_ERRORS:\n" + "\n".join(clean_pre))
    clean_se = [scrub_local_paths(str(e)).strip() for e in stock_errors if str(e).strip()]
    if clean_se:
        parts.append("STOCK_LEAN_ERRORS:\n" + "\n".join(clean_se))
    clean_de = [scrub_local_paths(str(e)).strip() for e in dual_errors if str(e).strip()]
    if clean_de:
        parts.append("DUAL_KERNEL_ERRORS:\n" + "\n".join(clean_de))
    clean_tail = scrub_local_paths(str(stock_raw_output_tail or "")).strip()
    if clean_tail:
        parts.append("RAW_OUTPUT_TAIL:\n" + clean_tail)
    if not parts:
        fr = scrub_local_paths(str(failure_reason or "")).strip()
        return fr or "(no_compiler_output)"
    return "\n\n".join(parts)


def build_compiler_only_repair_prompt(
    base_task_prompt: str,
    *,
    round_idx: int,
    target_id: str,
    raw_compiler_diagnostics: str,
    previous_gate_verdicts: Mapping[str, str],
    previous_axioms: Sequence[str] = (),
) -> str:
    """Construct a strictly automated compiler-only repair prompt with zero prose diagnosis or hints."""
    if isinstance(round_idx, bool) or not isinstance(round_idx, int) or round_idx < 2:
        raise HeadToHeadFairnessError(f"Repair prompt requires round_idx >= 2 (got {round_idx!r})")
    clean_diag = scrub_local_paths(str(raw_compiler_diagnostics or "")).strip() or "(no_compiler_output)"
    gates_line = ", ".join(f"{k}={previous_gate_verdicts[k]}" for k in sorted(previous_gate_verdicts))
    axioms_line = ", ".join(str(a) for a in previous_axioms) if previous_axioms else "[]"
    prompt = (
        f"{base_task_prompt.rstrip()}\n\n"
        f"[AUTOMATED_COMPILER_REPAIR_ROUND={round_idx} TARGET={target_id}]\n"
        f"PREVIOUS_GATE_VERDICTS: {gates_line}\n"
        f"PREVIOUS_AXIOMS: [{axioms_line}]\n"
        f"RAW_KERNEL_DIAGNOSTICS:\n"
        f"{clean_diag}\n"
    )
    assert_zero_pii(prompt, context="compiler_only_repair_prompt")
    return prompt


def build_expected_compiler_only_repair_prompt(
    prev_attempt: Mapping[str, Any],
    *,
    round1_prompt_text: str,
    next_round_idx: int,
) -> str:
    """Deterministically reconstruct the exact verbatim compiler-only repair prompt from `prev_attempt`."""
    km = prev_attempt.get("kernel_metrics")
    if (
        not isinstance(km, Mapping)
        or not isinstance(km.get("raw_compiler_diagnostics"), str)
        or not km["raw_compiler_diagnostics"].strip()
    ):
        raise HeadToHeadFairnessError(
            f"Previous attempt on {prev_attempt.get('target_id')!r} missing non-empty kernel_metrics.raw_compiler_diagnostics"
        )
    return build_compiler_only_repair_prompt(
        round1_prompt_text,
        round_idx=next_round_idx,
        target_id=str(prev_attempt["target_id"]),
        raw_compiler_diagnostics=km["raw_compiler_diagnostics"],
        previous_gate_verdicts=prev_attempt.get("gate_verdicts") or {},
        previous_axioms=list(km.get("axioms") or ()),
    )


# ---------------------------------------------------------------------------
# Pre-Registered Head-to-Head Comparison Harness (`engine_loop` vs Single Worker)
# ---------------------------------------------------------------------------
def _compute_protocol_sha256(core: Mapping[str, Any]) -> str:
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_prompt_substrings_by_tier(
    raw: Mapping[str, Sequence[str]] | None,
) -> dict[str, list[str]]:
    if not raw:
        return {}
    out: dict[str, list[str]] = {}
    for tier_k in sorted(raw.keys()):
        tk = str(tier_k).strip()
        if not tk:
            continue
        subs = sorted({str(s) for s in (raw[tier_k] or ()) if str(s)})
        if subs:
            out[tk] = subs
    return out


def create_head_to_head_protocol(
    *,
    protocol_id: str,
    model_id: str,
    targets: Sequence[ProverTarget],
    total_token_budget: int,
    max_attempts_per_target: int,
    success_rule: str = "kernel_verified_strict",
    token_budget_per_target: int | None = None,
    excluded_evolve_ids: Sequence[str] = (),
    required_prompt_substrings_by_tier: Mapping[str, Sequence[str]] | None = None,
    forbidden_prompt_substrings: Sequence[str] = (),
    require_shared_round1_task_block: bool = False,
    compiler_only_repair: bool = False,
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Pre-register a fair, immutable head-to-head comparison protocol BEFORE running either arm."""
    assert_autonomous_rsi_allowed(AUTONOMOUS_RSI_DEFAULT_ENABLED)
    mspec = assert_engine_model_allowed(model_id, allow_claude=allow_claude)
    pid = str(protocol_id or "").strip()
    if not pid:
        raise HeadToHeadFairnessError("protocol_id must be non-empty.")
    if isinstance(total_token_budget, bool) or not isinstance(total_token_budget, int) or total_token_budget <= 0:
        raise HeadToHeadFairnessError(f"total_token_budget must be a positive int (got {total_token_budget!r})")
    if (
        isinstance(max_attempts_per_target, bool)
        or not isinstance(max_attempts_per_target, int)
        or max_attempts_per_target <= 0
    ):
        raise HeadToHeadFairnessError(
            f"max_attempts_per_target must be a positive int (got {max_attempts_per_target!r})"
        )
    if token_budget_per_target is not None and (
        isinstance(token_budget_per_target, bool)
        or not isinstance(token_budget_per_target, int)
        or token_budget_per_target <= 0
    ):
        raise HeadToHeadFairnessError(
            f"token_budget_per_target must be positive int or None (got {token_budget_per_target!r})"
        )
    if success_rule not in ALLOWED_H2H_SUCCESS_RULES:
        raise HeadToHeadFairnessError(
            f"Unsupported success_rule {success_rule!r}; expected one of {sorted(ALLOWED_H2H_SUCCESS_RULES)}"
        )
    if not targets:
        raise HeadToHeadFairnessError("Head-to-head protocol requires at least one unseen target.")

    target_ids = [t.target_id for t in targets]
    if len(set(target_ids)) != len(target_ids):
        raise HeadToHeadFairnessError("Duplicate target_ids in head-to-head protocol.")

    excl = sorted({str(x).strip() for x in excluded_evolve_ids if str(x).strip()})
    overlap = sorted(set(target_ids) & set(excl))
    if overlap:
        raise HeldOutLeakageError(
            f"Unseen head-to-head targets overlap ForgeSIM evolve set: {overlap}"
        )

    req_by_tier = _normalize_prompt_substrings_by_tier(required_prompt_substrings_by_tier)
    forb_subs = sorted({str(s) for s in (forbidden_prompt_substrings or ()) if str(s)})

    core = {
        "schema": SCHEMA_HEAD_TO_HEAD_PROTOCOL,
        "protocol_id": pid,
        "model_id": str(model_id),
        "model_canonical_id": mspec["canonical_id"],
        "total_token_budget": int(total_token_budget),
        "token_budget_per_target": int(token_budget_per_target) if token_budget_per_target is not None else None,
        "max_attempts_per_target": int(max_attempts_per_target),
        "success_rule": success_rule,
        "statistical_test": "paired_exact_mcnemar_two_sided",
        "target_ids": target_ids,
        "target_statement_hashes": {t.target_id: t.statement_sha256 for t in targets},
        "targets": [t.to_dict() for t in targets],
        "excluded_evolve_ids": excl,
        "required_prompt_substrings_by_tier": req_by_tier,
        "forbidden_prompt_substrings": forb_subs,
        "require_shared_round1_task_block": bool(require_shared_round1_task_block),
        "compiler_only_repair": bool(compiler_only_repair),
    }
    proto = {
        **core,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "protocol_sha256": _compute_protocol_sha256(core),
    }
    assert_zero_pii(json.dumps(proto, sort_keys=True), context="head_to_head_protocol")
    return proto


def validate_head_to_head_protocol(
    protocol: Mapping[str, Any],
    *,
    allow_claude: bool = True,
) -> None:
    """Fail-closed integrity check of a pre-registered `physproof-engine-h2h-protocol/v1` document."""
    if not isinstance(protocol, Mapping) or protocol.get("schema") != SCHEMA_HEAD_TO_HEAD_PROTOCOL:
        raise HeadToHeadFairnessError(f"Invalid head-to-head protocol schema: {protocol.get('schema')!r}")
    assert_engine_model_allowed(str(protocol.get("model_id") or ""), allow_claude=allow_claude)
    tids = list(protocol.get("target_ids") or [])
    excl = list(protocol.get("excluded_evolve_ids") or [])
    overlap = sorted(set(tids) & set(excl))
    if overlap:
        raise HeldOutLeakageError(f"Protocol unseen target_ids overlap excluded_evolve_ids: {overlap}")
    core_keys = (
        "schema",
        "protocol_id",
        "model_id",
        "model_canonical_id",
        "total_token_budget",
        "token_budget_per_target",
        "max_attempts_per_target",
        "success_rule",
        "statistical_test",
        "target_ids",
        "target_statement_hashes",
        "targets",
        "excluded_evolve_ids",
        "required_prompt_substrings_by_tier",
        "forbidden_prompt_substrings",
        "require_shared_round1_task_block",
        "compiler_only_repair",
    )
    core = {k: protocol.get(k) for k in core_keys}
    expected_sha = _compute_protocol_sha256(core)
    if protocol.get("protocol_sha256") != expected_sha:
        raise HeadToHeadFairnessError(
            f"Pre-registered protocol_sha256 mismatch: got {protocol.get('protocol_sha256')!r}, expected {expected_sha!r}"
        )
    assert_zero_pii(json.dumps(dict(protocol), sort_keys=True), context="validate_head_to_head_protocol")


def _attempt_satisfies_rule(rec: Mapping[str, Any], success_rule: str) -> bool:
    gv = rec.get("gate_verdicts") or {}
    if success_rule == "three_kernel_and_blind_audit_promoted":
        return bool(rec.get("promoted")) and all(
            gv.get(k) == "pass" for k in ("model_policy", *PROMOTION_GATE_KEYS)
        )
    if success_rule == "kernel_verified_strict":
        req = (
            "model_policy",
            "prefilter_statement_pin",
            "prefilter_forbidden_tactics",
            "prefilter_epistemic_interlock",
            "source_and_cone",
            "stock_lean_v4_37",
            "dual_kernel_cic0",
        )
        return all(gv.get(k) == "pass" for k in req)
    raise HeadToHeadFairnessError(f"Unsupported success_rule {success_rule!r}")


def _validate_arm_attempts(
    arm_name: str,
    protocol: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
    *,
    allow_claude: bool = True,
) -> dict[str, Any]:
    target_ids = list(protocol["target_ids"])
    target_set = set(target_ids)
    excluded_set = set(protocol.get("excluded_evolve_ids") or [])
    expected_model = str(protocol["model_canonical_id"])
    total_budget = int(protocol["total_token_budget"])
    per_target_budget = protocol.get("token_budget_per_target")
    max_att = int(protocol["max_attempts_per_target"])
    success_rule = str(protocol["success_rule"])
    tiers_by_id = {str(t["target_id"]): str(t["tier"]) for t in (protocol.get("targets") or [])}
    req_by_tier = _normalize_prompt_substrings_by_tier(protocol.get("required_prompt_substrings_by_tier"))
    forb_subs = [str(s) for s in (protocol.get("forbidden_prompt_substrings") or ()) if str(s)]
    compiler_only_repair = bool(protocol.get("compiler_only_repair", False))

    per_target_attempts: dict[str, list[dict[str, Any]]] = {tid: [] for tid in target_ids}
    total_tokens = 0
    total_wall_ms = 0.0

    for idx, raw in enumerate(attempts, start=1):
        validate_attempt_receipt(raw, allow_claude=allow_claude)
        rec = dict(raw)
        tid = str(rec["target_id"])
        if tid in excluded_set:
            raise HeldOutLeakageError(f"{arm_name} attempt {idx} targets excluded_evolve target {tid!r}")
        if tid not in target_set:
            raise HeadToHeadFairnessError(
                f"{arm_name} attempt {idx} targets unregistered target_id {tid!r}"
            )
        if str(rec["model_canonical_id"]) != expected_model:
            raise HeadToHeadFairnessError(
                f"{arm_name} model mismatch on attempt {idx}: got {rec['model_canonical_id']!r}, expected {expected_model!r}"
            )
        prompt_text = str(rec.get("prompt_text") or "")
        for forb in forb_subs:
            if forb in prompt_text:
                raise HeadToHeadFairnessError(
                    f"{arm_name} attempt {idx} on {tid!r} contains forbidden prompt substring {forb!r}"
                )
        if int(rec["round_idx"]) == 1:
            tier = tiers_by_id.get(tid, str(rec.get("tier") or ""))
            for req_sub in req_by_tier.get(tier, ()):
                if req_sub not in prompt_text:
                    raise HeadToHeadFairnessError(
                        f"{arm_name} round-1 prompt on {tid!r} (tier={tier!r}) missing required rule substring {req_sub!r}"
                    )
        toks = int(rec["tokens"]["total_tokens"])
        total_tokens += toks
        total_wall_ms += float(rec["wall_time_ms"])
        per_target_attempts[tid].append(rec)

    if total_tokens > total_budget:
        raise HeadToHeadFairnessError(
            f"{arm_name} exceeded pre-registered total_token_budget: {total_tokens} > {total_budget}"
        )

    per_target_summary: dict[str, dict[str, Any]] = {}
    round1_prompts: dict[str, str] = {}
    solved_count = 0
    cold_r1_solved_count = 0
    compiler_or_gate_refused_attempts = 0
    compiled_kernel_verified_attempts = 0
    compiled_lacking_audit_attempts = 0
    fully_promoted_attempts = 0

    for tid in target_ids:
        t_atts = sorted(per_target_attempts[tid], key=lambda r: (int(r["round_idx"]), int(r["attempt_idx"])))
        if len(t_atts) > max_att:
            raise HeadToHeadFairnessError(
                f"{arm_name} exceeded max_attempts_per_target ({max_att}) on {tid!r}: got {len(t_atts)}"
            )
        for expected_r, rec in enumerate(t_atts, start=1):
            if int(rec["round_idx"]) != expected_r:
                raise HeadToHeadFairnessError(
                    f"{arm_name} non-contiguous round_idx on {tid!r}: expected {expected_r}, got {rec['round_idx']!r}"
                )
        if compiler_only_repair and len(t_atts) >= 2:
            r1_prompt = str(t_atts[0]["prompt_text"])
            for pos in range(1, len(t_atts)):
                prev_rec = t_atts[pos - 1]
                curr_rec = t_atts[pos]
                expected_repair_prompt = build_expected_compiler_only_repair_prompt(
                    prev_rec,
                    round1_prompt_text=r1_prompt,
                    next_round_idx=int(curr_rec["round_idx"]),
                )
                if str(curr_rec["prompt_text"]) != expected_repair_prompt:
                    raise HeadToHeadFairnessError(
                        f"{arm_name} round-{curr_rec['round_idx']} prompt on {tid!r} does not match verbatim compiler-only repair prompt"
                    )
        t_tokens = sum(int(r["tokens"]["total_tokens"]) for r in t_atts)
        if per_target_budget is not None and t_tokens > int(per_target_budget):
            raise HeadToHeadFairnessError(
                f"{arm_name} exceeded token_budget_per_target ({per_target_budget}) on {tid!r}: got {t_tokens}"
            )
        if t_atts and int(t_atts[0]["round_idx"]) == 1:
            round1_prompts[tid] = str(t_atts[0]["prompt_text"])
        for rec in t_atts:
            if bool(rec.get("promoted")):
                fully_promoted_attempts += 1
                compiled_kernel_verified_attempts += 1
            elif _attempt_satisfies_rule(rec, "kernel_verified_strict"):
                compiled_kernel_verified_attempts += 1
                compiled_lacking_audit_attempts += 1
            else:
                compiler_or_gate_refused_attempts += 1
        solved = any(_attempt_satisfies_rule(r, success_rule) for r in t_atts)
        cold_r1 = bool(t_atts) and _attempt_satisfies_rule(t_atts[0], success_rule)
        if solved:
            solved_count += 1
        if cold_r1:
            cold_r1_solved_count += 1
        first_solved_round = next(
            (int(r["round_idx"]) for r in t_atts if _attempt_satisfies_rule(r, success_rule)),
            None,
        )
        last_failure = "" if solved else (str(t_atts[-1].get("failure_reason") or "unsolved") if t_atts else "no_attempts")
        per_target_summary[tid] = {
            "attempts": len(t_atts),
            "solved": solved,
            "cold_round1_solved": cold_r1,
            "first_solved_round": first_solved_round,
            "total_tokens": t_tokens,
            "wall_time_ms": round(sum(float(r["wall_time_ms"]) for r in t_atts), 3),
            "last_failure_reason": last_failure,
        }

    return {
        "arm": arm_name,
        "model_canonical_id": expected_model,
        "solved_count": solved_count,
        "cold_round1_solved_count": cold_r1_solved_count,
        "total_targets": len(target_ids),
        "solve_rate": round(solved_count / float(len(target_ids)), 4),
        "cold_round1_solve_rate": round(cold_r1_solved_count / float(len(target_ids)), 4),
        "total_attempts": len(attempts),
        "outcome_breakdown": {
            "compiler_or_gate_refused_attempts": compiler_or_gate_refused_attempts,
            "compiled_kernel_verified_attempts": compiled_kernel_verified_attempts,
            "compiled_lacking_audit_attempts": compiled_lacking_audit_attempts,
            "fully_promoted_attempts": fully_promoted_attempts,
        },
        "total_tokens": total_tokens,
        "token_budget_utilization": round(total_tokens / float(total_budget), 4),
        "total_wall_time_ms": round(total_wall_ms, 3),
        "attempt_summary": summarize_attempt_receipts(attempts),
        "per_target": per_target_summary,
        "_round1_prompts": round1_prompts,
    }


def _paired_outcome_summary(
    tids: Sequence[str],
    loop_per_target: Mapping[str, Mapping[str, Any]],
    single_per_target: Mapping[str, Mapping[str, Any]],
    *,
    field: str,
) -> dict[str, Any]:
    both: list[str] = []
    loop_only: list[str] = []
    single_only: list[str] = []
    neither: list[str] = []
    for tid in tids:
        lv = bool(loop_per_target[tid][field])
        sv = bool(single_per_target[tid][field])
        if lv and sv:
            both.append(tid)
        elif lv and not sv:
            loop_only.append(tid)
        elif not lv and sv:
            single_only.append(tid)
        else:
            neither.append(tid)
    return {
        "n_paired": len(tids),
        "both_solved": len(both),
        "engine_loop_only": len(loop_only),
        "single_worker_only": len(single_only),
        "neither_solved": len(neither),
        "delta": len(loop_only) - len(single_only),
        "mcnemar_exact": exact_mcnemar_two_sided(len(loop_only), len(single_only)),
    }


def evaluate_head_to_head_comparison(
    protocol: Mapping[str, Any],
    *,
    engine_loop_attempts: Sequence[Mapping[str, Any]],
    single_worker_attempts: Sequence[Mapping[str, Any]],
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Compare `engine_loop` vs `single_worker` fail-closed under the pre-registered protocol."""
    validate_head_to_head_protocol(protocol, allow_claude=allow_claude)
    loop_res = _validate_arm_attempts("engine_loop", protocol, engine_loop_attempts, allow_claude=allow_claude)
    single_res = _validate_arm_attempts("single_worker", protocol, single_worker_attempts, allow_claude=allow_claude)

    loop_r1_prompts = loop_res.pop("_round1_prompts")
    single_r1_prompts = single_res.pop("_round1_prompts")

    if bool(protocol.get("require_shared_round1_task_block", False)):
        for tid in protocol["target_ids"]:
            sp = single_r1_prompts.get(tid)
            lp = loop_r1_prompts.get(tid)
            if not sp or not lp or sp not in lp:
                raise HeadToHeadFairnessError(
                    f"Shared Round-1 task-block check failed on {tid!r}: single_worker Round-1 prompt must appear verbatim in engine_loop Round-1 prompt"
                )

    both_solved: list[str] = []
    loop_only: list[str] = []
    single_only: list[str] = []
    neither_solved: list[str] = []
    per_target_rows: list[dict[str, Any]] = []
    tiers = {str(t["target_id"]): str(t["tier"]) for t in (protocol.get("targets") or [])}

    for tid in protocol["target_ids"]:
        ls = loop_res["per_target"][tid]
        ss = single_res["per_target"][tid]
        if ls["solved"] and ss["solved"]:
            both_solved.append(tid)
        elif ls["solved"] and not ss["solved"]:
            loop_only.append(tid)
        elif not ls["solved"] and ss["solved"]:
            single_only.append(tid)
        else:
            neither_solved.append(tid)
        per_target_rows.append(
            {
                "target_id": tid,
                "tier": tiers.get(tid, "unknown"),
                "engine_loop_solved": ls["solved"],
                "single_worker_solved": ss["solved"],
                "engine_loop_cold_r1": ls["cold_round1_solved"],
                "single_worker_cold_r1": ss["cold_round1_solved"],
                "engine_loop_attempts": ls["attempts"],
                "single_worker_attempts": ss["attempts"],
                "engine_loop_tokens": ls["total_tokens"],
                "single_worker_tokens": ss["total_tokens"],
                "engine_loop_last_failure": ls["last_failure_reason"],
                "single_worker_last_failure": ss["last_failure_reason"],
            }
        )

    delta = int(loop_res["solved_count"]) - int(single_res["solved_count"])
    cold_delta = int(loop_res["cold_round1_solved_count"]) - int(single_res["cold_round1_solved_count"])
    verdict = "engine_loop_ahead" if delta > 0 else ("tied" if delta == 0 else "single_worker_ahead")

    overall_solved_stats = _paired_outcome_summary(
        protocol["target_ids"],
        loop_res["per_target"],
        single_res["per_target"],
        field="solved",
    )
    overall_r1_stats = _paired_outcome_summary(
        protocol["target_ids"],
        loop_res["per_target"],
        single_res["per_target"],
        field="cold_round1_solved",
    )
    by_tier_stats: dict[str, Any] = {}
    for tier_name in sorted({tiers.get(tid, "unknown") for tid in protocol["target_ids"]}):
        tier_tids = [tid for tid in protocol["target_ids"] if tiers.get(tid, "unknown") == tier_name]
        by_tier_stats[tier_name] = {
            "total_targets": len(tier_tids),
            "engine_loop_solved": sum(1 for tid in tier_tids if loop_res["per_target"][tid]["solved"]),
            "single_worker_solved": sum(1 for tid in tier_tids if single_res["per_target"][tid]["solved"]),
            "engine_loop_cold_r1": sum(1 for tid in tier_tids if loop_res["per_target"][tid]["cold_round1_solved"]),
            "single_worker_cold_r1": sum(1 for tid in tier_tids if single_res["per_target"][tid]["cold_round1_solved"]),
            "engine_loop_attempts": sum(int(loop_res["per_target"][tid]["attempts"]) for tid in tier_tids),
            "single_worker_attempts": sum(int(single_res["per_target"][tid]["attempts"]) for tid in tier_tids),
            "engine_loop_tokens": sum(int(loop_res["per_target"][tid]["total_tokens"]) for tid in tier_tids),
            "single_worker_tokens": sum(int(single_res["per_target"][tid]["total_tokens"]) for tid in tier_tids),
            "solved": _paired_outcome_summary(
                tier_tids,
                loop_res["per_target"],
                single_res["per_target"],
                field="solved",
            ),
            "cold_round1": _paired_outcome_summary(
                tier_tids,
                loop_res["per_target"],
                single_res["per_target"],
                field="cold_round1_solved",
            ),
        }

    report = {
        "schema": SCHEMA_HEAD_TO_HEAD_REPORT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["protocol_sha256"],
        "model_canonical_id": protocol["model_canonical_id"],
        "success_rule": protocol["success_rule"],
        "total_token_budget": protocol["total_token_budget"],
        "max_attempts_per_target": protocol["max_attempts_per_target"],
        "total_targets": len(protocol["target_ids"]),
        "engine_loop": loop_res,
        "single_worker": single_res,
        "solved_delta": delta,
        "cold_round1_solved_delta": cold_delta,
        "verdict": verdict,
        "paired_contingency": {
            "both_solved": both_solved,
            "engine_loop_only": loop_only,
            "single_worker_only": single_only,
            "neither_solved": neither_solved,
        },
        "statistical_test": {
            "method": "paired_exact_mcnemar_two_sided",
            "overall_solved": overall_solved_stats,
            "overall_cold_round1": overall_r1_stats,
            "by_tier": by_tier_stats,
        },
        "per_target": per_target_rows,
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="head_to_head_report")
    return report


# ---------------------------------------------------------------------------
# Manual CLI (`probe-attempt`, `compare-h2h`)
# ---------------------------------------------------------------------------
def _target_from_dict(d: Mapping[str, Any]) -> ProverTarget:
    return make_prover_target(
        target_id=str(d["target_id"]),
        niche=str(d.get("niche") or "unseen"),
        tier=str(d["tier"]),
        imports=tuple(d.get("imports") or ()),
        frontier_cone=str(d.get("frontier_cone") or "UnseenEval"),
        difficulty=str(d.get("difficulty") or "hard"),
        statement_code=str(d["statement_code"]),
    )


def run_manual_probe_attempt(
    *,
    protocol: Mapping[str, Any],
    arm: str,
    target_id: str,
    round_idx: int,
    seed: str | int,
    prompt_text: str,
    candidate_code: str,
    first_unjustified_step: str,
    log_path: Path,
    verifier: LocalThreeKernelVerifier,
    generation_ms: float = 0.0,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    token_accounting_mode: str = "deterministic_utf8_div4_estimate",
    extra_kernel_metrics: Mapping[str, Any] | None = None,
    blind_audits: Sequence[Mapping[str, Any]] = (),
    root_gates_passed: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one manual candidate attempt under a pre-registered protocol and append its JSONL receipt."""
    assert_autonomous_rsi_allowed(AUTONOMOUS_RSI_DEFAULT_ENABLED)
    validate_head_to_head_protocol(protocol)
    if arm not in ("engine_loop", "single_worker"):
        raise HeadToHeadFairnessError(f"Unsupported arm {arm!r}")
    targets_by_id = {str(t["target_id"]): _target_from_dict(t) for t in protocol["targets"]}
    if target_id not in targets_by_id:
        raise HeadToHeadFairnessError(f"target_id {target_id!r} not in protocol {protocol['protocol_id']!r}")
    target = targets_by_id[target_id]

    existing = AttemptReceiptLog.load_jsonl(log_path) if log_path.is_file() else []
    target_prev = [r for r in existing if r["target_id"] == target_id]
    if len(target_prev) >= int(protocol["max_attempts_per_target"]):
        raise HeadToHeadFairnessError(
            f"{arm} already reached max_attempts_per_target={protocol['max_attempts_per_target']} for {target_id!r}"
        )
    used_tokens = sum(int(r["tokens"]["total_tokens"]) for r in existing)
    pt_eff = (
        int(prompt_tokens)
        if (prompt_tokens is not None and prompt_tokens > 0)
        else estimate_tokens_utf8_div4(scrub_local_paths(prompt_text))
    )
    ct_eff = (
        int(completion_tokens)
        if (completion_tokens is not None and completion_tokens > 0)
        else estimate_tokens_utf8_div4(candidate_code)
    )
    cand_tokens = pt_eff + ct_eff
    if used_tokens + cand_tokens > int(protocol["total_token_budget"]):
        raise HeadToHeadFairnessError(
            f"{arm} would exceed total_token_budget: {used_tokens} + {cand_tokens} > {protocol['total_token_budget']}"
        )
    per_t_cap = protocol.get("token_budget_per_target")
    used_target_tokens = sum(int(r["tokens"]["total_tokens"]) for r in target_prev)
    if per_t_cap is not None and used_target_tokens + cand_tokens > int(per_t_cap):
        raise HeadToHeadFairnessError(
            f"{arm} would exceed token_budget_per_target ({per_t_cap}) on {target_id!r}"
        )

    attempt_idx = len(existing) + 1
    seed_id = f"{arm}_{target_id}_r{round_idx}_a{attempt_idx}"
    cseed = CandidateSeed(
        seed_id=seed_id,
        candidate_code=candidate_code,
        model_id=str(protocol["model_id"]),
        first_unjustified_step=first_unjustified_step or f"{arm}_attempt_round_{round_idx}",
        prompt_text=prompt_text,
        sampling_seed=seed,
        generation_ms=generation_ms,
    )

    t_pre0 = time.perf_counter()
    pre_det = validate_candidate_seed_detailed(target, cseed)
    pre_ms = round((time.perf_counter() - t_pre0) * 1000.0, 3)

    t_k0 = time.perf_counter()
    eval_res = verifier.evaluate_candidate(target, candidate_code)
    ker_ms = round((time.perf_counter() - t_k0) * 1000.0, 3)

    se = eval_res["stock_eval"]
    ev = ThreeKernelEvidence(
        claimant_id=f"{arm}_worker",
        stock_eval=se,
        root_gates_passed=bool(root_gates_passed),
        ndjson_text=eval_res["ndjson_text"],
        reference_ndjson_text=eval_res["reference_ndjson_text"],
        nanoda_report=eval_res["nanoda_report"],
        noetheron_report=eval_res["noetheron_report"],
        blind_audits=blind_audits,
    )
    verdict = verify_three_kernel_promotion_gate(target, candidate_code, ev)

    gmap: dict[str, str] = {k: "skipped" for k in REQUIRED_ATTEMPT_GATE_KEYS}
    for gk, gv in pre_det["gate_verdicts"].items():
        gmap[gk] = str(gv)
    gmap["prober"] = "pass" if se.get("verified") else "fail"
    for gk in PROMOTION_GATE_KEYS:
        gmap[gk] = "pass" if verdict.gate_checks.get(gk) else "fail"

    violations = list(pre_det["errors"]) + [v for v in verdict.violations if v not in pre_det["errors"]] + list(eval_res["dual_errors"])
    promoted = bool(verdict.promoted)
    if promoted:
        failure_reason = ""
    elif not pre_det["passed"]:
        failure_reason = f"prefilter_rejected:{pre_det['errors'][0]}"
    elif not se.get("verified"):
        first_err = (se.get("errors") or ["stock_lean_failed"])[0]
        failure_reason = f"stock_lean_failed:{first_err[:240]}"
    else:
        fg = ",".join(verdict.failed_gates) or "promotion_gate"
        first_v = verdict.violations[0] if verdict.violations else fg
        failure_reason = f"promotion_gate_failed:{fg}:{first_v[:240]}"

    nanoda = eval_res["nanoda_report"] or {}
    noeth = eval_res["noetheron_report"] or {}
    raw_compiler_diagnostics = format_raw_compiler_diagnostics(
        stock_raw_output_tail=str(se.get("raw_output_tail") or ""),
        stock_errors=se.get("errors") or (),
        prefilter_errors=pre_det["errors"],
        dual_errors=eval_res["dual_errors"],
        failure_reason=failure_reason,
    )
    kernel_metrics = {
        "proof_loc_ratio": pre_det["proof_loc_ratio"],
        "stock_rc": se.get("rc"),
        "stock_verified": se.get("verified"),
        "stock_elapsed_ms": se.get("elapsed_ms"),
        "axioms": list(se.get("axioms") or []),
        "raw_compiler_diagnostics": raw_compiler_diagnostics,
        "nanoda_ok": nanoda.get("ok"),
        "nanoda_proves_target": nanoda.get("proves_target"),
        "nanoda_decls_checked": nanoda.get("decls_checked"),
        "nanoda_wasm_ms": nanoda.get("wasm_elapsed_ms"),
        "noetheron_ok": noeth.get("ok"),
        "noetheron_rc": noeth.get("rc"),
        "noetheron_flags": noeth.get("flags"),
        "noetheron_hsig": noeth.get("h_sig"),
        "noetheron_wasm_ms": noeth.get("wasm_elapsed_ms"),
        **dict(extra_kernel_metrics or {}),
    }

    rec = build_attempt_receipt(
        episode_id=f"{protocol['protocol_id']}:{arm}:{target_id}",
        target=target,
        split_name="unseen_eval",
        round_idx=round_idx,
        attempt_idx=attempt_idx,
        seed_id=seed_id,
        model_id=str(protocol["model_id"]),
        seed=seed,
        prompt_text=prompt_text,
        candidate_code=candidate_code,
        first_unjustified_step=cseed.first_unjustified_step,
        gate_verdicts=gmap,
        promoted=promoted,
        failure_reason=failure_reason,
        violations=violations,
        prompt_tokens=pt_eff,
        completion_tokens=ct_eff,
        token_accounting_mode=token_accounting_mode,
        generation_ms=generation_ms,
        prefilter_ms=pre_ms,
        prober_ms=float(se.get("elapsed_ms", 0.0)),
        kernel_eval_ms=ker_ms,
        kernel_metrics=kernel_metrics,
    )
    logger = AttemptReceiptLog(jsonl_path=log_path)
    logger.record(rec)

    # Feedback returned to the calling worker carries the exact logged raw diagnostics so
    # automated compiler-only repair is reproducible verbatim from the JSONL log for both arms.
    if arm == "single_worker":
        feedback = {
            "arm": "single_worker",
            "target_id": target_id,
            "round_idx": round_idx,
            "lean_rc": se.get("rc"),
            "lean_output_tail": se.get("raw_output_tail", ""),
            "raw_compiler_diagnostics": raw_compiler_diagnostics,
            "tokens_used_total": used_tokens + rec["tokens"]["total_tokens"],
            "token_budget_remaining": int(protocol["total_token_budget"]) - (used_tokens + rec["tokens"]["total_tokens"]),
            "attempts_used_on_target": len(target_prev) + 1,
            "attempts_remaining_on_target": int(protocol["max_attempts_per_target"]) - (len(target_prev) + 1),
        }
    else:
        rule_ok = _attempt_satisfies_rule(rec, str(protocol["success_rule"]))
        feedback = {
            "arm": "engine_loop",
            "target_id": target_id,
            "round_idx": round_idx,
            "satisfies_success_rule": rule_ok,
            "gate_verdicts": rec["gate_verdicts"],
            "failure_reason": rec["failure_reason"],
            "violations": rec["violations"],
            "proof_loc_ratio": pre_det["proof_loc_ratio"],
            "axioms": list(se.get("axioms") or []),
            "lean_rc": se.get("rc"),
            "lean_output_tail": se.get("raw_output_tail", ""),
            "raw_compiler_diagnostics": raw_compiler_diagnostics,
            "tokens_used_total": used_tokens + rec["tokens"]["total_tokens"],
            "token_budget_remaining": int(protocol["total_token_budget"]) - (used_tokens + rec["tokens"]["total_tokens"]),
            "attempts_used_on_target": len(target_prev) + 1,
            "attempts_remaining_on_target": int(protocol["max_attempts_per_target"]) - (len(target_prev) + 1),
        }
    return rec, feedback


def main(argv: Sequence[str] | None = None) -> int:
    assert_autonomous_rsi_allowed(AUTONOMOUS_RSI_DEFAULT_ENABLED)
    ap = argparse.ArgumentParser(
        description="Manual real-kernel runner & pre-registered head-to-head evaluator for forge/engine_loop.py."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_att = sub.add_parser("probe-attempt", help="Submit one manual candidate proof under a pre-registered protocol.")
    p_att.add_argument("--protocol", required=True, help="Path to pre-registered protocol JSON")
    p_att.add_argument("--arm", required=True, choices=("engine_loop", "single_worker"))
    p_att.add_argument("--target-id", required=True)
    p_att.add_argument("--round", type=int, required=True)
    p_att.add_argument("--seed", required=True)
    p_att.add_argument("--prompt-file", required=True)
    p_att.add_argument("--code-file", required=True)
    p_att.add_argument("--first-unjustified-step", default="manual_attempt")
    p_att.add_argument("--generation-ms", type=float, default=0.0)
    p_att.add_argument("--prompt-tokens", type=int, default=0)
    p_att.add_argument("--completion-tokens", type=int, default=0)
    p_att.add_argument("--token-accounting-mode", default="deterministic_utf8_div4_estimate")
    p_att.add_argument("--log", required=True, help="Append-only JSONL attempt receipt file")
    p_att.add_argument("--physproof-env-dir", default="", help="Hydrated Lake workspace for standard-tier targets")
    p_att.add_argument("--lake-lean-wrapper", default="", help="Path to r6-lake-lean.sh wrapper")
    p_att.add_argument("--lock-dir", default="", help="Shared Round-6 Lean slot lock directory")
    p_att.add_argument("--scratch-root", default="", help="Optional disk scratch directory for temp Lean files")

    p_cmp = sub.add_parser("compare-h2h", help="Evaluate engine_loop vs single_worker JSONL logs against protocol.")
    p_cmp.add_argument("--protocol", required=True)
    p_cmp.add_argument("--loop-log", required=True)
    p_cmp.add_argument("--single-log", required=True)
    p_cmp.add_argument("--out", default="")

    args = ap.parse_args(argv)
    if args.cmd == "probe-attempt":
        proto = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        verifier = LocalThreeKernelVerifier(
            physproof_env_dir=Path(args.physproof_env_dir) if args.physproof_env_dir else None,
            lake_lean_wrapper=Path(args.lake_lean_wrapper) if args.lake_lean_wrapper else None,
            lock_dir=Path(args.lock_dir) if args.lock_dir else None,
            scratch_root=Path(args.scratch_root) if args.scratch_root else None,
        )
        _rec, fb = run_manual_probe_attempt(
            protocol=proto,
            arm=args.arm,
            target_id=args.target_id,
            round_idx=args.round,
            seed=args.seed,
            prompt_text=Path(args.prompt_file).read_text(encoding="utf-8"),
            candidate_code=Path(args.code_file).read_text(encoding="utf-8"),
            first_unjustified_step=args.first_unjustified_step,
            log_path=Path(args.log),
            verifier=verifier,
            generation_ms=args.generation_ms,
            prompt_tokens=args.prompt_tokens if args.prompt_tokens > 0 else None,
            completion_tokens=args.completion_tokens if args.completion_tokens > 0 else None,
            token_accounting_mode=args.token_accounting_mode,
        )
        rendered = json.dumps(fb, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="engine_runner_probe_feedback")
        sys.stdout.write(rendered)
        return 0

    if args.cmd == "compare-h2h":
        proto = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        loop_atts = AttemptReceiptLog.load_jsonl(Path(args.loop_log))
        single_atts = AttemptReceiptLog.load_jsonl(Path(args.single_log))
        rep = evaluate_head_to_head_comparison(
            proto,
            engine_loop_attempts=loop_atts,
            single_worker_attempts=single_atts,
        )
        rendered = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="engine_runner_h2h_report")
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
