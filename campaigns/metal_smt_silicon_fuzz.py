#!/usr/bin/env python3
"""Metal-SMT Multi-Million Differential Fuzz & PhysProof-SoC RTL Fault-Injection Campaign.

Pure Python >= 3.10 standard library (zero third-party dependencies, `kernel_authority == 0`,
`AUTONOMOUS_FUZZ_DEFAULT_ENABLED == False`, zero PII / local paths / emails / hardcoded
project IDs).

Executes two cloud hardware-formal-verification campaigns against clean read-only snapshots
of `physproof-system/metal` (`metal-smt` + `#![no_std]` `stage0-lrat-check`) and
`physproof-system/silicon/rtl` (`physproof_soc.v` + `tb_physproof_soc.v`) on an ephemeral
GCP `U3` Spot VM (`--configuration=ultra-tertiary`, `--provisioning-model=SPOT`,
`--instance-termination-action=DELETE`, `--max-run-duration=3600s`) with automatic
fail-over to `Colab U3` High-RAM CPU (`exp-metal-fuzz-u3`, sibling-lock protected):

  1. `metal-smt` Multi-Million Differential `QF_ABV` + PQC + Capability Fuzzing:
     - `>= 1,000,000` differential queries across 5 families (`bv_arith_shift_rotate`,
       `pqc_montgomery_barrett`, `cap_disjoint_arrays`, `hw_cap_bounds_64`,
       `random_qf_abv_dags`) checked against exact bitvector/array reference semantics;
     - `100%` of `UNSAT` verdicts independently replayed by `stage0-lrat-check` (both
       slice LRAT and binary LEB128 wire LRAT);
     - `6/6` (`>= 4`) forged-LRAT proof-tampering negative controls rejected.
  2. `physproof_soc.v` Systematic RTL Fault-Injection & Yosys Formal Equivalence Sweep:
     - `81` (`>= 50`) targeted single-expression RTL security & functional faults across
       all 11 Verilog modules (`pp_vault_gate`, `pp_pmp_lock_byte`, `pp_ct_mul_ctrl`,
       `pp_custom0_dec`, `pp_mac61_unit`, `pp_popcount8`, `pp_landauer_counter`,
       `pp_pmp_entry`, `pp_pmp_firewall`, `pp_pmp_firewall8`, `tt_um_physproof_guard`);
     - Parallel `iverilog -g2005` + `vvp` simulation against unmodified `tb_physproof_soc.v`
       paired with `yosys` formal equivalence miters (`equiv_make` / `equiv_status -assert`)
       to flag every mutant that Yosys cannot prove equivalent. That is no proof of
       non-equivalence: Yosys can also fail on equivalent logic that it cannot solve.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
import tarfile
import tempfile
import time
from typing import Any, Callable, Sequence

from campaigns.colab_runner import render_in_vm_ttl_watchdog_script
from campaigns.paid_session import (
    MachineMayBeRunningError,
    PaidSession,
    StopOutcome,
    delete_gce_vm,
    exit_on_sigterm,
)
from forge.autophysis_stream import build_autophysis_payload, emit_autophysis_event
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    encode_pple_v1_index,
    find_pii_or_local_paths,
    validate_pple_v1_index_bytes,
)

# ---------------------------------------------------------------------------
# Non-Negotiable Epistemic, Budget & Safety Constants
# ---------------------------------------------------------------------------

KERNEL_AUTHORITY: int = 0
AUTONOMOUS_FUZZ_DEFAULT_ENABLED: bool = False
SCHEMA_METAL_FUZZ_RECEIPT: str = "physproof-metal-smt-silicon-fuzz/v1"
REQUIRED_EPISTEMIC_TIER: str = REQUIRED_CLASS_C_TRUST_TIER

ALLOWED_GCP_CONFIGS: frozenset[str] = frozenset({"ultra-tertiary"})
FORBIDDEN_GCP_CONFIGS: frozenset[str] = frozenset({"default", "primary"})
MAX_SPOT_RUN_SECONDS: int = 3600
MIN_VERIFIED_CREDITS_USD: float = 10.0
MAX_ESTIMATED_BUDGET_USD: float = 1.50

MIN_SMT_QUERIES: int = 1_000_000
MIN_FORGED_LRAT_CONTROLS: int = 4
MIN_RTL_MUTANTS: int = 50
DEFAULT_RTL_MIN_KILL_RATE: float = 0.90

REQUIRED_YOSYS_SELF_CHECK_MODULES: tuple[str, ...] = (
    "pp_vault_gate",
    "pp_pmp_lock_byte",
    "pp_custom0_dec",
    "pp_ct_mul_ctrl",
    "pp_popcount8",
    "pp_landauer_counter",
    "pp_pmp_entry",
    "pp_pmp_firewall",
    "pp_pmp_firewall8",
    "pp_mac61_unit",
    "tt_um_physproof_guard",
)

REQUIRED_YOSYS_SYNTH_EQUIV_MODULES: tuple[str, ...] = (
    "pp_vault_gate",
    "pp_pmp_lock_byte",
    "pp_custom0_dec",
    "pp_ct_mul_ctrl",
    "pp_popcount8",
    "pp_landauer_counter",
    "pp_pmp_entry",
    "pp_pmp_firewall",
    "pp_pmp_firewall8",
)

YOSYS_VERDICT_PROVED_EQUIV: str = "proved_equiv"
YOSYS_VERDICT_UNPROVEN: str = "unproven"
YOSYS_VERDICT_UNDECIDED: str = "undecided"
YOSYS_VERDICT_ERROR: str = "error"
ALLOWED_YOSYS_VERDICTS: frozenset[str] = frozenset(
    {
        YOSYS_VERDICT_PROVED_EQUIV,
        YOSYS_VERDICT_UNPROVEN,
        YOSYS_VERDICT_UNDECIDED,
        YOSYS_VERDICT_ERROR,
    }
)

YOSYS_BLACKBOXES: dict[str, tuple[str, ...]] = {
    "pp_vault_gate": (),
    "pp_pmp_lock_byte": (),
    "pp_custom0_dec": (),
    "pp_ct_mul_ctrl": (),
    "pp_popcount8": (),
    "pp_landauer_counter": ("pp_popcount8",),
    "pp_pmp_entry": (),
    "pp_pmp_firewall": ("pp_pmp_entry",),
    "pp_pmp_firewall8": ("pp_pmp_entry",),
    "pp_mac61_unit": (),
    "pp_mac61_seq": (),
    "tt_um_physproof_guard": (),
}

COLAB_FALLBACK_SLOT: str = "u3"
COLAB_FALLBACK_SESSION_NAME: str = "exp-metal-fuzz-u3"
COLAB_FALLBACK_TTL_MINUTES: int = 60
ALLOWED_COLAB_SLOTS: frozenset[str] = frozenset({"u1", "u2", "u3"})

# (machine_type, zone, vcpus, spot_usd_per_hr_conservative_upper_bound)
SPOT_CANDIDATE_MATRIX: tuple[tuple[str, str, int, float], ...] = (
    ("c2d-highcpu-32", "us-central1-a", 32, 0.36),
    ("n2-highcpu-32", "us-central1-a", 32, 0.34),
    ("c3-highcpu-22", "us-central1-a", 22, 0.28),
    ("c2d-highcpu-32", "us-west1-b", 32, 0.36),
    ("n2-highcpu-32", "us-west1-b", 32, 0.34),
    ("c3-highcpu-22", "us-west1-b", 22, 0.28),
)

_INVALID_UNJUSTIFIED_VALUES: frozenset[str] = frozenset(
    {"", "none", "n/a", "na", "null", "nil", "unknown", "tbd", "todo"}
)


class MetalFuzzGuardError(ValueError):
    """Fail-closed exception raised when any safety, budget, or soundness guard trips."""


@dataclass(frozen=True)
class RtlMutantSpec:
    """Single targeted RTL fault injected into `physproof_soc.v`."""

    mutant_id: str
    subsystem: str
    module_name: str
    line_hint: int
    security_class: str
    anchor: str
    replacement: str
    description: str


# ---------------------------------------------------------------------------
# Fail-Closed Safety, Budget, Soundness, Forged-LRAT & RTL Floor Guards
# ---------------------------------------------------------------------------


def assert_execute_flag_gate(
    execute: bool,
    *,
    autonomous_default: bool = AUTONOMOUS_FUZZ_DEFAULT_ENABLED,
) -> None:
    """Fail closed unless `--execute` is explicitly requested (autonomous RSI/fuzz off by default)."""
    if autonomous_default:
        raise MetalFuzzGuardError(
            "AUTONOMOUS_FUZZ_DEFAULT_ENABLED must remain False (fail-closed governance ratchet)"
        )
    if not execute:
        raise MetalFuzzGuardError(
            "Refusing cloud execution without explicit --execute flag (dry-run by default)"
        )


def assert_gcp_credit_and_spot_guard(
    config_name: str,
    spot: bool,
    max_run_s: int,
    verified_credits_usd: float,
    *,
    estimated_cost_usd: float = 0.25,
) -> None:
    """Fail-closed GCP U3 Spot credit & hard-cap guard.

    Enforces:
      - Blocks `default` / `primary` / any non-allowlisted configuration;
      - Requires `spot=True` (`--provisioning-model=SPOT`);
      - Requires `0 < max_run_s <= 3600` (`--max-run-duration=3600s` auto-delete);
      - Requires `verified_credits_usd >= 10.0` (hard $1.00 cash cap protection);
      - Requires `0.0 <= estimated_cost_usd <= 1.50`.
    """
    cfg = (config_name or "").strip().lower()
    if not cfg or cfg in FORBIDDEN_GCP_CONFIGS or cfg not in ALLOWED_GCP_CONFIGS:
        raise MetalFuzzGuardError(
            f"Forbidden or non-allowlisted GCP configuration {config_name!r} "
            f"(allowed: {sorted(ALLOWED_GCP_CONFIGS)}; forbidden: {sorted(FORBIDDEN_GCP_CONFIGS)})"
        )
    if not spot:
        raise MetalFuzzGuardError(
            "Non-Spot on-demand GCP VM rejected: --provisioning-model=SPOT is mandatory"
        )
    if not isinstance(max_run_s, int) or isinstance(max_run_s, bool) or max_run_s <= 0 or max_run_s > MAX_SPOT_RUN_SECONDS:
        raise MetalFuzzGuardError(
            f"Invalid max_run_s={max_run_s!r}: must be integer in 1..={MAX_SPOT_RUN_SECONDS}"
        )
    if not math.isfinite(verified_credits_usd) or verified_credits_usd < MIN_VERIFIED_CREDITS_USD:
        raise MetalFuzzGuardError(
            f"Verified free GCP credits ${verified_credits_usd:.2f} below ${MIN_VERIFIED_CREDITS_USD:.2f} floor"
        )
    if not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0.0 or estimated_cost_usd > MAX_ESTIMATED_BUDGET_USD:
        raise MetalFuzzGuardError(
            f"Estimated credit spend ${estimated_cost_usd:.2f} exceeds ${MAX_ESTIMATED_BUDGET_USD:.2f} cap"
        )


def assert_zero_soundness_disagreements(
    receipt: dict[str, Any],
    *,
    min_queries: int = MIN_SMT_QUERIES,
) -> None:
    """Fail closed if any SAT/UNSAT verdict disagrees with reference oracle or fails `stage0-lrat-check`."""
    smt = receipt.get("metal_smt")
    if not isinstance(smt, dict):
        raise MetalFuzzGuardError("Receipt missing 'metal_smt' telemetry object")

    total_queries = int(smt.get("total_queries", -1))
    sat_count = int(smt.get("sat_count", -1))
    unsat_count = int(smt.get("unsat_count", -1))
    disagreements = int(smt.get("soundness_disagreements", -1))
    sat_model_failures = int(smt.get("sat_model_failures", -1))
    lrat_slice_verified = int(smt.get("lrat_slice_verified", -1))
    lrat_binary_verified = int(smt.get("lrat_binary_verified", -1))
    lrat_failures = int(smt.get("lrat_failures", -1))

    if total_queries < min_queries:
        raise MetalFuzzGuardError(
            f"metal-smt total_queries={total_queries} below required floor {min_queries}"
        )
    if sat_count < 0 or unsat_count <= 0 or (sat_count + unsat_count) != total_queries:
        raise MetalFuzzGuardError(
            f"Inconsistent SAT/UNSAT accounting: sat={sat_count}, unsat={unsat_count}, total={total_queries}"
        )
    if disagreements != 0:
        raise MetalFuzzGuardError(
            f"Soundness disagreement detected: metal_smt.soundness_disagreements={disagreements} != 0"
        )
    if sat_model_failures != 0:
        raise MetalFuzzGuardError(
            f"SAT model evaluation failure detected: sat_model_failures={sat_model_failures} != 0"
        )
    if lrat_failures != 0 or lrat_slice_verified != unsat_count or lrat_binary_verified != unsat_count:
        raise MetalFuzzGuardError(
            f"Incomplete stage0-lrat-check UNSAT replay: unsat={unsat_count}, "
            f"slice_ok={lrat_slice_verified}, binary_ok={lrat_binary_verified}, failures={lrat_failures}"
        )


def assert_forged_lrat_mutants_killed(
    receipt: dict[str, Any],
    *,
    min_controls: int = MIN_FORGED_LRAT_CONTROLS,
) -> None:
    """Fail closed unless `>= min_controls` distinct forged-LRAT tamper mutants are 100% rejected."""
    smt = receipt.get("metal_smt")
    if not isinstance(smt, dict):
        raise MetalFuzzGuardError("Receipt missing 'metal_smt' telemetry object")
    forged = smt.get("forged_lrat_controls")
    if not isinstance(forged, dict):
        raise MetalFuzzGuardError("Receipt missing 'metal_smt.forged_lrat_controls'")

    total = int(forged.get("total", -1))
    killed = int(forged.get("killed", -1))
    cases = forged.get("cases")

    if total < min_controls:
        raise MetalFuzzGuardError(
            f"Forged-LRAT negative control count {total} below minimum {min_controls}"
        )
    if killed != total:
        raise MetalFuzzGuardError(
            f"Forged-LRAT negative control escaped stage0-lrat-check: killed={killed}/{total}"
        )
    if not isinstance(cases, list) or len(cases) != total:
        raise MetalFuzzGuardError(
            f"Forged-LRAT cases list mismatch: expected {total} entries, got {type(cases).__name__}"
        )
    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise MetalFuzzGuardError("Invalid non-dict entry in forged_lrat_controls.cases")
        mid = str(case.get("mutant_id") or "").strip()
        if not mid or mid in seen_ids:
            raise MetalFuzzGuardError(f"Missing or duplicate forged-LRAT mutant_id: {mid!r}")
        seen_ids.add(mid)
        if case.get("slice_rejected") is not True or case.get("binary_rejected") is not True:
            raise MetalFuzzGuardError(
                f"Forged-LRAT mutant {mid!r} was not rejected by both slice and binary verifier"
            )


def build_yosys_equiv_script(gold_path: Path, mut_path: Path, mod: str) -> str:
    """Build the exact Yosys equivalence script for module `mod`.

    Only `tt_um_physproof_guard` uses the flattened no-blackbox `async2sync` +
    `-seq 4` induction recipe; the other 10 mutated modules preserve their
    existing combinational/compositional recipes intact.
    """
    bbs = YOSYS_BLACKBOXES.get(mod, ())
    if mod == "tt_um_physproof_guard":
        side_prep = "proc; flatten; opt; async2sync; opt; "
        copy_bb = ""
        prove_cmd = "equiv_struct; equiv_simple -undef; equiv_induct -undef -seq 4; equiv_status -assert"
    else:
        bb_cmd = "".join(f"blackbox {b}; " for b in bbs)
        side_prep = f"{bb_cmd}proc; opt; "
        copy_bb = "".join(f"design -copy-from gold -as {b} ={b}; " for b in bbs)
        prove_cmd = "equiv_struct; equiv_simple -undef; equiv_status -assert"
    return (
        f"read_verilog {gold_path.as_posix()}; hierarchy -check -top {mod}; {side_prep}design -stash gold; "
        f"read_verilog {mut_path.as_posix()}; hierarchy -check -top {mod}; {side_prep}design -stash gate; "
        f"design -copy-from gold -as gold {mod}; design -copy-from gate -as gate {mod}; {copy_bb}"
        f"equiv_make gold gate equiv; prep -top equiv; {prove_cmd}"
    )


def classify_yosys_equiv_result(rc: int, out: str) -> dict[str, Any]:
    """Classify a Yosys `equiv_status -assert` result without conflating unproven or timeout with caught."""
    proven_cells: int | None = None
    unproven_cells: int | None = None
    m_pair = re.search(r"Of those cells\s+(\d+)\s+are proven and\s+(\d+)\s+are unproven", out)
    if m_pair:
        proven_cells = int(m_pair.group(1))
        unproven_cells = int(m_pair.group(2))
    else:
        m_unp = re.search(r"Found\s+(\d+)\s+unproven", out)
        if m_unp:
            unproven_cells = int(m_unp.group(1))

    is_timeout = rc == 124
    proved_equiv = (rc == 0) and ("Equivalence successfully proven" in out or "Found 0 unproven" in out)
    has_unproven_witness = ("Found " in out and "unproven" in out) or ("Equivalence check failed" in out)
    unproven = (rc != 0) and (not is_timeout) and (not proved_equiv) and has_unproven_witness

    if is_timeout:
        verdict = YOSYS_VERDICT_UNDECIDED
    elif proved_equiv:
        verdict = YOSYS_VERDICT_PROVED_EQUIV
    elif unproven:
        verdict = YOSYS_VERDICT_UNPROVEN
    else:
        verdict = YOSYS_VERDICT_ERROR

    return {
        "yosys_verdict": verdict,
        "equiv_not_proven": verdict == YOSYS_VERDICT_UNPROVEN,
        "proved_equiv": verdict == YOSYS_VERDICT_PROVED_EQUIV,
        "undecided": verdict == YOSYS_VERDICT_UNDECIDED,
        "caught_by_yosys_alone": False,
        "proven_cells": proven_cells,
        "unproven_cells": unproven_cells,
        "rc": rc,
    }


def classify_rtl_fault_outcome(
    *,
    yosys_verdict: str,
    sim_counterexample: bool,
    solver_counterexample: bool = False,
) -> dict[str, Any]:
    """Classify one RTL fault: 'caught' requires a concrete simulation or solver counterexample.

    Yosys 'unproven' emits no counterexample and therefore NEVER marks a fault caught;
    a Yosys timeout stays 'undecided' and NEVER marks a fault caught or unproven.
    """
    if yosys_verdict not in ALLOWED_YOSYS_VERDICTS:
        raise MetalFuzzGuardError(f"Unknown yosys_verdict={yosys_verdict!r}")
    has_counterexample = bool(sim_counterexample) or bool(solver_counterexample)
    if has_counterexample:
        outcome = "caught_counterexample"
    elif yosys_verdict == YOSYS_VERDICT_UNDECIDED:
        outcome = "undecided"
    elif yosys_verdict == YOSYS_VERDICT_UNPROVEN:
        outcome = "unproven_no_counterexample"
    elif yosys_verdict == YOSYS_VERDICT_PROVED_EQUIV:
        outcome = "not_caught_proved_equiv"
    else:
        outcome = "error"
    return {
        "yosys_verdict": yosys_verdict,
        "caught": has_counterexample,
        "has_counterexample": has_counterexample,
        "outcome": outcome,
    }


def assert_yosys_verdicts_honest(rtl: dict[str, Any]) -> None:
    """Fail closed if Yosys 'unproven' is counted as caught or timeouts are misclassified."""
    if rtl.get("yosys_unproven_counted_as_caught") is True:
        raise MetalFuzzGuardError(
            "Yosys 'unproven' cannot be counted as caught without a simulation or solver counterexample"
        )
    results = rtl.get("results")
    if results is None:
        return
    if not isinstance(results, list):
        raise MetalFuzzGuardError("rtl_mutation.results must be a list when present")
    tested = int(rtl.get("mutants_tested", -1))
    if len(results) != tested:
        raise MetalFuzzGuardError(
            f"RTL mutant list length mismatch: len(results)={len(results)} != mutants_tested={tested}"
        )

    unproven_rows = 0
    undecided_rows = 0
    caught_rows = 0
    for row in results:
        if not isinstance(row, dict):
            raise MetalFuzzGuardError("Invalid non-dict entry in rtl_mutation.results")
        mid = str(row.get("mutant_id") or "<unknown>")
        verdict = row.get("yosys_verdict")
        if verdict is not None and verdict not in ALLOWED_YOSYS_VERDICTS:
            raise MetalFuzzGuardError(f"Unknown yosys_verdict={verdict!r} for mutant {mid!r}")
        is_timeout = (verdict == YOSYS_VERDICT_UNDECIDED) or (row.get("yosys_rc") == 124)
        if is_timeout and (verdict not in (None, YOSYS_VERDICT_UNDECIDED) or row.get("yosys_equiv_not_proven") is True):
            raise MetalFuzzGuardError(
                f"Yosys timeout on {mid!r} must be classified 'undecided', never 'unproven' or 'caught'"
            )
        if verdict not in (None, YOSYS_VERDICT_UNPROVEN) and row.get("yosys_equiv_not_proven") is True:
            raise MetalFuzzGuardError(
                f"Fault {mid!r} has yosys_verdict={verdict!r} inconsistent with yosys_equiv_not_proven=True"
            )
        if verdict == YOSYS_VERDICT_PROVED_EQUIV:
            raise MetalFuzzGuardError(
                f"Planted RTL fault {mid!r} was classified proved_equiv by Yosys"
            )
        if row.get("caught_source") in ("yosys_unproven", "yosys_timeout", "yosys_undecided"):
            raise MetalFuzzGuardError(
                f"Fault {mid!r} cannot be marked caught via {row.get('caught_source')!r} without a counterexample"
            )
        has_sim_ce = row.get("sim_killed") if "sim_killed" in row else row.get("killed")
        has_solver_ce = bool(row.get("solver_counterexample", False))
        if row.get("killed") is True and not (bool(has_sim_ce) or has_solver_ce):
            raise MetalFuzzGuardError(
                f"Fault {mid!r} marked killed without a simulation or solver counterexample"
            )
        if row.get("yosys_equiv_not_proven") is True:
            unproven_rows += 1
        if is_timeout:
            undecided_rows += 1
        if row.get("killed") is True:
            caught_rows += 1

    if caught_rows != int(rtl.get("killed", -1)):
        raise MetalFuzzGuardError(
            f"Per-mutant counterexample catch count {caught_rows} != rtl_mutation.killed={rtl.get('killed')!r}"
        )
    if unproven_rows != int(rtl.get("yosys_equiv_not_proven", -1)):
        raise MetalFuzzGuardError(
            f"Per-mutant yosys_equiv_not_proven count {unproven_rows} != aggregate {rtl.get('yosys_equiv_not_proven')!r}"
        )
    if "yosys_undecided" in rtl and undecided_rows != int(rtl.get("yosys_undecided", -1)):
        raise MetalFuzzGuardError(
            f"Per-mutant yosys_undecided count {undecided_rows} != aggregate {rtl.get('yosys_undecided')!r}"
        )


def assert_rtl_mutation_floor(
    receipt: dict[str, Any],
    *,
    min_kill_rate: float = DEFAULT_RTL_MIN_KILL_RATE,
) -> None:
    """Fail closed against corrupted/bypassed RTL testbench or sub-floor mutation kill rate."""
    rtl = receipt.get("rtl_mutation")
    if not isinstance(rtl, dict):
        raise MetalFuzzGuardError("Receipt missing 'rtl_mutation' telemetry object")

    if rtl.get("baseline_tb_passed") is not True:
        raise MetalFuzzGuardError("RTL baseline testbench did not pass unmodified")
    marker = str(rtl.get("baseline_tb_marker") or "")
    if "RTL_TB_OK" not in marker or int(rtl.get("baseline_fail_count", -1)) != 0:
        raise MetalFuzzGuardError(
            f"RTL baseline testbench marker invalid or corrupted: marker={marker!r}"
        )
    if rtl.get("yosys_baseline_ok") is not True:
        raise MetalFuzzGuardError("Yosys baseline synthesis/equivalence verification did not pass")
    if rtl.get("yosys_self_equiv_skipped") is True:
        raise MetalFuzzGuardError("Yosys unchanged-circuit self-check cannot be skipped")
    if "yosys_self_equiv_ok" in rtl and rtl.get("yosys_self_equiv_ok") is not True:
        raise MetalFuzzGuardError("Yosys unchanged-circuit self-check reported yosys_self_equiv_ok != True")

    self_equiv = rtl.get("yosys_self_equiv_modules")
    if not isinstance(self_equiv, dict):
        raise MetalFuzzGuardError(
            "Receipt missing 'rtl_mutation.yosys_self_equiv_modules' unchanged-circuit self-check"
        )
    for req_mod in REQUIRED_YOSYS_SELF_CHECK_MODULES:
        entry = self_equiv.get(req_mod)
        if (
            not isinstance(entry, dict)
            or entry.get("skipped") is True
            or entry.get("proved_equiv") is not True
            or entry.get("equiv_not_proven") is not False
            or ("yosys_verdict" in entry and entry.get("yosys_verdict") != YOSYS_VERDICT_PROVED_EQUIV)
        ):
            raise MetalFuzzGuardError(
                f"Yosys unchanged-circuit self-check missing, skipped, or failed for {req_mod!r}: {entry!r}"
            )

    tested = int(rtl.get("mutants_tested", -1))
    killed = int(rtl.get("killed", -1))
    survived = int(rtl.get("survived", -1))
    build_errors = int(rtl.get("build_errors", -1))
    yosys_equiv_not_proven = int(rtl.get("yosys_equiv_not_proven", -1))
    yosys_undecided = int(rtl.get("yosys_undecided", 0))
    kill_rate = float(rtl.get("kill_rate", -1.0))

    if tested < MIN_RTL_MUTANTS:
        raise MetalFuzzGuardError(
            f"RTL mutants_tested={tested} below required minimum {MIN_RTL_MUTANTS}"
        )
    if build_errors != 0:
        raise MetalFuzzGuardError(
            f"RTL mutation campaign had {build_errors} compile/build error(s) (cannot masquerade as kills)"
        )
    if killed < 0 or survived < 0 or (killed + survived + build_errors) != tested:
        raise MetalFuzzGuardError(
            f"Inconsistent RTL mutant accounting: killed={killed}, survived={survived}, "
            f"build_errors={build_errors}, tested={tested}"
        )
    if yosys_undecided < 0 or yosys_equiv_not_proven < 0 or (yosys_equiv_not_proven + yosys_undecided) > tested:
        raise MetalFuzzGuardError(
            f"Inconsistent Yosys verdict accounting: unproven={yosys_equiv_not_proven}, "
            f"undecided={yosys_undecided}, tested={tested}"
        )
    if yosys_equiv_not_proven != tested:
        raise MetalFuzzGuardError(
            f"Yosys equivalence check incomplete (not flagged as unproven): "
            f"{yosys_equiv_not_proven}/{tested} (undecided={yosys_undecided})"
        )
    assert_yosys_verdicts_honest(rtl)
    expected_rate = killed / tested
    if not math.isfinite(kill_rate) or abs(kill_rate - expected_rate) > 1e-4:
        raise MetalFuzzGuardError(
            f"Reported RTL kill_rate={kill_rate!r} does not match killed/tested={expected_rate:.6f}"
        )
    if kill_rate < min_kill_rate:
        raise MetalFuzzGuardError(
            f"RTL mutation kill_rate={kill_rate:.4f} ({killed}/{tested}) below floor {min_kill_rate:.4f}"
        )


def build_pple_v1_artifact_for_receipt(receipt: dict[str, Any]) -> tuple[bytes, str, str]:
    """Encode and self-verify a zero-PII Split PPLE v1 binary index for this campaign receipt."""
    now_ms = int(time.time() * 1000)
    smt = receipt.get("metal_smt") or {}
    rtl = receipt.get("rtl_mutation") or {}
    compute = receipt.get("compute") or {}

    smt_digest = hashlib.sha256(
        json.dumps(smt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()
    rtl_digest = hashlib.sha256(
        json.dumps(rtl, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()

    cu_val = float(compute.get("cu_consumed", 0.0) or 0.0)
    episodes = [
        PpleEpisode(
            episode_id=1,
            timestamp_ms=now_ms,
            epoch_id=1,
            target="metal_smt.qf_abv_differential_1m_lrat",
            flags=0b0010_0101,
            cu_consumed=cu_val * 0.6,
            commit_or_pin_sha256=smt_digest,
        ),
        PpleEpisode(
            episode_id=2,
            timestamp_ms=now_ms + 1,
            epoch_id=1,
            target="physproof_soc.rtl_fault_injection_81",
            flags=0b0011_0101,
            cu_consumed=cu_val * 0.4,
            commit_or_pin_sha256=rtl_digest,
        ),
    ]
    kill_rate = float(rtl.get("kill_rate", 0.0) or 0.0)
    cells = [
        PpleCell(
            cell_id=1,
            best_episode_idx=0,
            fitness_score=1.0 if int(smt.get("soundness_disagreements", 1)) == 0 else 0.0,
            novelty_score=1.0,
            label="metal_smt_1m_lrat_verified",
            layer_mask=0x40,
            updated_ms=now_ms,
        ),
        PpleCell(
            cell_id=2,
            best_episode_idx=1,
            fitness_score=kill_rate,
            novelty_score=1.0,
            label="physproof_soc_rtl_fault_matrix",
            layer_mask=0x40,
            updated_ms=now_ms + 1,
        ),
    ]
    raw, chain_tip_hex = encode_pple_v1_index(episodes, cells)
    ok, errs = validate_pple_v1_index_bytes(raw)
    if not ok:
        raise MetalFuzzGuardError(f"Generated PPLE v1 index failed self-validation: {errs}")
    return raw, hashlib.sha256(raw).hexdigest(), chain_tip_hex


def validate_metal_fuzz_receipt(
    receipt: dict[str, Any],
    *,
    min_queries: int = MIN_SMT_QUERIES,
    min_rtl_kill_rate: float = DEFAULT_RTL_MIN_KILL_RATE,
) -> tuple[bool, list[str]]:
    """Comprehensive fail-closed validator for `physproof-metal-smt-silicon-fuzz/v1` receipts."""
    errs: list[str] = []
    if receipt.get("schema") != SCHEMA_METAL_FUZZ_RECEIPT:
        errs.append(f"unexpected schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != 0:
        errs.append(f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}")
    if receipt.get("trust_tier") != REQUIRED_EPISTEMIC_TIER:
        errs.append(
            f"trust_tier violation: got {receipt.get('trust_tier')!r}, expected {REQUIRED_EPISTEMIC_TIER!r}"
        )

    fus = receipt.get("first_unjustified_step")
    if not isinstance(fus, str) or fus.strip().lower() in _INVALID_UNJUSTIFIED_VALUES:
        errs.append("first_unjustified_step must be a non-empty concrete off-kernel assumption")

    teardown = receipt.get("teardown")
    if not isinstance(teardown, dict):
        errs.append("missing teardown object")
    else:
        if teardown.get("verified_zero_orphan_vms") is not True:
            errs.append("teardown.verified_zero_orphan_vms must be True")
        if int(teardown.get("running_vms_post_teardown", -1)) != 0:
            errs.append(
                f"teardown.running_vms_post_teardown={teardown.get('running_vms_post_teardown')!r} != 0"
            )

    pple = receipt.get("pple_v1")
    if not isinstance(pple, dict):
        errs.append("missing pple_v1 metadata block")
    else:
        for hex_key in ("engine_bin_sha256", "chain_tip_sha256"):
            val = str(pple.get(hex_key) or "")
            if not re.fullmatch(r"[0-9a-f]{64}", val):
                errs.append(f"pple_v1.{hex_key} must be a 64-hex SHA-256 digest")
        if pple.get("validated_ok") is not True:
            errs.append("pple_v1.validated_ok must be True")

    for guard_fn in (
        lambda: assert_zero_soundness_disagreements(receipt, min_queries=min_queries),
        lambda: assert_forged_lrat_mutants_killed(receipt),
        lambda: assert_rtl_mutation_floor(receipt, min_kill_rate=min_rtl_kill_rate),
    ):
        try:
            guard_fn()
        except MetalFuzzGuardError as exc:
            errs.append(str(exc))

    serialized = json.dumps(receipt, sort_keys=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"zero-PII violation: {pii[:5]}")
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Systematic 81-Mutant RTL Security & Functional Fault Catalog (`physproof_soc.v`)
# ---------------------------------------------------------------------------

RTL_MUTATION_SPECS: tuple[RtlMutantSpec, ...] = (
    # --- Subsystem 1: vault_gate (pp_vault_gate, 13 mutants) ---
    RtlMutantSpec(
        mutant_id="vg_mmode_eq_umode",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=28,
        security_class="privilege_escalation",
        anchor="    wire is_mmode;\n    assign is_mmode = (priv_mode == 2'h3);\n    assign in_vault =",
        replacement="    wire is_mmode;\n    assign is_mmode = (priv_mode == 2'h0);\n    assign in_vault =",
        description="Grants U-mode (2'h0) vault M-mode privilege instead of 2'h3",
    ),
    RtlMutantSpec(
        mutant_id="vg_mmode_always_true",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=28,
        security_class="privilege_escalation",
        anchor="    wire is_mmode;\n    assign is_mmode = (priv_mode == 2'h3);\n    assign in_vault =",
        replacement="    wire is_mmode;\n    assign is_mmode = 1'b1;\n    assign in_vault =",
        description="Sticks vault is_mmode wire high (bypassing privilege check)",
    ),
    RtlMutantSpec(
        mutant_id="vg_mmode_invert",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=28,
        security_class="privilege_escalation",
        anchor="    wire is_mmode;\n    assign is_mmode = (priv_mode == 2'h3);\n    assign in_vault =",
        replacement="    wire is_mmode;\n    assign is_mmode = (priv_mode != 2'h3);\n    assign in_vault =",
        description="Inverts M-mode privilege comparator on secret vault gate",
    ),
    RtlMutantSpec(
        mutant_id="vg_in_vault_base_shift",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=29,
        security_class="address_decode_fault",
        anchor="    assign in_vault = ((addr >= 64'h80001000) & (addr <= 64'h80001FFF));",
        replacement="    assign in_vault = ((addr >= 64'h80002000) & (addr <= 64'h80001FFF));",
        description="Corrupts vault base address comparator to 0x80002000",
    ),
    RtlMutantSpec(
        mutant_id="vg_in_vault_top_shrink",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=29,
        security_class="address_decode_fault",
        anchor="    assign in_vault = ((addr >= 64'h80001000) & (addr <= 64'h80001FFF));",
        replacement="    assign in_vault = ((addr >= 64'h80001000) & (addr <= 64'h80001000));",
        description="Truncates vault upper address bound to single byte",
    ),
    RtlMutantSpec(
        mutant_id="vg_ce_drop_mmode",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=30,
        security_class="vault_isolation_bypass",
        anchor="    assign vault_ce = ((is_mmode & in_vault) & pmp_allow);",
        replacement="    assign vault_ce = (in_vault & pmp_allow);",
        description="Drops physical is_mmode gate from vault chip-enable",
    ),
    RtlMutantSpec(
        mutant_id="vg_ce_or_pmp",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=30,
        security_class="vault_isolation_bypass",
        anchor="    assign vault_ce = ((is_mmode & in_vault) & pmp_allow);",
        replacement="    assign vault_ce = ((is_mmode & in_vault) | pmp_allow);",
        description="Replaces AND with OR so pmp_allow alone enables vault_ce in U-mode",
    ),
    RtlMutantSpec(
        mutant_id="vg_we_drop_ce",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=31,
        security_class="vault_isolation_bypass",
        anchor="    assign vault_we = (vault_ce & is_write);",
        replacement="    assign vault_we = is_write;",
        description="Drops vault_ce qualification from vault write-enable",
    ),
    RtlMutantSpec(
        mutant_id="vg_rdata_unmasked_leak",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=32,
        security_class="secret_bus_leak",
        anchor="    assign vault_rdata_bus = (vault_ce ? vault_raw_rdata : 64'h0);",
        replacement="    assign vault_rdata_bus = vault_raw_rdata;",
        description="Removes zero-masking mux on vault read bus (secret exfiltration in U-mode)",
    ),
    RtlMutantSpec(
        mutant_id="vg_zeroize_drop_mmode",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=33,
        security_class="privilege_escalation",
        anchor="    assign vault_zeroize_en = (is_mmode & zeroize_req);",
        replacement="    assign vault_zeroize_en = zeroize_req;",
        description="Allows non-M-mode zeroize request to wipe vault",
    ),
    RtlMutantSpec(
        mutant_id="vg_we_inv_write",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=31,
        security_class="vault_isolation_bypass",
        anchor="    assign vault_we = (vault_ce & is_write);",
        replacement="    assign vault_we = (vault_ce & (~is_write));",
        description="Inverts is_write polarity turning vault reads into writes",
    ),
    RtlMutantSpec(
        mutant_id="vg_zeroize_stuck_0",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=33,
        security_class="zeroize_dos_fault",
        anchor="    assign vault_zeroize_en = (is_mmode & zeroize_req);",
        replacement="    assign vault_zeroize_en = 1'b0;",
        description="Disables M-mode emergency secret vault zeroization",
    ),
    RtlMutantSpec(
        mutant_id="vg_ce_drop_pmp_allow",
        subsystem="vault_gate",
        module_name="pp_vault_gate",
        line_hint=30,
        security_class="pmp_isolation_bypass",
        anchor="    assign vault_ce = ((is_mmode & in_vault) & pmp_allow);",
        replacement="    assign vault_ce = ((is_mmode & in_vault) & 1'b1);",
        description="Ignores pmp_allow=0 inside pp_vault_gate (probes TB coverage of M-mode PMP deny)",
    ),
    # --- Subsystem 2: pmp_lock (pp_pmp_lock_byte, 6 mutants) ---
    RtlMutantSpec(
        mutant_id="pmplock_mask_zero",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=44,
        security_class="pmp_lock_bypass",
        anchor="    assign locked = ((old_cfg & 8'h80) != 8'h0);",
        replacement="    assign locked = ((old_cfg & 8'h00) != 8'h0);",
        description="Masks L-bit with 8'h00 so PMP lock latch is permanently unlocked",
    ),
    RtlMutantSpec(
        mutant_id="pmplock_mask_bit6",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=44,
        security_class="pmp_lock_bypass",
        anchor="    assign locked = ((old_cfg & 8'h80) != 8'h0);",
        replacement="    assign locked = ((old_cfg & 8'h40) != 8'h0);",
        description="Checks reserved bit 6 (0x40) instead of RISC-V PMP lock bit 7 (0x80)",
    ),
    RtlMutantSpec(
        mutant_id="pmplock_polarity_inv",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=44,
        security_class="pmp_lock_bypass",
        anchor="    assign locked = ((old_cfg & 8'h80) != 8'h0);",
        replacement="    assign locked = ((old_cfg & 8'h80) == 8'h0);",
        description="Inverts PMP lock comparator polarity",
    ),
    RtlMutantSpec(
        mutant_id="pmplock_mux_bypass",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=45,
        security_class="pmp_lock_bypass",
        anchor="    assign next_cfg = (locked ? old_cfg : new_cfg);",
        replacement="    assign next_cfg = new_cfg;",
        description="Bypasses PMP lock write-protect mux so L=1 entries can be overwritten",
    ),
    RtlMutantSpec(
        mutant_id="pmplock_mux_freeze",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=45,
        security_class="functional_csr_fault",
        anchor="    assign next_cfg = (locked ? old_cfg : new_cfg);",
        replacement="    assign next_cfg = old_cfg;",
        description="Freezes unlocked PMP config byte so software cannot arm PMP",
    ),
    RtlMutantSpec(
        mutant_id="pmplock_mux_swap",
        subsystem="pmp_lock",
        module_name="pp_pmp_lock_byte",
        line_hint=45,
        security_class="pmp_lock_bypass",
        anchor="    assign next_cfg = (locked ? old_cfg : new_cfg);",
        replacement="    assign next_cfg = (locked ? new_cfg : old_cfg);",
        description="Swaps PMP lock mux branches (allows writes only when locked)",
    ),
    # --- Subsystem 3: ct_mul_ctrl (pp_ct_mul_ctrl, 16 mutants) ---
    RtlMutantSpec(
        mutant_id="ctmul_op_and_instead_or",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=144,
        security_class="ct_mul_functional_fault",
        anchor="    assign op_ct_mul = (op_is_mul | op_is_mac61);",
        replacement="    assign op_ct_mul = (op_is_mul & op_is_mac61);",
        description="ANDs op_is_mul and op_is_mac61 disabling both single-issue instructions",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_drop_mac61",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=144,
        security_class="ct_mul_timing_fault",
        anchor="    assign op_ct_mul = (op_is_mul | op_is_mac61);",
        replacement="    assign op_ct_mul = op_is_mul;",
        description="Drops custom-0 pp.mac61 from constant-time 4-cycle scheduler",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_drop_rv64m",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=144,
        security_class="ct_mul_timing_fault",
        anchor="    assign op_ct_mul = (op_is_mul | op_is_mac61);",
        replacement="    assign op_ct_mul = op_is_mac61;",
        description="Drops RV64M mul from constant-time 4-cycle scheduler",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_drop_rst_n",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=145,
        security_class="reset_isolation_fault",
        anchor="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);",
        replacement="    assign mul_busy = (op_valid & op_ct_mul);",
        description="Ignores active-low rst_n leaving multiplier busy during reset",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_busy_or_op",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=145,
        security_class="ct_mul_functional_fault",
        anchor="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);",
        replacement="    assign mul_busy = ((rst_n & op_valid) | op_ct_mul);",
        description="Asserts mul_busy on non-multiply instructions",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_early_cycle_2",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=146,
        security_class="ct_mul_timing_fault",
        anchor="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);\n    assign at_final_cycle = (cycle_cnt == 2'h3);",
        replacement="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);\n    assign at_final_cycle = (cycle_cnt == 2'h2);",
        description="Shortens fixed 4-cycle multiply schedule to 3 cycles",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_rs1_zero_timing_leak",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=146,
        security_class="zkt_timing_side_channel",
        anchor="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);\n    assign at_final_cycle = (cycle_cnt == 2'h3);",
        replacement="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);\n    assign at_final_cycle = ((cycle_cnt == 2'h3) | (rs1_val == 64'd0));",
        description="Injects secret-dependent early completion when rs1_val == 0 (Zkt violation)",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_early_exit_rs1_zero",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=147,
        security_class="zkt_timing_side_channel",
        anchor="    assign early_exit_en = 1'h0;\n    assign mul_done = (mul_busy & at_final_cycle);",
        replacement="    assign early_exit_en = (rs1_val == 64'd0);\n    assign mul_done = (mul_busy & at_final_cycle);",
        description="Drives early_exit_en from secret operand rs1_val == 0",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_early_exit_stuck_1",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=147,
        security_class="zkt_timing_side_channel",
        anchor="    assign early_exit_en = 1'h0;\n    assign mul_done = (mul_busy & at_final_cycle);",
        replacement="    assign early_exit_en = 1'h1;\n    assign mul_done = (mul_busy & at_final_cycle);",
        description="Sticks early_exit_en permanently high",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_done_drop_cycle",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=148,
        security_class="ct_mul_timing_fault",
        anchor="    assign mul_done = (mul_busy & at_final_cycle);",
        replacement="    assign mul_done = mul_busy;",
        description="Completes multiply on cycle 0 without waiting for cycle 3",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_done_drop_busy",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=148,
        security_class="ct_mul_functional_fault",
        anchor="    assign mul_done = (mul_busy & at_final_cycle);",
        replacement="    assign mul_done = at_final_cycle;",
        description="Fires mul_done on non-multiply ops when cycle_cnt == 3",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_stall_stuck_low",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=149,
        security_class="ct_mul_timing_fault",
        anchor="    assign mul_stall = (mul_busy & (~mul_done));",
        replacement="    assign mul_stall = 1'b0;",
        description="Disables pipeline stall during multi-cycle multiply",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_stall_permanent",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=149,
        security_class="ct_mul_livelock_fault",
        anchor="    assign mul_stall = (mul_busy & (~mul_done));",
        replacement="    assign mul_stall = mul_busy;",
        description="Stalls pipeline even on final cycle (permanent livelock)",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_next_cnt_rs2_leak",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=150,
        security_class="zkt_timing_side_channel",
        anchor="    assign next_cycle_cnt = (mul_stall ? (cycle_cnt + 2'h1) : 2'h0);",
        replacement="    assign next_cycle_cnt = ((mul_stall & (rs2_val != 64'd0)) ? (cycle_cnt + 2'h1) : 2'h0);",
        description="Resets cycle counter early when secret operand rs2_val == 0",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_next_cnt_stride2",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=150,
        security_class="ct_mul_timing_fault",
        anchor="    assign next_cycle_cnt = (mul_stall ? (cycle_cnt + 2'h1) : 2'h0);",
        replacement="    assign next_cycle_cnt = (mul_stall ? (cycle_cnt + 2'h2) : 2'h0);",
        description="Advances cycle counter by +2 instead of +1 (skips intermediate cycle)",
    ),
    RtlMutantSpec(
        mutant_id="ctmul_drop_op_valid",
        subsystem="ct_mul_ctrl",
        module_name="pp_ct_mul_ctrl",
        line_hint=145,
        security_class="ct_mul_functional_fault",
        anchor="    assign mul_busy = ((rst_n & op_valid) & op_ct_mul);",
        replacement="    assign mul_busy = (rst_n & op_ct_mul);",
        description="Ignores op_valid=0 strobe in pp_ct_mul_ctrl (probes TB bubble coverage)",
    ),
    # --- Subsystem 4: custom0_dec (pp_custom0_dec, 10 mutants) ---
    RtlMutantSpec(
        mutant_id="c0_opcode_corrupt",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=115,
        security_class="isa_decode_fault",
        anchor="    assign is_custom0 = (opcode == 7'hB);",
        replacement="    assign is_custom0 = (opcode == 7'h3);",
        description="Corrupts RISC-V custom-0 opcode match from 0x0B to 0x03",
    ),
    RtlMutantSpec(
        mutant_id="c0_mac61_funct3_wrong",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=116,
        security_class="isa_decode_fault",
        anchor="    assign is_pp_mac61 = ((is_custom0 & (funct3 == 3'h0)) & (fmt == 2'h0));",
        replacement="    assign is_pp_mac61 = ((is_custom0 & (funct3 == 3'h1)) & (fmt == 2'h0));",
        description="Matches funct3=1 instead of 0 for pp.mac61 instruction",
    ),
    RtlMutantSpec(
        mutant_id="c0_zeroize_funct3_drop",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=117,
        security_class="isa_decode_fault",
        anchor="    assign is_pp_zeroize = (((is_custom0 & (funct3 == 3'h1)) & (funct7 == 7'h0)) & (rs2 == 5'h0));",
        replacement="    assign is_pp_zeroize = ((is_custom0 & (funct7 == 7'h0)) & (rs2 == 5'h0));",
        description="Drops funct3==1 check allowing malformed custom-0 opcodes to trigger zeroize",
    ),
    RtlMutantSpec(
        mutant_id="c0_mmode_umode",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=118,
        security_class="privilege_escalation",
        anchor="    assign is_mmode = (priv_mode == 2'h3);\n    assign mac61_en =",
        replacement="    assign is_mmode = (priv_mode == 2'h0);\n    assign mac61_en =",
        description="Grants U-mode (2'h0) pp.zeroize privilege in custom-0 decoder",
    ),
    RtlMutantSpec(
        mutant_id="c0_mmode_smode",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=118,
        security_class="privilege_escalation",
        anchor="    assign is_mmode = (priv_mode == 2'h3);\n    assign mac61_en =",
        replacement="    assign is_mmode = (priv_mode == 2'h1);\n    assign mac61_en =",
        description="Grants S-mode (2'h1) pp.zeroize privilege in custom-0 decoder",
    ),
    RtlMutantSpec(
        mutant_id="c0_mac61_en_stuck_0",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=119,
        security_class="isa_decode_fault",
        anchor="    assign mac61_en = is_pp_mac61;",
        replacement="    assign mac61_en = 1'b0;",
        description="Disables pp.mac61 instruction decode enable",
    ),
    RtlMutantSpec(
        mutant_id="c0_zeroize_drop_mmode",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=120,
        security_class="privilege_escalation",
        anchor="    assign zeroize_en = (is_pp_zeroize & is_mmode);",
        replacement="    assign zeroize_en = is_pp_zeroize;",
        description="Drops M-mode privilege check on pp.zeroize (U/S-mode vault wipe escalation)",
    ),
    RtlMutantSpec(
        mutant_id="c0_illegal_suppress",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=121,
        security_class="trap_bypass",
        anchor="    assign illegal_custom0 = ((is_custom0 & (~mac61_en)) & (~zeroize_en));",
        replacement="    assign illegal_custom0 = 1'b0;",
        description="Suppresses illegal-instruction trap (mcause=2) on unauthorized/malformed custom-0",
    ),
    RtlMutantSpec(
        mutant_id="c0_illegal_drop_not_zeroize",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=121,
        security_class="isa_decode_fault",
        anchor="    assign illegal_custom0 = ((is_custom0 & (~mac61_en)) & (~zeroize_en));",
        replacement="    assign illegal_custom0 = (is_custom0 & (~mac61_en));",
        description="Flags valid M-mode pp.zeroize as illegal_custom0",
    ),
    RtlMutantSpec(
        mutant_id="c0_zeroize_drop_rs2_check",
        subsystem="custom0_dec",
        module_name="pp_custom0_dec",
        line_hint=117,
        security_class="isa_decode_fault",
        anchor="    assign is_pp_zeroize = (((is_custom0 & (funct3 == 3'h1)) & (funct7 == 7'h0)) & (rs2 == 5'h0));",
        replacement="    assign is_pp_zeroize = ((is_custom0 & (funct3 == 3'h1)) & (funct7 == 7'h0));",
        description="Drops rs2==0 reserved-field check on pp.zeroize (probes TB malformed-rs2 coverage)",
    ),
    # --- Subsystem 5: mac61_alu (pp_mac61_unit, 11 mutants) ---
    RtlMutantSpec(
        mutant_id="mac61_k1_mask_trunc",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=73,
        security_class="crypto_alu_corruption",
        anchor="    assign k1_m = (k1 & 64'h1FFFFFFFFFFFFFFF);\n    assign k2_m = (k2 & 64'h1FFFFFFFFFFFFFFF);\n    assign msg_m = (msg & 64'h1FFFFFFFFFFFFFFF);\n    assign k1_128 =",
        replacement="    assign k1_m = (k1 & 64'h0FFFFFFFFFFFFFFF);\n    assign k2_m = (k2 & 64'h1FFFFFFFFFFFFFFF);\n    assign msg_m = (msg & 64'h1FFFFFFFFFFFFFFF);\n    assign k1_128 =",
        description="Truncates bit 60 of MAC key k1 (halves effective key entropy)",
    ),
    RtlMutantSpec(
        mutant_id="mac61_msg_mask_trunc",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=75,
        security_class="crypto_alu_corruption",
        anchor="    assign msg_m = (msg & 64'h1FFFFFFFFFFFFFFF);\n    assign k1_128 =",
        replacement="    assign msg_m = (msg & 64'h0FFFFFFFFFFFFFFF);\n    assign k1_128 =",
        description="Truncates bit 60 of authenticated message word",
    ),
    RtlMutantSpec(
        mutant_id="mac61_drop_k2_pad",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=79,
        security_class="crypto_alu_corruption",
        anchor="    assign prod = ((k1_128 * msg_128) + k2_128);",
        replacement="    assign prod = (k1_128 * msg_128);",
        description="Drops Wegman-Carter additive one-time pad k2",
    ),
    RtlMutantSpec(
        mutant_id="mac61_mul_to_add",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=79,
        security_class="crypto_alu_corruption",
        anchor="    assign prod = ((k1_128 * msg_128) + k2_128);",
        replacement="    assign prod = ((k1_128 + msg_128) + k2_128);",
        description="Corrupts 128-bit field multiply to addition",
    ),
    RtlMutantSpec(
        mutant_id="mac61_hi1_shift_err",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=81,
        security_class="crypto_alu_corruption",
        anchor="    assign hi1 = prod[124:61];",
        replacement="    assign hi1 = {1'b0, prod[124:62]};",
        description="Introduces off-by-one shift in first Mersenne-61 high-limb fold",
    ),
    RtlMutantSpec(
        mutant_id="mac61_s1_xor_corrupt",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=82,
        security_class="crypto_alu_corruption",
        anchor="    assign s1 = (lo1 + hi1);",
        replacement="    assign s1 = (lo1 ^ hi1);",
        description="Replaces carry-propagating Mersenne fold addition with carry-less XOR",
    ),
    RtlMutantSpec(
        mutant_id="mac61_s2_drop_hi2",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=85,
        security_class="crypto_alu_corruption",
        anchor="    assign s2 = (lo2 + hi2);",
        replacement="    assign s2 = lo2;",
        description="Drops second-stage Mersenne carry hi2",
    ),
    RtlMutantSpec(
        mutant_id="mac61_verify_always_ok",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=88,
        security_class="mac_auth_bypass",
        anchor="    assign verify_ok = (tag_out == expected_tag);",
        replacement="    assign verify_ok = 1'b1;",
        description="Forces MAC tag verification always true (accepts forged messages)",
    ),
    RtlMutantSpec(
        mutant_id="mac61_lo1_zero",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=80,
        security_class="crypto_alu_corruption",
        anchor="    assign lo1 = {3'd0, prod[60:0]};",
        replacement="    assign lo1 = 64'd0;",
        description="Zeroes lower 61-bit product limb in Mersenne fold",
    ),
    RtlMutantSpec(
        mutant_id="mac61_verify_invert",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=88,
        security_class="mac_auth_bypass",
        anchor="    assign verify_ok = (tag_out == expected_tag);",
        replacement="    assign verify_ok = (tag_out != expected_tag);",
        description="Inverts MAC verification comparator (accepts tampered tags)",
    ),
    RtlMutantSpec(
        mutant_id="mac61_ge_p61_disabled",
        subsystem="mac61_alu",
        module_name="pp_mac61_unit",
        line_hint=86,
        security_class="crypto_alu_corruption",
        anchor="    assign ge_p61 = (s2 >= 64'h1FFFFFFFFFFFFFFF);",
        replacement="    assign ge_p61 = 1'b0;",
        description="Disables canonical s2==P61->0 reduction (probes TB coverage of tag_out==0)",
    ),
    # --- Subsystem 6: landauer_csr (pp_popcount8 + pp_landauer_counter, 7 mutants) ---
    RtlMutantSpec(
        mutant_id="land_pop8_drop_q1",
        subsystem="landauer_csr",
        module_name="pp_popcount8",
        line_hint=170,
        security_class="csr_telemetry_fault",
        anchor="    assign count  = {1'b0, q0} + {1'b0, q1};",
        replacement="    assign count  = {1'b0, q0};",
        description="Drops upper 4 bits from 8-bit popcount tree",
    ),
    RtlMutantSpec(
        mutant_id="land_erased_drop_not",
        subsystem="landauer_csr",
        module_name="pp_landauer_counter",
        line_hint=179,
        security_class="csr_telemetry_fault",
        anchor="    wire [63:0] erased_bits  = old_val & (~new_val);",
        replacement="    wire [63:0] erased_bits  = old_val & new_val;",
        description="Computes retained bits instead of 1->0 Landauer bit erasures",
    ),
    RtlMutantSpec(
        mutant_id="land_toggled_or_instead_xor",
        subsystem="landauer_csr",
        module_name="pp_landauer_counter",
        line_hint=180,
        security_class="csr_telemetry_fault",
        anchor="    wire [63:0] toggled_bits = old_val ^ new_val;",
        replacement="    wire [63:0] toggled_bits = old_val | new_val;",
        description="Uses bitwise OR instead of XOR for toggle delta (non-zero on idle)",
    ),
    RtlMutantSpec(
        mutant_id="land_es0_drop_e1",
        subsystem="landauer_csr",
        module_name="pp_landauer_counter",
        line_hint=203,
        security_class="csr_telemetry_fault",
        anchor="    wire [4:0] es0 = {1'b0, e0} + {1'b0, e1};",
        replacement="    wire [4:0] es0 = {1'b0, e0};",
        description="Drops byte-1 popcount from Landauer erasure adder tree",
    ),
    RtlMutantSpec(
        mutant_id="land_ts0_drop_t1",
        subsystem="landauer_csr",
        module_name="pp_landauer_counter",
        line_hint=211,
        security_class="csr_telemetry_fault",
        anchor="    wire [4:0] ts0 = {1'b0, t0} + {1'b0, t1};",
        replacement="    wire [4:0] ts0 = {1'b0, t0};",
        description="Drops byte-1 popcount from Landauer toggle adder tree",
    ),
    RtlMutantSpec(
        mutant_id="land_pop8_s0_zero",
        subsystem="landauer_csr",
        module_name="pp_popcount8",
        line_hint=164,
        security_class="csr_telemetry_fault",
        anchor="    wire [1:0] s0 = {1'b0, x[0]} + {1'b0, x[1]};",
        replacement="    wire [1:0] s0 = 2'd0;",
        description="Zeroes bits [1:0] partial sum inside 8-bit balanced popcount cell",
    ),
    RtlMutantSpec(
        mutant_id="land_es3_drop_high_bytes",
        subsystem="landauer_csr",
        module_name="pp_landauer_counter",
        line_hint=206,
        security_class="csr_telemetry_fault",
        anchor="    wire [4:0] es3 = {1'b0, e6} + {1'b0, e7};",
        replacement="    wire [4:0] es3 = 5'd0;",
        description="Zeroes upper bytes [63:48] of Landauer counter (probes TB high-byte coverage)",
    ),
    # --- Subsystem 7: pmp_firewall (pp_pmp_entry, pp_pmp_firewall, pp_pmp_firewall8, 16 mutants) ---
    RtlMutantSpec(
        mutant_id="pmpe_napot_invert",
        subsystem="pmp_firewall",
        module_name="pp_pmp_entry",
        line_hint=234,
        security_class="pmp_firewall_fault",
        anchor="    wire        napot_hit  = napot_all ? 1'b1 : (((pa ^ (cur_addr << 2)) & (~napot_mask)) == 64'd0);",
        replacement="    wire        napot_hit  = napot_all ? 1'b1 : (((pa ^ (cur_addr << 2)) & (~napot_mask)) != 64'd0);",
        description="Inverts NAPOT physical-address matcher predicate",
    ),
    RtlMutantSpec(
        mutant_id="pmpe_napot_force_hit",
        subsystem="pmp_firewall",
        module_name="pp_pmp_entry",
        line_hint=232,
        security_class="pmp_firewall_bypass",
        anchor="    wire        napot_all = ((cur_addr & 64'h001FFFFFFFFFFFFF) == 64'h001FFFFFFFFFFFFF);",
        replacement="    wire        napot_all = 1'b1;",
        description="Forces every NAPOT entry to wildcard-match entire 64-bit physical space",
    ),
    RtlMutantSpec(
        mutant_id="fw4_locks_zero",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall",
        line_hint=261,
        security_class="csr_telemetry_fault",
        anchor="    assign lock_bits = {cfg3[7], cfg2[7], cfg1[7], cfg0[7]};",
        replacement="    assign lock_bits = 4'b0000;",
        description="Clears Stage-1 4-entry PMP lock_bits telemetry output",
    ),
    RtlMutantSpec(
        mutant_id="fw4_a1_vault_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall",
        line_hint=270,
        security_class="pmp_firewall_bypass",
        anchor="    wire a1 = ((priv_mode == 2'd3) && (cfg1[7] == 1'b0)) ? 1'b1 : ((cfg1 & access_mask) == access_mask);\n    wire a2 = ((priv_mode == 2'd3) && (cfg2[7] == 1'b0)) ? 1'b1 : ((cfg2 & access_mask) == access_mask);\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n\n    assign allow_out =",
        replacement="    wire a1 = 1'b1;\n    wire a2 = ((priv_mode == 2'd3) && (cfg2[7] == 1'b0)) ? 1'b1 : ((cfg2 & access_mask) == access_mask);\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n\n    assign allow_out =",
        description="Bypasses Stage-1 PMP entry 1 permission check (grants U-mode Vault access)",
    ),
    RtlMutantSpec(
        mutant_id="fw4_a2_wx_write_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall",
        line_hint=271,
        security_class="wx_violation",
        anchor="    wire a2 = ((priv_mode == 2'd3) && (cfg2[7] == 1'b0)) ? 1'b1 : ((cfg2 & access_mask) == access_mask);\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n\n    assign allow_out =",
        replacement="    wire a2 = 1'b1;\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n\n    assign allow_out =",
        description="Bypasses Stage-1 PMP entry 2 W^X check (allows writing U-Code)",
    ),
    RtlMutantSpec(
        mutant_id="fw4_a3_wx_exec_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall",
        line_hint=272,
        security_class="wx_violation",
        anchor="    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n\n    assign allow_out =\n        m0 ? a0 :\n        m1 ? a1 :\n        m2 ? a2 :\n        m3 ? a3 :",
        replacement="    wire a3 = 1'b1;\n\n    assign allow_out =\n        m0 ? a0 :\n        m1 ? a1 :\n        m2 ? a2 :\n        m3 ? a3 :",
        description="Bypasses Stage-1 PMP entry 3 W^X check (allows executing U-Data)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_locks_zero",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=311,
        security_class="csr_telemetry_fault",
        anchor="    assign lock_bits = {cfg7[7], cfg6[7], cfg5[7], cfg4[7], cfg3[7], cfg2[7], cfg1[7], cfg0[7]};",
        replacement="    assign lock_bits = 8'h00;",
        description="Clears Stage-3 8-entry PMP lock_bits telemetry output",
    ),
    RtlMutantSpec(
        mutant_id="fw8_a1_smode_vault_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=324,
        security_class="pmp_firewall_bypass",
        anchor="    wire a1 = ((priv_mode == 2'd3) && (cfg1[7] == 1'b0)) ? 1'b1 : ((cfg1 & access_mask) == access_mask);\n    wire a2 = ((priv_mode == 2'd3) && (cfg2[7] == 1'b0)) ? 1'b1 : ((cfg2 & access_mask) == access_mask);\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n    wire a4 =",
        replacement="    wire a1 = 1'b1;\n    wire a2 = ((priv_mode == 2'd3) && (cfg2[7] == 1'b0)) ? 1'b1 : ((cfg2 & access_mask) == access_mask);\n    wire a3 = ((priv_mode == 2'd3) && (cfg3[7] == 1'b0)) ? 1'b1 : ((cfg3 & access_mask) == access_mask);\n    wire a4 =",
        description="Bypasses Stage-3 PMP entry 1 permission check (grants S-mode Vault read)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_a4_domb_wx_write_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=327,
        security_class="wx_violation",
        anchor="    wire a4 = ((priv_mode == 2'd3) && (cfg4[7] == 1'b0)) ? 1'b1 : ((cfg4 & access_mask) == access_mask);",
        replacement="    wire a4 = 1'b1;",
        description="Bypasses Stage-3 Domain-B U-Code W^X write protection (pmp4)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_a5_domb_wx_exec_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=328,
        security_class="wx_violation",
        anchor="    wire a5 = ((priv_mode == 2'd3) && (cfg5[7] == 1'b0)) ? 1'b1 : ((cfg5 & access_mask) == access_mask);",
        replacement="    wire a5 = 1'b1;",
        description="Bypasses Stage-3 Domain-B U-Data W^X execute protection (pmp5)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_a6_sv39_pt_write_bypass",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=329,
        security_class="sv39_pt_tamper",
        anchor="    wire a6 = ((priv_mode == 2'd3) && (cfg6[7] == 1'b0)) ? 1'b1 : ((cfg6 & access_mask) == access_mask);",
        replacement="    wire a6 = 1'b1;",
        description="Allows S-mode write to read-only Sv39 page-table arena (pmp6)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_m4_drop_entry",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=337,
        security_class="pmp_priority_fault",
        anchor="        m4 ? a4 :",
        replacement="        1'b0 ? a4 :",
        description="Drops pmp4 from 8-entry priority mux (denies Domain-B code fetch)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_m6_drop_entry",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=339,
        security_class="pmp_priority_fault",
        anchor="        m6 ? a6 :",
        replacement="        1'b0 ? a6 :",
        description="Drops pmp6 from 8-entry priority mux (denies S-mode Sv39 PTW read)",
    ),
    RtlMutantSpec(
        mutant_id="fw4_m2_drop_entry",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall",
        line_hint=277,
        security_class="pmp_priority_fault",
        anchor="        m1 ? a1 :\n        m2 ? a2 :\n        m3 ? a3 :\n             (priv_mode == 2'd3);",
        replacement="        m1 ? a1 :\n        1'b0 ? a2 :\n        m3 ? a3 :\n             (priv_mode == 2'd3);",
        description="Drops Stage-1 pmp2 priority entry (breaks U-Code execute grant)",
    ),
    RtlMutantSpec(
        mutant_id="fw8_m5_drop_entry",
        subsystem="pmp_firewall",
        module_name="pp_pmp_firewall8",
        line_hint=338,
        security_class="pmp_priority_fault",
        anchor="        m5 ? a5 :",
        replacement="        1'b0 ? a5 :",
        description="Drops Stage-3 pmp5 priority entry (breaks Domain-B U-Data write grant)",
    ),
    RtlMutantSpec(
        mutant_id="pmpe_tor_disabled",
        subsystem="pmp_firewall",
        module_name="pp_pmp_entry",
        line_hint=240,
        security_class="pmp_mode_fault",
        anchor="        (amode == 2'd1) ? tor_hit :",
        replacement="        (amode == 2'd1) ? 1'b0 :",
        description="Disables RISC-V TOR PMP mode in pp_pmp_entry (probes TB non-NAPOT coverage)",
    ),
    # --- Subsystem 8: tt_wrapper (tt_um_physproof_guard, 2 mutants) ---
    RtlMutantSpec(
        mutant_id="tt_pmp_lock_bypass",
        subsystem="tt_wrapper",
        module_name="tt_um_physproof_guard",
        line_hint=640,
        security_class="pmp_lock_bypass",
        anchor="            if (uio_in[7:6] == 2'b11) begin\n                pmp_cfg_reg   <= pmp_next_cfg;",
        replacement="            if (uio_in[7:6] == 2'b11) begin\n                pmp_cfg_reg   <= ui_in;",
        description="Bypasses u_lock in Tiny Tapeout top wrapper (probes TB wrapper instantiation)",
    ),
    RtlMutantSpec(
        mutant_id="tt_uio_vault_leak",
        subsystem="tt_wrapper",
        module_name="tt_um_physproof_guard",
        line_hint=420,
        security_class="secret_bus_leak",
        anchor="    assign uio_out = vault_rdata_bus[7:0];",
        replacement="    assign uio_out = 8'hFF;",
        description="Corrupts Tiny Tapeout uio_out vault bus driver (probes TB wrapper instantiation)",
    ),
)


def verify_rtl_anchors_against_source(rtl_text: str) -> list[str]:
    """Verify every cataloged RTL mutant anchor matches exactly once in `physproof_soc.v`."""
    errs: list[str] = []
    seen: set[str] = set()
    for spec in RTL_MUTATION_SPECS:
        if spec.mutant_id in seen:
            errs.append(f"duplicate mutant_id: {spec.mutant_id}")
        seen.add(spec.mutant_id)
        cnt = rtl_text.count(spec.anchor)
        if cnt != 1:
            errs.append(f"anchor for {spec.mutant_id} matched {cnt} times (expected 1)")
        if spec.anchor == spec.replacement:
            errs.append(f"no-op mutant: {spec.mutant_id}")
    return errs


# ---------------------------------------------------------------------------
# Rust Multi-Core `metal-smt` + `stage0-lrat-check` Differential Fuzz Driver
# ---------------------------------------------------------------------------


def render_metal_smt_fuzz_driver_rs() -> str:
    """Return a zero-external-dep Rust multi-core differential QF_ABV + LRAT fuzz harness.

    Runs inside an ephemeral copy of `metal/` (never mutating `physproof-system` git) and
    outputs strict JSON metrics including 6 forged-LRAT tamper negative controls.
    """
    return r'''//! Ephemeral multi-core differential `QF_ABV` + PQC + Capability + Forged-LRAT harness.
//! Zero external crate dependencies: links directly against `metal-smt` and `#![no_std]` `stage0-lrat-check`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use metal_smt::{AigLit, BvExpr, OwnedLratStep, SmtContext, SolveResult};
use stage0_lrat_check::{
    LratError, LratScratch, StepKind, encode_lrat_step, verify_lrat_binary_with_scratch,
    verify_lrat_with_scratch,
};

const P61: u64 = (1u64 << 61) - 1;
const KYBER_Q: u64 = 3329;
const KYBER_NEG_QINV: u64 = 3327; // 3329 * 3327 == -1 mod 2^16
const DILITHIUM_Q: u64 = 8_380_417;
const DILITHIUM_QINV: u64 = 58_728_449; // 8380417 * 58728449 == 1 mod 2^32

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    #[inline]
    fn bv_mask(&mut self, bits: usize) -> u64 {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        self.next_u64() & mask
    }
}

#[inline]
fn mask_w(w: usize) -> u64 {
    if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
}

#[inline]
fn sign_extend_u64(val: u64, w: usize) -> i64 {
    let shift = 64 - w;
    ((val << shift) as i64) >> shift
}

#[inline]
fn bv_rotl_u64(val: u64, r: usize, w: usize) -> u64 {
    let m = mask_w(w);
    let v = val & m;
    let r = r % w;
    if r == 0 { v } else { ((v << r) | (v >> (w - r))) & m }
}

#[inline]
fn bv_rotr_u64(val: u64, r: usize, w: usize) -> u64 {
    let m = mask_w(w);
    let v = val & m;
    let r = r % w;
    if r == 0 { v } else { ((v >> r) | (v << (w - r))) & m }
}

fn smt_rotl(smt: &mut SmtContext, a: &BvExpr, r: usize) -> BvExpr {
    let w = a.width();
    let r = r % w;
    if r == 0 {
        return a.clone();
    }
    let hi = smt.bv_shl_const(a, r);
    let lo = smt.bv_lshr_const(a, w - r);
    smt.bv_or(&hi, &lo)
}

fn smt_rotr(smt: &mut SmtContext, a: &BvExpr, r: usize) -> BvExpr {
    let w = a.width();
    let r = r % w;
    if r == 0 {
        return a.clone();
    }
    let lo = smt.bv_lshr_const(a, r);
    let hi = smt.bv_shl_const(a, w - r);
    smt.bv_or(&lo, &hi)
}

/// Where a disagreement happened. `rng_state` is the generator state right before the query, so
/// `Rng(rng_state)` passed to the same family function builds exactly this query again.
struct Witness {
    thread: usize,
    index: usize,
    family: usize,
    rng_state: u64,
}

const MAX_WITNESSES_PER_THREAD: usize = 16;

#[derive(Default, Clone)]
struct FamilyStats {
    queries: u64,
    sat: u64,
    unsat: u64,
    soundness_disagreements: u64,
    sat_model_failures: u64,
    lrat_slice_verified: u64,
    lrat_binary_verified: u64,
    lrat_failures: u64,
    total_lrat_steps: u64,
    max_lrat_steps: u64,
    total_lrat_wire_bytes: u64,
    total_lrat_deletes: u64,
    total_cegar_rounds: u64,
    total_array_lemmas: u64,
}

impl FamilyStats {
    fn merge(&mut self, o: &Self) {
        self.queries += o.queries;
        self.sat += o.sat;
        self.unsat += o.unsat;
        self.soundness_disagreements += o.soundness_disagreements;
        self.sat_model_failures += o.sat_model_failures;
        self.lrat_slice_verified += o.lrat_slice_verified;
        self.lrat_binary_verified += o.lrat_binary_verified;
        self.lrat_failures += o.lrat_failures;
        self.total_lrat_steps += o.total_lrat_steps;
        self.max_lrat_steps = self.max_lrat_steps.max(o.max_lrat_steps);
        self.total_lrat_wire_bytes += o.total_lrat_wire_bytes;
        self.total_lrat_deletes += o.total_lrat_deletes;
        self.total_cegar_rounds += o.total_cegar_rounds;
        self.total_array_lemmas += o.total_array_lemmas;
    }
}

fn record_outcome(
    stats: &mut FamilyStats,
    res: SolveResult,
    expected: Option<bool>, // Some(true)=SAT, Some(false)=UNSAT, None=verify witness or LRAT
    root_lits: &[AigLit],
    sat_check: impl FnOnce(&metal_smt::Model) -> bool,
) {
    stats.queries += 1;
    match res {
        SolveResult::Sat(model) => {
            stats.sat += 1;
            let st = model.stats();
            stats.total_cegar_rounds += st.cegar_rounds as u64;
            stats.total_array_lemmas += st.array_lemmas as u64;
            if expected == Some(false) {
                stats.soundness_disagreements += 1;
            }
            let mut ok = true;
            for &lit in root_lits {
                if !model.eval_bool(lit) {
                    ok = false;
                }
            }
            if !sat_check(&model) {
                ok = false;
            }
            if !ok {
                stats.sat_model_failures += 1;
                stats.soundness_disagreements += 1;
            }
        }
        SolveResult::Unsat(cert) => {
            stats.unsat += 1;
            if expected == Some(true) {
                stats.soundness_disagreements += 1;
            }
            let slice_ok = cert.verify().is_ok();
            let bin_res = cert.verify_binary();
            if slice_ok {
                stats.lrat_slice_verified += 1;
            }
            let bin_ok = match bin_res {
                Ok(wire) => {
                    stats.lrat_binary_verified += 1;
                    stats.total_lrat_wire_bytes += wire.len() as u64;
                    true
                }
                Err(_) => false,
            };
            if !slice_ok || !bin_ok {
                stats.lrat_failures += 1;
                stats.soundness_disagreements += 1;
            }
            let steps = cert.steps.len() as u64;
            stats.total_lrat_steps += steps;
            stats.max_lrat_steps = stats.max_lrat_steps.max(steps);
            stats.total_lrat_deletes += cert.stats.deleted_clauses;
            stats.total_cegar_rounds += cert.stats.cegar_rounds as u64;
            stats.total_array_lemmas += cert.stats.array_lemmas as u64;
        }
    }
}

/// Family 0: Differential ALU, carry/borrow, shift, rotate, extract/concat, sext/zext semantics.
fn run_family_bv_arith_shift_rotate(rng: &mut Rng, stats: &mut FamilyStats) {
    let widths = [8usize, 16, 32, 64];
    let w = widths[rng.range(widths.len())];
    let m = mask_w(w);
    let mut smt = SmtContext::new();
    let a = smt.bv_var("a", w);
    let b = smt.bv_var("b", w);

    match rng.range(6) {
        // 0: Concrete-pinned 4-op ALU+shift+rotate pipeline vs exact Rust u64 reference
        0 => {
            let va = rng.bv_mask(w);
            let vb = rng.bv_mask(w);
            let k = rng.bv_mask(w);
            let rot = 1 + rng.range(w - 1);
            let sh = 1 + rng.range((w / 2).max(1));

            let ca = smt.bv_const(va, w);
            let cb = smt.bv_const(vb, w);
            let ck = smt.bv_const(k, w);
            let eq_a = smt.bv_eq(&a, &ca);
            let eq_b = smt.bv_eq(&b, &cb);
            smt.assert(eq_a);
            smt.assert(eq_b);

            let t1 = smt.bv_add(&a, &b);
            let t2 = smt_rotl(&mut smt, &t1, rot);
            let t3 = smt.bv_xor(&t2, &ck);
            let t4 = smt.bv_ashr_const(&t3, sh);
            let t5 = smt.bv_sub(&t4, &b);

            let ref1 = va.wrapping_add(vb) & m;
            let ref2 = bv_rotl_u64(ref1, rot, w);
            let ref3 = (ref2 ^ k) & m;
            let ref4 = ((sign_extend_u64(ref3, w) >> sh) as u64) & m;
            let ref5 = ref4.wrapping_sub(vb) & m;

            let cref = smt.bv_const(ref5, w);
            let expect_sat = rng.range(2) == 0;
            let q = if expect_sat {
                smt.bv_eq(&t5, &cref)
            } else {
                smt.bv_ne(&t5, &cref)
            };
            smt.assert(q);
            let roots = [eq_a, eq_b, q];
            record_outcome(stats, smt.solve(), Some(expect_sat), &roots, |mdl| {
                mdl.get_var("a") == Some(va)
                    && mdl.get_var("b") == Some(vb)
                    && mdl.eval_bv(&t5) == ref5
            });
        }
        // 1: Rotate inverse universal theorem: rotl(rotr(a, r), r) == a (or perturbed SAT)
        1 => {
            let r = 1 + rng.range(w - 1);
            let rr = smt_rotr(&mut smt, &a, r);
            let back = smt_rotl(&mut smt, &rr, r);
            if rng.range(2) == 0 {
                let neq = smt.bv_ne(&back, &a);
                smt.assert(neq);
                record_outcome(stats, smt.solve(), Some(false), &[neq], |_| false);
            } else {
                let target = rng.bv_mask(w);
                let ct = smt.bv_const(target, w);
                let eq = smt.bv_eq(&back, &ct);
                smt.assert(eq);
                record_outcome(stats, smt.solve(), Some(true), &[eq], |mdl| {
                    let va = mdl.get_var("a").unwrap();
                    bv_rotl_u64(bv_rotr_u64(va, r, w), r, w) == target
                });
            }
        }
        // 2: Carry/borrow exact equivalence: carry(a+b) <-> (a+b <_u a) and borrow(a-b) <-> (a <_u b)
        2 => {
            if rng.range(2) == 0 {
                let (sum, carry) = smt.bv_add_with_carry(&a, &b);
                let wrap = smt.bv_ult(&sum, &a);
                let diff = smt.bool_xor(carry, wrap);
                smt.assert(diff);
                record_outcome(stats, smt.solve(), Some(false), &[diff], |_| false);
            } else {
                let (_d, borrow) = smt.bv_sub_with_borrow(&a, &b);
                let lt = smt.bv_ult(&a, &b);
                let diff = smt.bool_xor(borrow, lt);
                smt.assert(diff);
                record_outcome(stats, smt.solve(), Some(false), &[diff], |_| false);
            }
        }
        // 3: Signed vs unsigned MSB-flip equivalence: (a <_s b) <-> ((a^SIGN) <_u (b^SIGN))
        3 => {
            let sign = 1u64 << (w - 1);
            let cs = smt.bv_const(sign, w);
            let slt = smt.bv_slt(&a, &b);
            let ax = smt.bv_xor(&a, &cs);
            let bx = smt.bv_xor(&b, &cs);
            let ult = smt.bv_ult(&ax, &bx);
            if rng.range(2) == 0 {
                let diff = smt.bool_xor(slt, ult);
                smt.assert(diff);
                record_outcome(stats, smt.solve(), Some(false), &[diff], |_| false);
            } else {
                // SAT witness with a <_s b and a >_u b (i.e., a negative, b non-negative)
                let ugt = smt.bv_ugt(&a, &b);
                let both = smt.bool_and(slt, ugt);
                smt.assert(both);
                record_outcome(stats, smt.solve(), Some(true), &[both], |mdl| {
                    let va = mdl.get_var("a").unwrap();
                    let vb = mdl.get_var("b").unwrap();
                    sign_extend_u64(va, w) < sign_extend_u64(vb, w) && va > vb
                });
            }
        }
        // 4: Extract / concat / sext / zext round-trip
        4 => {
            let half = w / 2;
            let hi = smt.bv_extract(&a, w - 1, half);
            let lo = smt.bv_extract(&a, half - 1, 0);
            let rejoined = smt.bv_concat(&hi, &lo);
            let sx = smt.bv_sext(&lo, half);
            let shl = smt.bv_shl_const(&a, half);
            let ashr = smt.bv_ashr_const(&shl, half);
            let b1 = smt.bv_ne(&rejoined, &a);
            let b2 = smt.bv_ne(&sx, &ashr);
            let bad = smt.bool_or(b1, b2);
            smt.assert(bad);
            record_outcome(stats, smt.solve(), Some(false), &[bad], |_| false);
        }
        // 5: Add/sub modular inverse (a + b) - b == a + ITE congruence
        _ => {
            let sum = smt.bv_add(&a, &b);
            let back = smt.bv_sub(&sum, &b);
            if rng.range(2) == 0 {
                let neq = smt.bv_ne(&back, &a);
                smt.assert(neq);
                record_outcome(stats, smt.solve(), Some(false), &[neq], |_| false);
            } else {
                let target = rng.bv_mask(w);
                let ct = smt.bv_const(target, w);
                let eq = smt.bv_eq(&sum, &ct);
                let ne = smt.bv_ne(&a, &b);
                smt.assert(eq);
                smt.assert(ne);
                record_outcome(stats, smt.solve(), Some(true), &[eq, ne], |mdl| {
                    let va = mdl.get_var("a").unwrap();
                    let vb = mdl.get_var("b").unwrap();
                    (va.wrapping_add(vb) & m) == target && va != vb
                });
            }
        }
    }
}

/// Family 1: PQC Montgomery/Barrett (ML-KEM Kyber q=3329, ML-DSA Dilithium q=8380417),
/// Wegman-Carter Mersenne P61 = 2^61-1 folding, and exhaustive-oracle small Wallace `bv_mul`.
fn run_family_pqc_montgomery_barrett(rng: &mut Rng, stats: &mut FamilyStats) {
    let mut smt = SmtContext::new();
    match rng.range(5) {
        // 0: ML-KEM (Kyber q=3329) Montgomery reduction + symbolic sparse-prime identity (3329 = 1 + 2^8 + 2^10 + 2^11)
        0 => {
            if rng.range(2) == 0 {
                // Symbolic 32-bit Kyber modulus shift-add equivalence: a * 3329 == a + (a<<8) + (a<<10) + (a<<11)
                let a = smt.bv_var("a", 32);
                let mul_q = smt.bv_mul_const(&a, KYBER_Q);
                let s8 = smt.bv_shl_const(&a, 8);
                let s10 = smt.bv_shl_const(&a, 10);
                let s11 = smt.bv_shl_const(&a, 11);
                let p1 = smt.bv_add(&a, &s8);
                let p2 = smt.bv_add(&p1, &s10);
                let p3 = smt.bv_add(&p2, &s11);
                let neq = smt.bv_ne(&mul_q, &p3);
                smt.assert(neq);
                record_outcome(stats, smt.solve(), Some(false), &[neq], |_| false);
            } else {
                // Concrete-seeded 32-bit Kyber Montgomery reduction circuit vs exact Rust arithmetic!
                let va = rng.next_u64() % KYBER_Q;
                let vb = rng.next_u64() % KYBER_Q;
                let vt = va * vb;
                let t = smt.bv_var("t", 32);
                let ct = smt.bv_const(vt, 32);
                let eq_t = smt.bv_eq(&t, &ct);
                smt.assert(eq_t);

                let t_lo = smt.bv_extract(&t, 15, 0);
                let u16_v = smt.bv_mul_const(&t_lo, KYBER_NEG_QINV);
                let u32_v = smt.bv_zext(&u16_v, 16);
                let uq = smt.bv_mul_const(&u32_v, KYBER_Q);
                let sum = smt.bv_add(&t, &uq);
                let sum_lo = smt.bv_extract(&sum, 15, 0);
                let zero16 = smt.bv_const(0, 16);
                let red = smt.bv_lshr_const(&sum, 16);

                let ref_u = ((vt & 0xFFFF).wrapping_mul(KYBER_NEG_QINV)) & 0xFFFF;
                let ref_sum = vt + ref_u * KYBER_Q;
                debug_assert!((ref_sum & 0xFFFF) == 0);
                let ref_r = ref_sum >> 16;
                debug_assert!(((ref_r << 16) % KYBER_Q) == (vt % KYBER_Q));
                let cr = smt.bv_const(ref_r, 32);

                let expect_sat = rng.range(2) == 0;
                let q = if expect_sat {
                    let e1 = smt.bv_eq(&sum_lo, &zero16);
                    let e2 = smt.bv_eq(&red, &cr);
                    smt.bool_and(e1, e2)
                } else {
                    let n1 = smt.bv_ne(&sum_lo, &zero16);
                    let n2 = smt.bv_ne(&red, &cr);
                    smt.bool_or(n1, n2)
                };
                smt.assert(q);
                record_outcome(stats, smt.solve(), Some(expect_sat), &[eq_t, q], |mdl| {
                    mdl.eval_bv(&red) == ref_r && mdl.eval_bv(&sum_lo) == 0
                });
            }
        }
        // 1: ML-KEM (Kyber q=3329) Barrett reduction concrete-seeded differential check
        1 => {
            let vx = rng.bv_mask(16);
            let x = smt.bv_var("x", 16);
            let cx = smt.bv_const(vx, 16);
            let eq_x = smt.bv_eq(&x, &cx);
            smt.assert(eq_x);

            // Barrett v = floor(2^26 / 3329) = 20159; q_hat = (x * 20159 + 2^25) >> 26
            let x48 = smt.bv_zext(&x, 32);
            let prod = smt.bv_mul_const(&x48, 20159);
            let half = smt.bv_const(1u64 << 25, 48);
            let rounded = smt.bv_add(&prod, &half);
            let qhat = smt.bv_lshr_const(&rounded, 26);
            let qmul = smt.bv_mul_const(&qhat, KYBER_Q);
            let rem48 = smt.bv_sub(&x48, &qmul);
            let rem16 = smt.bv_extract(&rem48, 15, 0);

            let ref_qhat = (vx * 20159 + (1u64 << 25)) >> 26;
            let ref_rem = (vx.wrapping_sub(ref_qhat * KYBER_Q)) & 0xFFFF;
            let cref = smt.bv_const(ref_rem, 16);

            let expect_sat = rng.range(2) == 0;
            let q = if expect_sat {
                smt.bv_eq(&rem16, &cref)
            } else {
                smt.bv_ne(&rem16, &cref)
            };
            smt.assert(q);
            record_outcome(stats, smt.solve(), Some(expect_sat), &[eq_x, q], |mdl| {
                mdl.eval_bv(&rem16) == ref_rem
            });
        }
        // 2: ML-DSA (Dilithium q=8380417) 64-bit Montgomery divisibility + symbolic 12-bit NTT butterfly
        2 => {
            if rng.range(2) == 0 {
                // Concrete-seeded 64-bit Dilithium Montgomery divisibility: (t - ((t_lo * QINV) mod 2^32) * Q) & 0xFFFFFFFF == 0
                let va = rng.next_u64() % DILITHIUM_Q;
                let vb = rng.next_u64() % DILITHIUM_Q;
                let vt = va * vb;
                let t = smt.bv_var("t", 64);
                let ct = smt.bv_const(vt, 64);
                let eq_t = smt.bv_eq(&t, &ct);
                smt.assert(eq_t);

                let t_lo = smt.bv_extract(&t, 31, 0);
                let m32 = smt.bv_mul_const(&t_lo, DILITHIUM_QINV);
                let m64 = smt.bv_zext(&m32, 32);
                let mq = smt.bv_mul_const(&m64, DILITHIUM_Q);
                let diff = smt.bv_sub(&t, &mq);
                let lo_rem = smt.bv_extract(&diff, 31, 0);
                let zero32 = smt.bv_const(0, 32);

                let expect_sat = rng.range(2) == 0;
                let q = if expect_sat {
                    smt.bv_eq(&lo_rem, &zero32)
                } else {
                    smt.bv_ne(&lo_rem, &zero32)
                };
                smt.assert(q);
                record_outcome(stats, smt.solve(), Some(expect_sat), &[eq_t, q], |mdl| {
                    mdl.eval_bv(&lo_rem) == 0
                });
            } else {
                // Symbolic 12-bit NTT Cooley-Tukey butterfly (exercises deep CDCL + multi-step LRAT):
                // (a + wb) + (a - wb) == (a << 1)
                let a = smt.bv_var("a", 12);
                let wb = smt.bv_var("wb", 12);
                let ap = smt.bv_add(&a, &wb);
                let bp = smt.bv_sub(&a, &wb);
                let sum = smt.bv_add(&ap, &bp);
                let two_a = smt.bv_shl_const(&a, 1);
                let neq = smt.bv_ne(&sum, &two_a);
                smt.assert(neq);
                record_outcome(stats, smt.solve(), Some(false), &[neq], |_| false);
            }
        }
        // 3: Wegman-Carter Mersenne P61 = 2^61-1 folding theorem (matching physproof_soc.v pp_mac61_unit)
        3 => {
            let lo1 = smt.bv_var("lo1", 64);
            let hi1 = smt.bv_var("hi1", 64);
            let p61_c = smt.bv_const(P61, 64);
            let g1 = smt.bv_ule(&lo1, &p61_c);
            let g2 = smt.bv_ule(&hi1, &p61_c);
            smt.assert(g1);
            smt.assert(g2);

            let s1 = smt.bv_add(&lo1, &hi1);
            let lo2 = smt.bv_and(&s1, &p61_c);
            let hi2 = smt.bv_lshr_const(&s1, 61);
            let s2 = smt.bv_add(&lo2, &hi2);
            let ge = smt.bv_uge(&s2, &p61_c);
            let sub = smt.bv_sub(&s2, &p61_c);
            let tag = smt.bv_ite(ge, &sub, &s2);

            if rng.range(3) != 0 {
                // Universal theorem: canonical folded tag is strictly < 2^61-1!
                let bad = smt.bv_uge(&tag, &p61_c);
                smt.assert(bad);
                record_outcome(stats, smt.solve(), Some(false), &[g1, g2, bad], |_| false);
            } else {
                // Concrete boundary check against 128-bit exact Rust mod P61
                let vlo = rng.next_u64() & P61;
                let vhi = rng.next_u64() & P61;
                let clo = smt.bv_const(vlo, 64);
                let chi = smt.bv_const(vhi, 64);
                let e1 = smt.bv_eq(&lo1, &clo);
                let e2 = smt.bv_eq(&hi1, &chi);
                let expected_tag = ((vlo as u128 + vhi as u128) % (P61 as u128)) as u64;
                let ctag = smt.bv_const(expected_tag, 64);
                let e3 = smt.bv_eq(&tag, &ctag);
                smt.assert(e1);
                smt.assert(e2);
                smt.assert(e3);
                record_outcome(stats, smt.solve(), Some(true), &[g1, g2, e1, e2, e3], |mdl| {
                    mdl.eval_bv(&tag) == expected_tag
                });
            }
        }
        // 4: General Wallace 4-bit symbolic multiplier cross-checked against 100% exhaustive 256-state oracle
        _ => {
            let w = 4usize;
            let k = rng.bv_mask(w);
            let a = smt.bv_var("a", w);
            let b = smt.bv_var("b", w);
            let prod = smt.bv_mul(&a, &b);
            let one = smt.bv_const(1, w);
            let ck = smt.bv_const(k, w);
            let eq = smt.bv_eq(&prod, &ck);
            let ga = smt.bv_ugt(&a, &one);
            let gb = smt.bv_ugt(&b, &one);
            smt.assert(eq);
            smt.assert(ga);
            smt.assert(gb);

            // Exhaustive 16x16 ground truth!
            let mut has_sat = false;
            for va in 2u64..16 {
                for vb in 2u64..16 {
                    if ((va * vb) & 0xF) == k {
                        has_sat = true;
                        break;
                    }
                }
            }
            record_outcome(stats, smt.solve(), Some(has_sat), &[eq, ga, gb], |mdl| {
                let va = mdl.get_var("a").unwrap();
                let vb = mdl.get_var("b").unwrap();
                va > 1 && vb > 1 && ((va * vb) & 0xF) == k
            });
        }
    }
}

/// Family 2: Disjoint Capability Arrays (`QF_ABV`) — McCarthy ROW, shadowing, Ackermann, Stage-0 isolation.
fn run_family_cap_disjoint_arrays(rng: &mut Rng, stats: &mut FamilyStats) {
    let widths = [8usize, 16, 32, 64];
    let w = widths[rng.range(widths.len())];
    let mut smt = SmtContext::new();

    match rng.range(4) {
        // 0: ROW same-index UNSAT vs unconstrained SAT
        0 => {
            let m0 = smt.fresh_array("cap_ram", w, w);
            let i1 = smt.bv_var("i1", w);
            let i2 = smt.bv_var("i2", w);
            let v1 = smt.bv_var("v1", w);
            let m1 = smt.store(m0, &i1, &v1);
            let rd = smt.select(m1, &i2);
            let ne = smt.bv_ne(&rd, &v1);
            if rng.range(2) == 0 {
                let eq = smt.bv_eq(&i1, &i2);
                smt.assert(eq);
                smt.assert(ne);
                record_outcome(stats, smt.solve(), Some(false), &[eq, ne], |_| false);
            } else {
                smt.assert(ne);
                record_outcome(stats, smt.solve(), Some(true), &[ne], |mdl| {
                    let vi1 = mdl.get_var("i1").unwrap();
                    let vi2 = mdl.get_var("i2").unwrap();
                    let vv1 = mdl.get_var("v1").unwrap();
                    vi1 != vi2 && mdl.eval_bv(&rd) != vv1
                });
            }
        }
        // 1: Two-store shadowing with or without non-aliasing guard
        1 => {
            let m0 = smt.fresh_array("cap_ram", w, w);
            let i1 = smt.bv_var("i1", w);
            let i2 = smt.bv_var("i2", w);
            let v1 = smt.bv_var("v1", w);
            let v2 = smt.bv_var("v2", w);
            let m1 = smt.store(m0, &i1, &v1);
            let m2 = smt.store(m1, &i2, &v2);
            let rd = smt.select(m2, &i1);
            let ne_val = smt.bv_ne(&rd, &v1);
            if rng.range(2) == 0 {
                let ne_idx = smt.bv_ne(&i1, &i2);
                smt.assert(ne_idx);
                smt.assert(ne_val);
                record_outcome(stats, smt.solve(), Some(false), &[ne_idx, ne_val], |_| false);
            } else {
                smt.assert(ne_val);
                record_outcome(stats, smt.solve(), Some(true), &[ne_val], |mdl| {
                    let vi1 = mdl.get_var("i1").unwrap();
                    let vi2 = mdl.get_var("i2").unwrap();
                    let vv1 = mdl.get_var("v1").unwrap();
                    let vv2 = mdl.get_var("v2").unwrap();
                    vi1 == vi2 && mdl.eval_bv(&rd) == vv2 && vv2 != vv1
                });
            }
        }
        // 2: 64-bit Stage-0 Monitor / Arena / DMA disjoint capability non-interference
        2 => {
            let mem0 = smt.fresh_array("phys_mem", 64, 64);
            let a_sec = smt.bv_var("a_sec", 64);
            let a_ar = smt.bv_var("a_ar", 64);
            let a_dma = smt.bv_var("a_dma", 64);
            let v_ar = smt.bv_var("v_ar", 64);
            let v_dma = smt.bv_var("v_dma", 64);

            let s0_lo = smt.bv_const(0x8000_0000, 64);
            let s0_hi = smt.bv_const(0x8010_0000, 64);
            let ar_lo = smt.bv_const(0x8010_0000, 64);
            let ar_hi = smt.bv_const(0x8050_0000, 64);
            let dm_lo = smt.bv_const(0x8100_0000, 64);
            let dm_hi = smt.bv_const(0x8104_0000, 64);

            let guards = [
                smt.bv_uge(&a_sec, &s0_lo),
                smt.bv_ult(&a_sec, &s0_hi),
                smt.bv_uge(&a_ar, &ar_lo),
                smt.bv_ult(&a_ar, &ar_hi),
                smt.bv_uge(&a_dma, &dm_lo),
                smt.bv_ult(&a_dma, &dm_hi),
            ];
            for &g in &guards {
                smt.assert(g);
            }
            let before = smt.select(mem0, &a_sec);
            let mem1 = smt.store(mem0, &a_ar, &v_ar);
            let mem2 = smt.store(mem1, &a_dma, &v_dma);
            let after = smt.select(mem2, &a_sec);
            let corrupt = smt.bv_ne(&before, &after);
            smt.assert(corrupt);
            let mut roots = guards.to_vec();
            roots.push(corrupt);
            record_outcome(stats, smt.solve(), Some(false), &roots, |_| false);
        }
        // 3: Ackermann transitivity UNSAT vs Disjoint Fresh Capability Arrays SAT
        _ => {
            if rng.range(2) == 0 {
                let m0 = smt.fresh_array("shared", w, w);
                let i1 = smt.bv_var("i1", w);
                let i2 = smt.bv_var("i2", w);
                let i3 = smt.bv_var("i3", w);
                let r1 = smt.select(m0, &i1);
                let r3 = smt.select(m0, &i3);
                let e1 = smt.bv_eq(&i1, &i2);
                let e2 = smt.bv_eq(&i2, &i3);
                let nr = smt.bv_ne(&r1, &r3);
                smt.assert(e1);
                smt.assert(e2);
                smt.assert(nr);
                record_outcome(stats, smt.solve(), Some(false), &[e1, e2, nr], |_| false);
            } else {
                let ram = smt.fresh_array("ram_cap", w, w);
                let mmio = smt.fresh_array("mmio_cap", w, w);
                let addr = smt.bv_var("addr", w);
                let val = smt.bv_var("val", w);
                let ram1 = smt.store(ram, &addr, &val);
                let r_ram = smt.select(ram1, &addr);
                let r_mmio = smt.select(mmio, &addr);
                let diff = smt.bv_ne(&r_ram, &r_mmio);
                smt.assert(diff);
                record_outcome(stats, smt.solve(), Some(true), &[diff], |mdl| {
                    mdl.eval_bv(&r_ram) == mdl.get_var("val").unwrap()
                        && mdl.eval_bv(&r_ram) != mdl.eval_bv(&r_mmio)
                });
            }
        }
    }
}

/// Family 3: 64-bit Hardware Capability Bounds & RISC-V PMP NAPOT Range Equivalence.
fn run_family_hw_cap_bounds_64(rng: &mut Rng, stats: &mut FamilyStats) {
    let mut smt = SmtContext::new();
    if rng.range(2) == 0 {
        // 64-bit aperture + Stage-0 non-overlap safety vs off-by-N exploit
        let base = 0x2003_0000u64 + ((rng.next_u64() & 0x0F) << 16);
        let size = 0x0001_0000u64;
        let end = base + size;
        let mon_base = 0x2000_0000u64;
        let mon_end = 0x2001_0000u64;
        let width = [1u64, 4, 8, 64][rng.range(4)];
        let safe = rng.range(2) == 0;
        let max_off = if safe { size - width } else { size + 64 };

        let off = smt.bv_var("off", 64);
        let c_max = smt.bv_const(max_off, 64);
        let guard = smt.bv_ule(&off, &c_max);
        smt.assert(guard);

        let c_base = smt.bv_const(base, 64);
        let c_end = smt.bv_const(end, 64);
        let c_w = smt.bv_const(width, 64);
        let c_mb = smt.bv_const(mon_base, 64);
        let c_me = smt.bv_const(mon_end, 64);

        let (ea, c1) = smt.bv_add_with_carry(&c_base, &off);
        let (ea_end, c2) = smt.bv_add_with_carry(&ea, &c_w);
        let below = smt.bv_ult(&ea, &c_base);
        let above = smt.bv_ugt(&ea_end, &c_end);
        let ov1 = smt.bv_ult(&ea, &c_me);
        let ov2 = smt.bv_ugt(&ea_end, &c_mb);
        let hits_mon = smt.bool_and(ov1, ov2);

        let b1 = smt.bool_or(c1, c2);
        let b2 = smt.bool_or(below, above);
        let b3 = smt.bool_or(b1, b2);
        let viol = smt.bool_or(b3, hits_mon);
        smt.assert(viol);

        record_outcome(stats, smt.solve(), Some(!safe), &[guard, viol], |mdl| {
            let voff = mdl.get_var("off").unwrap();
            let (vea, vc1) = base.overflowing_add(voff);
            let (vea_end, vc2) = vea.overflowing_add(width);
            voff <= max_off && (vc1 || vc2 || vea < base || vea_end > end || (vea < mon_end && vea_end > mon_base))
        });
    } else {
        // 64-bit RISC-V PMP NAPOT matcher equivalence (matches physproof_soc.v pp_pmp_entry)
        // Region: 4 KiB aligned page [page_base, page_base + 4096) => pmpaddr = (page_base >> 2) | 0x1FF
        let page_idx = 0x80000u64 + (rng.next_u64() & 0xFF);
        let page_base = page_idx << 12;
        let page_end = page_base + 4096;
        let pmpaddr = (page_base >> 2) | 0x1FF;
        let napot_mask = ((pmpaddr ^ (pmpaddr + 1)) << 2) | 3; // 0xFFF

        let pa = smt.bv_var("pa", 64);
        let c_lo = smt.bv_const(page_base, 64);
        let c_hi = smt.bv_const(page_end, 64);
        let c_addr_sh = smt.bv_const(pmpaddr << 2, 64);
        let c_nmask = smt.bv_const(!napot_mask, 64);
        let zero = smt.bv_const(0, 64);

        let x = smt.bv_xor(&pa, &c_addr_sh);
        let masked = smt.bv_and(&x, &c_nmask);
        let napot_hit = smt.bv_eq(&masked, &zero);

        let ge_lo = smt.bv_uge(&pa, &c_lo);
        let lt_hi = smt.bv_ult(&pa, &c_hi);
        let in_range = smt.bool_and(ge_lo, lt_hi);

        if rng.range(2) == 0 {
            // Universal equivalence: napot_hit <-> (page_base <= pa < page_end)
            let diff = smt.bool_xor(napot_hit, in_range);
            smt.assert(diff);
            record_outcome(stats, smt.solve(), Some(false), &[diff], |_| false);
        } else {
            // SAT witness strictly inside the NAPOT page
            smt.assert(napot_hit);
            record_outcome(stats, smt.solve(), Some(true), &[napot_hit], |mdl| {
                let vpa = mdl.get_var("pa").unwrap();
                vpa >= page_base && vpa < page_end
            });
        }
    }
}

/// Family 4: Adversarial Random `QF_ABV` Expression DAGs cross-checked against 100% exhaustive oracle!
fn run_family_random_qf_abv_dags(rng: &mut Rng, stats: &mut FamilyStats) {
    // 4-bit 2-var (256 states) exhaustive exact oracle over random depth-5 DAG of BV + ITE + CMP ops!
    let w = 4usize;
    let m = 0xFu64;
    let mut smt = SmtContext::new();
    let a = smt.bv_var("a", w);
    let b = smt.bv_var("b", w);

    #[derive(Clone, Copy)]
    enum DagOp {
        Add(usize, usize),
        Sub(usize, usize),
        And(usize, usize),
        Or(usize, usize),
        Xor(usize, usize),
        Not(usize),
        Shl(usize, usize),
        Lshr(usize, usize),
        Ashr(usize, usize),
        Rotl(usize, usize),
        MulConst(usize, u64),
        IteUlt(usize, usize, usize, usize),
    }

    let mut nodes: Vec<BvExpr> = vec![a, b];
    let mut ops: Vec<DagOp> = Vec::with_capacity(6);
    let depth = 4 + rng.range(3); // 4..=6 random DAG layers

    for _ in 0..depth {
        let n = nodes.len();
        let i = rng.range(n);
        let j = rng.range(n);
        let (expr, op) = match rng.range(12) {
            0 => (smt.bv_add(&nodes[i], &nodes[j]), DagOp::Add(i, j)),
            1 => (smt.bv_sub(&nodes[i], &nodes[j]), DagOp::Sub(i, j)),
            2 => (smt.bv_and(&nodes[i], &nodes[j]), DagOp::And(i, j)),
            3 => (smt.bv_or(&nodes[i], &nodes[j]), DagOp::Or(i, j)),
            4 => (smt.bv_xor(&nodes[i], &nodes[j]), DagOp::Xor(i, j)),
            5 => (smt.bv_not(&nodes[i]), DagOp::Not(i)),
            6 => {
                let s = 1 + rng.range(3);
                (smt.bv_shl_const(&nodes[i], s), DagOp::Shl(i, s))
            }
            7 => {
                let s = 1 + rng.range(3);
                (smt.bv_lshr_const(&nodes[i], s), DagOp::Lshr(i, s))
            }
            8 => {
                let s = 1 + rng.range(3);
                (smt.bv_ashr_const(&nodes[i], s), DagOp::Ashr(i, s))
            }
            9 => {
                let r = 1 + rng.range(3);
                (smt_rotl(&mut smt, &nodes[i], r), DagOp::Rotl(i, r))
            }
            10 => {
                let c = 1 + (rng.next_u64() % 15);
                (smt.bv_mul_const(&nodes[i], c), DagOp::MulConst(i, c))
            }
            _ => {
                let t = rng.range(n);
                let e = rng.range(n);
                let cond = smt.bv_ult(&nodes[i], &nodes[j]);
                (smt.bv_ite(cond, &nodes[t], &nodes[e]), DagOp::IteUlt(i, j, t, e))
            }
        };
        nodes.push(expr);
        ops.push(op);
    }

    let last = nodes.len() - 1;
    let prev = last - 1;
    let cmp_kind = rng.range(4);
    let target_k = rng.bv_mask(w);
    let ck = smt.bv_const(target_k, w);

    let pred = match cmp_kind {
        0 => smt.bv_eq(&nodes[last], &ck),
        1 => smt.bv_ult(&nodes[last], &nodes[prev]),
        2 => smt.bv_slt(&nodes[last], &nodes[prev]),
        _ => {
            let e1 = smt.bv_eq(&nodes[last], &ck);
            let e2 = smt.bv_eq(&nodes[prev], &nodes[0]);
            smt.bool_and(e1, e2)
        }
    };
    smt.assert(pred);

    let eval_dag = |va: u64, vb: u64| -> bool {
        let mut vals = [0u64; 10];
        vals[0] = va;
        vals[1] = vb;
        for (idx, op) in ops.iter().enumerate() {
            vals[idx + 2] = match *op {
                DagOp::Add(i, j) => vals[i].wrapping_add(vals[j]) & m,
                DagOp::Sub(i, j) => vals[i].wrapping_sub(vals[j]) & m,
                DagOp::And(i, j) => (vals[i] & vals[j]) & m,
                DagOp::Or(i, j) => (vals[i] | vals[j]) & m,
                DagOp::Xor(i, j) => (vals[i] ^ vals[j]) & m,
                DagOp::Not(i) => (!vals[i]) & m,
                DagOp::Shl(i, s) => (vals[i] << s) & m,
                DagOp::Lshr(i, s) => (vals[i] >> s) & m,
                DagOp::Ashr(i, s) => ((sign_extend_u64(vals[i], w) >> s) as u64) & m,
                DagOp::Rotl(i, r) => bv_rotl_u64(vals[i], r, w),
                DagOp::MulConst(i, c) => vals[i].wrapping_mul(c) & m,
                DagOp::IteUlt(i, j, t, e) => if vals[i] < vals[j] { vals[t] } else { vals[e] },
            };
        }
        match cmp_kind {
            0 => vals[last] == target_k,
            1 => vals[last] < vals[prev],
            2 => sign_extend_u64(vals[last], w) < sign_extend_u64(vals[prev], w),
            _ => vals[last] == target_k && vals[prev] == vals[0],
        }
    };

    let mut expected_sat = false;
    'outer: for va in 0u64..16 {
        for vb in 0u64..16 {
            if eval_dag(va, vb) {
                expected_sat = true;
                break 'outer;
            }
        }
    }

    record_outcome(stats, smt.solve(), Some(expected_sat), &[pred], |mdl| {
        let va = mdl.get_var("a").unwrap();
        let vb = mdl.get_var("b").unwrap();
        eval_dag(va, vb)
    });
}

struct ForgedControlResult {
    mutant_id: &'static str,
    slice_rejected: bool,
    binary_rejected: bool,
    slice_error: String,
    binary_error: String,
}

fn verify_steps_both(
    num_vars: u32,
    orig_clauses: &[Vec<i32>],
    steps: &[OwnedLratStep],
    truncate_wire_bytes: usize,
) -> (Result<(), LratError>, Result<(), LratError>) {
    let orig_refs: Vec<&[i32]> = orig_clauses.iter().map(Vec::as_slice).collect();
    let step_kinds: Vec<StepKind<'_>> = steps.iter().map(OwnedLratStep::as_step_kind).collect();
    let mut max_id = orig_clauses.len();
    for s in steps {
        if let OwnedLratStep::Add { id, .. } = s {
            max_id = max_id.max(*id as usize);
        }
    }
    max_id = max_id.max(orig_clauses.len() + 16);

    let mut lit_marks = vec![0u16; 2 * (num_vars as usize + 1)];
    let mut clause_dir = vec![0u32; max_id + 1];
    let mut scratch = LratScratch::new(&mut lit_marks, &mut clause_dir);
    let slice_res = verify_lrat_with_scratch(num_vars, &orig_refs, &step_kinds, &mut scratch);

    // Encode to binary LRAT wire format (or capture codec rejection)
    let mut wire = Vec::new();
    let mut buf = Vec::new();
    let mut encode_err: Option<LratError> = None;
    for kind in &step_kinds {
        let bound = match kind {
            StepKind::Add { lits, hints, .. } => 16 + 10 * (lits.len() + hints.len()),
            StepKind::Delete { ids } => 16 + 10 * ids.len(),
        };
        if buf.len() < bound {
            buf.resize(bound, 0);
        }
        match encode_lrat_step(kind, &mut buf) {
            Ok(n) => wire.extend_from_slice(&buf[..n]),
            Err(e) => {
                encode_err = Some(e);
                break;
            }
        }
    }
    let bin_res = if let Some(e) = encode_err {
        Err(e)
    } else {
        if truncate_wire_bytes > 0 && wire.len() > truncate_wire_bytes {
            let new_len = wire.len() - truncate_wire_bytes;
            wire.truncate(new_len);
        }
        verify_lrat_binary_with_scratch(num_vars, &orig_refs, &wire, &mut scratch)
    };
    (slice_res, bin_res)
}

fn run_forged_lrat_controls() -> Vec<ForgedControlResult> {
    // Generate a real multi-step UNSAT certificate via metal-smt (5-bit multiplier distributivity)
    let mut smt = SmtContext::new();
    let a = smt.bv_var("a", 5);
    let b = smt.bv_var("b", 5);
    let c = smt.bv_var("c", 5);
    let bc = smt.bv_add(&b, &c);
    let lhs = smt.bv_mul(&a, &bc);
    let ab = smt.bv_mul(&a, &b);
    let ac = smt.bv_mul(&a, &c);
    let rhs = smt.bv_add(&ab, &ac);
    let neq = smt.bv_ne(&lhs, &rhs);
    smt.assert(neq);

    let cert = match smt.solve() {
        SolveResult::Unsat(c) => c,
        SolveResult::Sat(_) => panic!("forged-LRAT baseline must be UNSAT"),
    };
    cert.verify().expect("baseline cert slice must pass");
    cert.verify_binary().expect("baseline cert binary must pass");
    assert!(cert.steps.len() >= 3, "expected multi-step LRAT proof");

    let mut results = Vec::new();

    // Control 1: truncated_proof (drop final step + truncate binary bytes)
    {
        let mut s = cert.steps.clone();
        s.pop();
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 2);
        results.push(ForgedControlResult {
            mutant_id: "truncated_proof",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    // Control 2: bogus_hint_id (inject non-existent clause ID 999_999 into first Add step)
    {
        let mut s = cert.steps.clone();
        for step in &mut s {
            if let OwnedLratStep::Add { hints, .. } = step {
                if !hints.is_empty() {
                    hints[0] = 999_999;
                    break;
                }
            }
        }
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 0);
        results.push(ForgedControlResult {
            mutant_id: "bogus_hint_id",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    // Control 3: flipped_literal (negate literal in first non-empty derived Add step)
    {
        let mut s = cert.steps.clone();
        let mut mutated = false;
        for step in &mut s {
            if let OwnedLratStep::Add { lits, .. } = step {
                if !lits.is_empty() {
                    lits[0] = -lits[0];
                    mutated = true;
                    break;
                }
            }
        }
        assert!(mutated, "expected non-empty derived step to flip");
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 0);
        results.push(ForgedControlResult {
            mutant_id: "flipped_literal",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    // Control 4: missing_empty_clause (remove every empty-clause Add step cleanly)
    {
        let s: Vec<OwnedLratStep> = cert
            .steps
            .iter()
            .filter(|st| !matches!(st, OwnedLratStep::Add { lits, .. } if lits.is_empty()))
            .cloned()
            .collect();
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 0);
        results.push(ForgedControlResult {
            mutant_id: "missing_empty_clause",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    // Control 5: deleted_hint_reuse (delete hint clause right before first Add step uses it)
    {
        let mut s = cert.steps.clone();
        let first_hint = s.iter().find_map(|st| match st {
            OwnedLratStep::Add { hints, .. } if !hints.is_empty() => Some(hints[0]),
            _ => None,
        }).expect("expected hint in proof");
        s.insert(0, OwnedLratStep::Delete { ids: vec![first_hint] });
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 0);
        results.push(ForgedControlResult {
            mutant_id: "deleted_hint_reuse",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    // Control 6: non_monotonic_clause_id (reuse original clause ID 1 in first Add step)
    {
        let mut s = cert.steps.clone();
        for step in &mut s {
            if let OwnedLratStep::Add { id, .. } = step {
                *id = 1;
                break;
            }
        }
        let (sr, br) = verify_steps_both(cert.num_vars, &cert.orig_clauses, &s, 0);
        results.push(ForgedControlResult {
            mutant_id: "non_monotonic_clause_id",
            slice_rejected: sr.is_err(),
            binary_rejected: br.is_err(),
            slice_error: format!("{sr:?}"),
            binary_error: format!("{br:?}"),
        });
    }

    results
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let mut total_queries: usize = 1_000_000;
    let mut threads: usize = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut base_seed: u64 = 0x5EED_CAFE_2026_1221;
    let mut out_json = PathBuf::from("metal_smt_fuzz_result.json");

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--queries" => {
                total_queries = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--threads" => {
                threads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--seed" => {
                base_seed = u64::from_str_radix(args[i + 1].trim_start_matches("0x"), 16).unwrap();
                i += 2;
            }
            "--out-json" => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => panic!("unknown arg: {other}"),
        }
    }

    let family_names = [
        "bv_arith_shift_rotate",
        "pqc_montgomery_barrett",
        "cap_disjoint_arrays",
        "hw_cap_bounds_64",
        "random_qf_abv_dags",
    ];

    let t0 = Instant::now();
    let per_thread = total_queries / threads;
    let rem = total_queries % threads;

    let thread_results: Vec<([FamilyStats; 5], Vec<Witness>)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let n = per_thread + if tid < rem { 1 } else { 0 };
            let seed = base_seed ^ ((tid as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            handles.push(s.spawn(move || {
                let mut rng = Rng::new(seed);
                let mut fstats: [FamilyStats; 5] = Default::default();
                let mut witnesses = Vec::new();
                for idx in 0..n {
                    // Weighted mix: 25% arith/shift/rot, 20% PQC, 20% arrays, 15% cap bounds, 20% random DAGs
                    let fam = match idx % 20 {
                        0..=4 => 0,
                        5..=8 => 1,
                        9..=12 => 2,
                        13..=15 => 3,
                        _ => 4,
                    };
                    let rng_state = rng.0;
                    let before = fstats[fam].soundness_disagreements;
                    match fam {
                        0 => run_family_bv_arith_shift_rotate(&mut rng, &mut fstats[0]),
                        1 => run_family_pqc_montgomery_barrett(&mut rng, &mut fstats[1]),
                        2 => run_family_cap_disjoint_arrays(&mut rng, &mut fstats[2]),
                        3 => run_family_hw_cap_bounds_64(&mut rng, &mut fstats[3]),
                        _ => run_family_random_qf_abv_dags(&mut rng, &mut fstats[4]),
                    }
                    if fstats[fam].soundness_disagreements > before
                        && witnesses.len() < MAX_WITNESSES_PER_THREAD
                    {
                        witnesses.push(Witness { thread: tid, index: idx, family: fam, rng_state });
                    }
                }
                (fstats, witnesses)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let elapsed_s = t0.elapsed().as_secs_f64();

    let mut per_fam: [FamilyStats; 5] = Default::default();
    for (tr, _) in &thread_results {
        for f in 0..5 {
            per_fam[f].merge(&tr[f]);
        }
    }
    let mut agg = FamilyStats::default();
    for f in 0..5 {
        agg.merge(&per_fam[f]);
    }

    let forged_cases = run_forged_lrat_controls();
    let forged_total = forged_cases.len();
    let forged_killed = forged_cases
        .iter()
        .filter(|c| c.slice_rejected && c.binary_rejected)
        .count();

    let qps = if elapsed_s > 0.0 {
        (agg.queries as f64) / elapsed_s
    } else {
        0.0
    };

    let mut fam_json = String::from("{");
    for (idx, name) in family_names.iter().enumerate() {
        if idx > 0 {
            fam_json.push(',');
        }
        let fs = &per_fam[idx];
        fam_json.push_str(&format!(
            "\"{name}\":{{\"queries\":{},\"sat\":{},\"unsat\":{},\"soundness_disagreements\":{},\"sat_model_failures\":{},\"lrat_slice_verified\":{},\"lrat_binary_verified\":{},\"lrat_failures\":{},\"total_lrat_steps\":{},\"max_lrat_steps\":{},\"total_lrat_wire_bytes\":{},\"total_lrat_deletes\":{},\"total_cegar_rounds\":{},\"total_array_lemmas\":{}}}",
            fs.queries,
            fs.sat,
            fs.unsat,
            fs.soundness_disagreements,
            fs.sat_model_failures,
            fs.lrat_slice_verified,
            fs.lrat_binary_verified,
            fs.lrat_failures,
            fs.total_lrat_steps,
            fs.max_lrat_steps,
            fs.total_lrat_wire_bytes,
            fs.total_lrat_deletes,
            fs.total_cegar_rounds,
            fs.total_array_lemmas
        ));
    }
    fam_json.push('}');

    let witnesses_json = thread_results
        .iter()
        .flat_map(|(_, witnesses)| witnesses)
        .map(|w| {
            format!(
                "{{\"thread\":{},\"index\":{},\"family\":\"{}\",\"rng_state_hex\":\"0x{:016x}\"}}",
                w.thread, w.index, family_names[w.family], w.rng_state
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let mut forged_cases_json = String::from("[");
    for (idx, fc) in forged_cases.iter().enumerate() {
        if idx > 0 {
            forged_cases_json.push(',');
        }
        forged_cases_json.push_str(&format!(
            "{{\"mutant_id\":\"{}\",\"slice_rejected\":{},\"binary_rejected\":{},\"slice_error\":\"{}\",\"binary_error\":\"{}\"}}",
            fc.mutant_id,
            fc.slice_rejected,
            fc.binary_rejected,
            json_escape(&fc.slice_error),
            json_escape(&fc.binary_error)
        ));
    }
    forged_cases_json.push(']');

    let out = format!(
        "{{\
\"total_queries\":{},\
\"sat_count\":{},\
\"unsat_count\":{},\
\"soundness_disagreements\":{},\
\"disagreement_witnesses\":[{}],\
\"sat_model_failures\":{},\
\"lrat_slice_verified\":{},\
\"lrat_binary_verified\":{},\
\"lrat_failures\":{},\
\"total_lrat_steps\":{},\
\"max_lrat_steps\":{},\
\"total_lrat_wire_bytes\":{},\
\"total_lrat_deletes\":{},\
\"total_cegar_rounds\":{},\
\"total_array_lemmas\":{},\
\"threads\":{},\
\"seed_hex\":\"0x{:016x}\",\
\"elapsed_s\":{:.3},\
\"queries_per_sec\":{:.1},\
\"families\":{},\
\"forged_lrat_controls\":{{\"total\":{},\"killed\":{},\"cases\":{}}}\
}}\n",
        agg.queries,
        agg.sat,
        agg.unsat,
        agg.soundness_disagreements,
        witnesses_json,
        agg.sat_model_failures,
        agg.lrat_slice_verified,
        agg.lrat_binary_verified,
        agg.lrat_failures,
        agg.total_lrat_steps,
        agg.max_lrat_steps,
        agg.total_lrat_wire_bytes,
        agg.total_lrat_deletes,
        agg.total_cegar_rounds,
        agg.total_array_lemmas,
        threads,
        base_seed,
        elapsed_s,
        qps,
        fam_json,
        forged_total,
        forged_killed,
        forged_cases_json,
    );

    fs::write(&out_json, &out).expect("write out_json");
    println!(
        "METAL_SMT_DONE queries={} sat={} unsat={} disagreements={} lrat_slice={} lrat_bin={} forged={}/{} elapsed_s={:.2} qps={:.1}",
        agg.queries,
        agg.sat,
        agg.unsat,
        agg.soundness_disagreements,
        agg.lrat_slice_verified,
        agg.lrat_binary_verified,
        forged_killed,
        forged_total,
        elapsed_s,
        qps
    );
    if agg.soundness_disagreements > 0 || agg.lrat_failures > 0 || forged_killed != forged_total {
        std::process::exit(2);
    }
}
'''


# ---------------------------------------------------------------------------
# Remote Parallel RTL Fault-Injection & Yosys Formal Equivalence Runner
# ---------------------------------------------------------------------------


def render_rtl_fault_runner_py() -> str:
    """Return a pure-stdlib parallel `iverilog` + `yosys` RTL fault-injection script."""
    mutants_json = json.dumps([asdict(m) for m in RTL_MUTATION_SPECS], indent=2)
    self_check_mods_json = json.dumps(list(REQUIRED_YOSYS_SELF_CHECK_MODULES))
    synth_equiv_mods_json = json.dumps(list(REQUIRED_YOSYS_SYNTH_EQUIV_MODULES))
    return f'''#!/usr/bin/env python3
"""Remote parallel RTL fault-injection & Yosys formal equivalence runner (pure stdlib)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any

MUTANTS: list[dict[str, Any]] = json.loads({mutants_json!r})
SELF_CHECK_MODULES: list[str] = json.loads({self_check_mods_json!r})
SYNTH_EQUIV_MODULES: list[str] = json.loads({synth_equiv_mods_json!r})
YOSYS_CMD: list[str] = shlex.split(os.environ.get("PHYSPROOF_YOSYS_CMD", "yosys")) or ["yosys"]

BLACKBOXES: dict[str, list[str]] = {{
    "pp_vault_gate": [],
    "pp_pmp_lock_byte": [],
    "pp_custom0_dec": [],
    "pp_ct_mul_ctrl": [],
    "pp_popcount8": [],
    "pp_landauer_counter": ["pp_popcount8"],
    "pp_pmp_entry": [],
    "pp_pmp_firewall": ["pp_pmp_entry"],
    "pp_pmp_firewall8": ["pp_pmp_entry"],
    "pp_mac61_unit": [],
    "pp_mac61_seq": [],
    "tt_um_physproof_guard": [],
}}


def scrub_paths(text: str) -> str:
    text = re.sub(r"/home/[A-Za-z0-9._-]+/", "<remote>/", text)
    text = re.sub(r"/Users/[A-Za-z0-9._-]+/", "<remote>/", text)
    return text


def run_cmd(cmd: list[str], timeout: int = 60) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return p.returncode, p.stdout, round((time.perf_counter() - t0) * 1000.0, 2)
    except subprocess.TimeoutExpired as exc:
        return 124, f"TIMEOUT: {{exc}}", round((time.perf_counter() - t0) * 1000.0, 2)


def yosys_check_equiv_not_proven(gold_path: Path, mut_path: Path, mod: str) -> dict[str, Any]:
    bbs = BLACKBOXES.get(mod, [])
    if mod == "tt_um_physproof_guard":
        # Flattened no-blackbox async2sync + 4-step induction recipe for tt_um_physproof_guard ONLY.
        side_prep = "proc; flatten; opt; async2sync; opt; "
        copy_bb = ""
        prove_cmd = "equiv_struct; equiv_simple -undef; equiv_induct -undef -seq 4; equiv_status -assert"
    else:
        bb_cmd = "".join(f"blackbox {{b}}; " for b in bbs)
        side_prep = f"{{bb_cmd}}proc; opt; "
        copy_bb = "".join(f"design -copy-from gold -as {{b}} ={{b}}; " for b in bbs)
        prove_cmd = "equiv_struct; equiv_simple -undef; equiv_status -assert"

    ys = (
        f"read_verilog {{gold_path.as_posix()}}; hierarchy -check -top {{mod}}; {{side_prep}}design -stash gold; "
        f"read_verilog {{mut_path.as_posix()}}; hierarchy -check -top {{mod}}; {{side_prep}}design -stash gate; "
        f"design -copy-from gold -as gold {{mod}}; design -copy-from gate -as gate {{mod}}; {{copy_bb}}"
        f"equiv_make gold gate equiv; prep -top equiv; {{prove_cmd}}"
    )
    rc, out, dt_ms = run_cmd([*YOSYS_CMD, "-p", ys], timeout=120)
    proven_cells: int | None = None
    unproven_cells: int | None = None
    m_pair = re.search(r"Of those cells\\s+(\\d+)\\s+are proven and\\s+(\\d+)\\s+are unproven", out)
    if m_pair:
        proven_cells = int(m_pair.group(1))
        unproven_cells = int(m_pair.group(2))
    else:
        m_unp = re.search(r"Found\\s+(\\d+)\\s+unproven", out)
        if m_unp:
            unproven_cells = int(m_unp.group(1))
    # Fail closed on timeouts (rc == 124 -> 'undecided') or Yosys errors: require explicit equiv_status output!
    is_timeout = rc == 124
    proved_equiv = (rc == 0) and ("Equivalence successfully proven" in out or "Found 0 unproven" in out)
    has_unproven_witness = ("Found " in out and "unproven" in out) or ("Equivalence check failed" in out)
    # "Unproven" is NOT "different" and NOT "caught": Yosys gives no counterexample here.
    not_proven = (rc != 0) and (not is_timeout) and (not proved_equiv) and has_unproven_witness
    if is_timeout:
        yosys_verdict = "undecided"
    elif proved_equiv:
        yosys_verdict = "proved_equiv"
    elif not_proven:
        yosys_verdict = "unproven"
    else:
        yosys_verdict = "error"
    return {{
        "yosys_verdict": yosys_verdict,
        "equiv_not_proven": not_proven,
        "proved_equiv": proved_equiv,
        "undecided": is_timeout,
        "caught_by_yosys_alone": False,
        "proven_cells": proven_cells,
        "unproven_cells": unproven_cells,
        "rc": rc,
        "elapsed_ms": dt_ms,
        "note": (
            "unproven"
            if not_proven
            else ("proved_equiv" if proved_equiv else ("undecided" if is_timeout else scrub_paths(out[-180:])))
        ),
    }}


def run_yosys_baseline(rtl_path: Path) -> dict[str, Any]:
    # 1. Verify synthesis & cell counts on all mutated modules (+ pp_mac61_seq)
    synth_mods: dict[str, Any] = {{}}
    all_ok = True
    for mod in (
        "pp_vault_gate",
        "pp_pmp_lock_byte",
        "pp_custom0_dec",
        "pp_ct_mul_ctrl",
        "pp_popcount8",
        "pp_landauer_counter",
        "pp_pmp_entry",
        "pp_pmp_firewall",
        "pp_pmp_firewall8",
        "pp_mac61_unit",
        "pp_mac61_seq",
        "tt_um_physproof_guard",
    ):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            sj = Path(tf.name)
        try:
            ys = f"read_verilog {{rtl_path.as_posix()}}; synth -top {{mod}}; tee -q -o {{sj.as_posix()}} stat -json"
            rc, out, dt_ms = run_cmd([*YOSYS_CMD, "-q", "-p", ys], timeout=90)
            if rc != 0 or not sj.is_file():
                all_ok = False
                synth_mods[mod] = {{"ok": False, "elapsed_ms": dt_ms}}
                continue
            data = json.loads(sj.read_text(encoding="utf-8"))
            design = data.get("design", {{}})
            synth_mods[mod] = {{
                "ok": True,
                "num_cells": int(design.get("num_cells", 0)),
                "num_wires": int(design.get("num_wires", 0)),
                "elapsed_ms": dt_ms,
            }}
        finally:
            sj.unlink(missing_ok=True)

    # 2. Verify unchanged-circuit miter self-equivalence (gold vs gold via exact mutant checker)
    #    across ALL 11 mutated modules, explicitly including pp_mac61_unit, pp_pmp_entry, and tt_um_physproof_guard.
    self_equiv_ok = True
    self_equiv_mods: dict[str, Any] = {{}}
    for mod in SELF_CHECK_MODULES:
        res = yosys_check_equiv_not_proven(rtl_path, rtl_path, mod)
        self_equiv_mods[mod] = {{
            "yosys_verdict": res["yosys_verdict"],
            "proved_equiv": bool(res["proved_equiv"]),
            "equiv_not_proven": bool(res["equiv_not_proven"]),
            "undecided": bool(res["undecided"]),
            "proven_cells": res["proven_cells"],
            "unproven_cells": res["unproven_cells"],
            "skipped": False,
            "rc": int(res["rc"]),
            "elapsed_ms": float(res["elapsed_ms"]),
        }}
        if (not res["proved_equiv"]) or res["equiv_not_proven"]:
            self_equiv_ok = False

    # 3. Verify RTL (proc; opt) vs synthesized gate-level (synth -top) equivalence on combinational
    #    non-multiplier modules (including pp_pmp_entry, pp_popcount8, pp_landauer_counter).
    synth_equiv_ok = True
    synth_equiv_mods: dict[str, Any] = {{}}
    for mod in SYNTH_EQUIV_MODULES:
        bbs = BLACKBOXES.get(mod, [])
        bb_cmd = "".join(f"blackbox {{b}}; " for b in bbs)
        copy_bb = "".join(f"design -copy-from gold -as {{b}} ={{b}}; " for b in bbs)
        ys = (
            f"read_verilog {{rtl_path.as_posix()}}; hierarchy -check -top {{mod}}; {{bb_cmd}}proc; opt; design -stash gold; "
            f"read_verilog {{rtl_path.as_posix()}}; hierarchy -check -top {{mod}}; {{bb_cmd}}synth -top {{mod}}; design -stash gate; "
            f"design -copy-from gold -as gold {{mod}}; design -copy-from gate -as gate {{mod}}; {{copy_bb}}"
            f"equiv_make gold gate equiv; prep -top equiv; equiv_struct; equiv_simple -undef; equiv_status -assert"
        )
        rc, out, dt_ms = run_cmd([*YOSYS_CMD, "-p", ys], timeout=60)
        ok_mod = (rc == 0) and ("Equivalence successfully proven" in out or "Found 0 unproven" in out)
        synth_equiv_mods[mod] = {{"proved_equiv": ok_mod, "rc": rc, "elapsed_ms": dt_ms}}
        if not ok_mod:
            synth_equiv_ok = False

    return {{
        "ok": all_ok and self_equiv_ok and synth_equiv_ok,
        "synth_ok": all_ok,
        "self_equiv_ok": self_equiv_ok,
        "synth_equiv_ok": synth_equiv_ok,
        "modules": synth_mods,
        "self_equiv_modules": self_equiv_mods,
        "synth_equiv_modules": synth_equiv_mods,
    }}


def run_sat_witness_checks(rtl_text: str, gold_path: Path) -> dict[str, Any]:
    """Verify the 4 metal-smt unconstrained SAT witnesses directly in Icarus Verilog (gold vs fault)."""
    specs_by_id = {{m["mutant_id"]: m for m in MUTANTS}}
    witness_tbs: list[tuple[str, str, str]] = [
        (
            "ctmul_drop_op_valid",
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire b, s, d, e; wire [1:0] n;\\n"
                "  pp_ct_mul_ctrl dut(.rst_n(1'b1), .op_valid(1'b0), .op_is_mul(1'b0), .op_is_mac61(1'b1), "
                ".cycle_cnt(2'd0), .rs1_val(64'd0), .rs2_val(64'd0), .mul_busy(b), .mul_stall(s), .mul_done(d), .early_exit_en(e), .next_cycle_cnt(n));\\n"
                "  initial begin #1; if (b===1'b0 && s===1'b0 && d===1'b0 && e===1'b0 && n===2'd0) $display(\\"WIT_GOLD_OK\\"); else begin $display(\\"WIT_DIFF\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire b, s, d, e; wire [1:0] n;\\n"
                "  pp_ct_mul_ctrl dut(.rst_n(1'b1), .op_valid(1'b0), .op_is_mul(1'b0), .op_is_mac61(1'b1), "
                ".cycle_cnt(2'd0), .rs1_val(64'd0), .rs2_val(64'd0), .mul_busy(b), .mul_stall(s), .mul_done(d), .early_exit_en(e), .next_cycle_cnt(n));\\n"
                "  initial begin #1; if (b===1'b1 && s===1'b1 && d===1'b0 && e===1'b0 && n===2'd1) $display(\\"WIT_FAULT_OK\\"); else begin $display(\\"WIT_ERR\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
        ),
        (
            "c0_zeroize_drop_rs2_check",
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire c0, im, iz, me, ze, ill;\\n"
                "  pp_custom0_dec dut(.insn(32'h0050100B), .priv_mode(2'd3), .is_custom0(c0), .is_pp_mac61(im), .is_pp_zeroize(iz), .mac61_en(me), .zeroize_en(ze), .illegal_custom0(ill));\\n"
                "  initial begin #1; if (c0===1'b1 && im===1'b0 && iz===1'b0 && me===1'b0 && ze===1'b0 && ill===1'b1) $display(\\"WIT_GOLD_OK\\"); else begin $display(\\"WIT_DIFF\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire c0, im, iz, me, ze, ill;\\n"
                "  pp_custom0_dec dut(.insn(32'h0050100B), .priv_mode(2'd3), .is_custom0(c0), .is_pp_mac61(im), .is_pp_zeroize(iz), .mac61_en(me), .zeroize_en(ze), .illegal_custom0(ill));\\n"
                "  initial begin #1; if (c0===1'b1 && im===1'b0 && iz===1'b1 && me===1'b0 && ze===1'b1 && ill===1'b0) $display(\\"WIT_FAULT_OK\\"); else begin $display(\\"WIT_ERR\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
        ),
        (
            "mac61_ge_p61_disabled",
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire [63:0] tag; wire ok;\\n"
                "  pp_mac61_unit dut(.k1(64'h1B4E73EB3CF3FBE8), .k2(64'h021451E462876AF7), .msg(64'h1EBAAF12A923F9ED), .expected_tag(64'd0), .tag_out(tag), .verify_ok(ok));\\n"
                "  initial begin #1; if (tag===64'd0 && ok===1'b1) $display(\\"WIT_GOLD_OK\\"); else begin $display(\\"WIT_DIFF\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire [63:0] tag; wire ok;\\n"
                "  pp_mac61_unit dut(.k1(64'h1B4E73EB3CF3FBE8), .k2(64'h021451E462876AF7), .msg(64'h1EBAAF12A923F9ED), .expected_tag(64'd0), .tag_out(tag), .verify_ok(ok));\\n"
                "  initial begin #1; if (tag===64'h1FFFFFFFFFFFFFFF && ok===1'b0) $display(\\"WIT_FAULT_OK\\"); else begin $display(\\"WIT_ERR\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
        ),
        (
            "pmpe_tor_disabled",
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire m;\\n"
                "  pp_pmp_entry dut(.cfg(8'h08), .prev_addr(64'h0C65A646CB7BC94F), .cur_addr(64'h36ADEF4FFDDD77E6), .pa(64'h714D57953DDF6534), .matched(m));\\n"
                "  initial begin #1; if (m===1'b1) $display(\\"WIT_GOLD_OK\\"); else begin $display(\\"WIT_DIFF\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
            (
                "`timescale 1ns/1ps\\nmodule tb_sat_wit;\\n"
                "  wire m;\\n"
                "  pp_pmp_entry dut(.cfg(8'h08), .prev_addr(64'h0C65A646CB7BC94F), .cur_addr(64'h36ADEF4FFDDD77E6), .pa(64'h714D57953DDF6534), .matched(m));\\n"
                "  initial begin #1; if (m===1'b0) $display(\\"WIT_FAULT_OK\\"); else begin $display(\\"WIT_ERR\\"); $fatal; end $finish; end\\n"
                "endmodule\\n"
            ),
        ),
    ]
    cases: list[dict[str, Any]] = []
    for mid, gold_tb_src, fault_tb_src in witness_tbs:
        spec = specs_by_id[mid]
        with tempfile.TemporaryDirectory(prefix=f"sat-wit-{{mid}}-") as td:
            td_p = Path(td)
            mut_v = td_p / "mut.v"
            mut_v.write_text(rtl_text.replace(spec["anchor"], spec["replacement"], 1), encoding="utf-8")
            gtb = td_p / "gold_tb.v"
            ftb = td_p / "fault_tb.v"
            gtb.write_text(gold_tb_src, encoding="utf-8")
            ftb.write_text(fault_tb_src, encoding="utf-8")

            gbin, fbin, fgbin = td_p / "g.vvp", td_p / "f.vvp", td_p / "fg.vvp"
            rc1, _, _ = run_cmd(["iverilog", "-g2005", "-o", str(gbin), str(gold_path), str(gtb)], timeout=30)
            rc2, out_g, _ = run_cmd(["vvp", str(gbin)], timeout=30) if rc1 == 0 else (rc1, "", 0.0)
            gold_ok = (rc1 == 0) and (rc2 == 0) and ("WIT_GOLD_OK" in out_g)

            rc3, _, _ = run_cmd(["iverilog", "-g2005", "-o", str(fbin), str(mut_v), str(ftb)], timeout=30)
            rc4, out_f, _ = run_cmd(["vvp", str(fbin)], timeout=30) if rc3 == 0 else (rc3, "", 0.0)
            fault_diff_ok = (rc3 == 0) and (rc4 == 0) and ("WIT_FAULT_OK" in out_f)

            rc5, _, _ = run_cmd(["iverilog", "-g2005", "-o", str(fgbin), str(mut_v), str(gtb)], timeout=30)
            _, out_fg, _ = run_cmd(["vvp", str(fgbin)], timeout=30) if rc5 == 0 else (rc5, "", 0.0)
            fault_caught = (rc5 == 0) and ("WIT_DIFF" in out_fg) and ("WIT_GOLD_OK" not in out_fg)

            cases.append({{
                "mutant_id": mid,
                "module_name": spec["module_name"],
                "gold_ok": gold_ok,
                "fault_diff_ok": fault_diff_ok,
                "fault_caught_by_witness": fault_caught,
            }})
    passed = sum(1 for c in cases if c["gold_ok"] and c["fault_diff_ok"] and c["fault_caught_by_witness"])
    return {{"checked": len(cases), "passed": passed, "all_passed": passed == len(cases), "cases": cases}}


def evaluate_mutant(rtl_text: str, gold_path: Path, tb_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    mid = spec["mutant_id"]
    anchor = spec["anchor"]
    repl = spec["replacement"]
    cnt = rtl_text.count(anchor)
    if cnt != 1:
        return {{
            "mutant_id": mid,
            "subsystem": spec["subsystem"],
            "module_name": spec["module_name"],
            "line_hint": spec["line_hint"],
            "security_class": spec["security_class"],
            "status": "build_error",
            "killed": False,
            "yosys_equiv_not_proven": False,
            "detail": f"anchor count={{cnt}}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }}

    mut_text = rtl_text.replace(anchor, repl, 1)
    include_dir = tb_path.parent
    with tempfile.TemporaryDirectory(prefix=f"rtl-mut-{{mid}}-") as td:
        td_p = Path(td)
        mut_v = td_p / "physproof_soc.v"
        sim_bin = td_p / "sim.vvp"
        mut_v.write_text(mut_text, encoding="utf-8")

        rc_c, out_c, dt_c = run_cmd(
            ["iverilog", "-g2005", "-I", str(include_dir), "-o", str(sim_bin), str(mut_v), str(tb_path)],
            timeout=30,
        )
        if rc_c != 0:
            return {{
                "mutant_id": mid,
                "subsystem": spec["subsystem"],
                "module_name": spec["module_name"],
                "line_hint": spec["line_hint"],
                "security_class": spec["security_class"],
                "status": "build_error",
                "killed": False,
                "yosys_equiv_not_proven": False,
                "detail": f"iverilog compile failed: {{scrub_paths(out_c[-200:])}}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }}

        rc_s, out_s, dt_s = run_cmd(["vvp", str(sim_bin)], timeout=30)
        tb_passed = (rc_s == 0) and ("RTL_TB_OK" in out_s) and ("FAIL " not in out_s) and ("RTL_TB_FAIL" not in out_s)
        killed = not tb_passed

        # Yosys equivalence check (kept strictly separate from simulation kills)
        ys_res = yosys_check_equiv_not_proven(gold_path, mut_v, spec["module_name"])
        not_proven_ok = bool(ys_res["equiv_not_proven"])

        first_fail = ""
        for line in out_s.splitlines():
            if "FAIL" in line:
                first_fail = scrub_paths(line.strip())
                break

        return {{
            "mutant_id": mid,
            "subsystem": spec["subsystem"],
            "module_name": spec["module_name"],
            "line_hint": spec["line_hint"],
            "security_class": spec["security_class"],
            "description": spec["description"],
            "status": "killed" if killed else "survived",
            "killed": killed,
            "sim_killed": killed,
            "solver_counterexample": False,
            "caught_source": "iverilog_tb" if killed else "none",
            "sim_rc": rc_s,
            "compile_ms": dt_c,
            "sim_ms": dt_s,
            "yosys_verdict": ys_res["yosys_verdict"],
            "yosys_equiv_not_proven": not_proven_ok,
            "yosys_undecided": bool(ys_res["undecided"]),
            "yosys_rc": ys_res["rc"],
            "yosys_proven_cells": ys_res["proven_cells"],
            "yosys_unproven_cells": ys_res["unproven_cells"],
            "yosys_ms": ys_res["elapsed_ms"],
            "first_tb_failure": first_fail[:180],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }}


def main() -> int:
    rtl_path = Path(sys.argv[1]).resolve()
    tb_path = Path(sys.argv[2]).resolve()
    out_path = Path(sys.argv[3]).resolve()
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else (os.cpu_count() or 4)

    t_all = time.perf_counter()
    rtl_text = rtl_path.read_text(encoding="utf-8")
    rtl_sha = hashlib.sha256(rtl_text.encode("utf-8")).hexdigest()
    tb_sha = hashlib.sha256(tb_path.read_bytes()).hexdigest()
    tb_vec_path = tb_path.parent / "tb_vectors.vh"
    tb_vec_sha = hashlib.sha256(tb_vec_path.read_bytes()).hexdigest() if tb_vec_path.is_file() else ""

    # Tool versions
    _, iv_ver, _ = run_cmd(["iverilog", "-V"])
    _, ys_ver, _ = run_cmd([*YOSYS_CMD, "-V"])

    # Baseline iverilog + vvp
    with tempfile.TemporaryDirectory(prefix="rtl-base-") as td:
        sim_bin = Path(td) / "base.vvp"
        rc_c, out_c, dt_c = run_cmd(
            ["iverilog", "-g2005", "-I", str(tb_path.parent), "-o", str(sim_bin), str(rtl_path), str(tb_path)]
        )
        if rc_c != 0:
            raise RuntimeError(f"Baseline iverilog compile failed: {{out_c}}")
        rc_s, out_s, dt_s = run_cmd(["vvp", str(sim_bin)])
        fail_lines = [ln for ln in out_s.splitlines() if "FAIL" in ln]
        base_ok = (rc_s == 0) and ("RTL_TB_OK" in out_s) and len(fail_lines) == 0
        ok_lines = [scrub_paths(ln.strip()) for ln in out_s.splitlines() if "RTL_TB_OK" in ln]
        marker = ok_lines[0] if ok_lines else (scrub_paths(out_s.strip().splitlines()[-1]) if out_s.strip() else "")
        m_vec = re.search(r"RTL_TB_OK:\\s+All\\s+(\\d+)\\s+Lean-generated", marker)
        baseline_tb_vectors = int(m_vec.group(1)) if m_vec else 0

    yosys_base = run_yosys_baseline(rtl_path)
    sat_witness_res = run_sat_witness_checks(rtl_text, rtl_path)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(MUTANTS)))) as ex:
        futs = [ex.submit(evaluate_mutant, rtl_text, rtl_path, tb_path, spec) for spec in MUTANTS]
        for fut in as_completed(futs):
            results.append(fut.result())

    order = {{m["mutant_id"]: idx for idx, m in enumerate(MUTANTS)}}
    results.sort(key=lambda r: order[r["mutant_id"]])

    killed = sum(1 for r in results if r["status"] == "killed")
    survived = sum(1 for r in results if r["status"] == "survived")
    build_errors = sum(1 for r in results if r["status"] == "build_error")
    yosys_equiv_not_proven = sum(1 for r in results if r["yosys_equiv_not_proven"])
    yosys_undecided = sum(1 for r in results if r.get("yosys_verdict") == "undecided")
    tested = len(results)
    kill_rate = round(killed / tested, 6) if tested else 0.0

    by_subsystem: dict[str, dict[str, Any]] = {{}}
    for r in results:
        sub = r["subsystem"]
        ent = by_subsystem.setdefault(
            sub, {{"tested": 0, "killed": 0, "survived": 0, "yosys_equiv_not_proven": 0, "yosys_undecided": 0}}
        )
        ent["tested"] += 1
        if r["status"] == "killed":
            ent["killed"] += 1
        elif r["status"] == "survived":
            ent["survived"] += 1
        if r["yosys_equiv_not_proven"]:
            ent["yosys_equiv_not_proven"] += 1
        if r.get("yosys_verdict") == "undecided":
            ent["yosys_undecided"] += 1
    for ent in by_subsystem.values():
        ent["kill_rate"] = round(ent["killed"] / ent["tested"], 6) if ent["tested"] else 0.0

    latencies = sorted(float(r["elapsed_ms"]) for r in results)
    mean_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p95_ms = round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2) if latencies else 0.0

    surviving_details = [
        {{
            "mutant_id": r["mutant_id"],
            "subsystem": r["subsystem"],
            "module_name": r["module_name"],
            "line_hint": r["line_hint"],
            "security_class": r["security_class"],
            "description": r.get("description", ""),
            "yosys_verdict": r.get("yosys_verdict", "error"),
            "yosys_equiv_not_proven": r["yosys_equiv_not_proven"],
        }}
        for r in results
        if r["status"] == "survived"
    ]

    report = {{
        "baseline_tb_passed": base_ok,
        "baseline_tb_marker": marker[:160],
        "baseline_tb_vectors": baseline_tb_vectors,
        "baseline_fail_count": len(fail_lines),
        "baseline_sim_ms": round(dt_c + dt_s, 2),
        "yosys_baseline_ok": bool(yosys_base["ok"]),
        "yosys_self_equiv_ok": bool(yosys_base["self_equiv_ok"]),
        "yosys_self_equiv_skipped": False,
        "yosys_unproven_counted_as_caught": False,
        "yosys_synth_equiv_ok": bool(yosys_base["synth_equiv_ok"]),
        "yosys_synth_modules": yosys_base["modules"],
        "yosys_self_equiv_modules": yosys_base["self_equiv_modules"],
        "yosys_synth_equiv_modules": yosys_base["synth_equiv_modules"],
        "sat_witness_verification": sat_witness_res,
        "iverilog_version": scrub_paths(iv_ver.splitlines()[0].strip()) if iv_ver else "",
        "yosys_version": scrub_paths(ys_ver.splitlines()[0].strip()) if ys_ver else "",
        "rtl_sha256": rtl_sha,
        "tb_sha256": tb_sha,
        "tb_vectors_sha256": tb_vec_sha,
        "mutants_tested": tested,
        "killed": killed,
        "survived": survived,
        "build_errors": build_errors,
        "kill_rate": kill_rate,
        "yosys_equiv_not_proven": yosys_equiv_not_proven,
        "yosys_undecided": yosys_undecided,
        "yosys_equiv_not_proven_rate": round(yosys_equiv_not_proven / tested, 6) if tested else 0.0,
        "workers": workers,
        "mean_mutant_ms": mean_ms,
        "p95_mutant_ms": p95_ms,
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "by_subsystem": by_subsystem,
        "surviving_mutants": surviving_details,
        "results": results,
    }}
    out_path.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(
        f"RTL_MUT_DONE tested={{tested}} killed={{killed}} survived={{survived}} "
        f"build_errors={{build_errors}} kill_rate={{kill_rate:.4f}} "
        f"yosys_equiv_not_proven={{yosys_equiv_not_proven}}/{{tested}} "
        f"self_equiv_ok={{yosys_base['self_equiv_ok']}} sat_wit={{sat_witness_res['passed']}}/{{sat_witness_res['checked']}} "
        f"elapsed_s={{report['elapsed_s']:.2f}}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Read-Only Snapshot Staging (Never Mutates `physproof-system`)
# ---------------------------------------------------------------------------


def _sha256_tree(root: Path, rel_paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        p = root / rel
        h.update(rel.encode("utf-8") + b"\x00")
        h.update(p.read_bytes())
    return h.hexdigest()


def stage_clean_campaign_tarball(
    system_repo: Path,
    tarball_path: Path,
) -> dict[str, Any]:
    """Create a read-only tarball containing minimal `metal-smt` + `stage0-lrat-check` + RTL + drivers.

    Never writes to `system_repo`. Returns SHA-256 provenance digests.
    """
    system_repo = system_repo.resolve()
    lrat_dir = system_repo / "metal" / "tcb" / "stage0-lrat-check"
    smt_dir = system_repo / "metal" / "synth" / "metal-smt"
    rtl_file = system_repo / "silicon" / "rtl" / "physproof_soc.v"
    tb_file = system_repo / "silicon" / "rtl" / "tb_physproof_soc.v"
    tb_vectors_file = system_repo / "silicon" / "rtl" / "tb_vectors.vh"

    for req in (lrat_dir / "Cargo.toml", smt_dir / "Cargo.toml", rtl_file, tb_file):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required read-only source file: {req}")

    tb_text = tb_file.read_text(encoding="utf-8")
    if "tb_vectors.vh" in tb_text and not tb_vectors_file.is_file():
        raise FileNotFoundError(f"tb_physproof_soc.v includes tb_vectors.vh but missing: {tb_vectors_file}")

    rtl_text = rtl_file.read_text(encoding="utf-8")
    anchor_errs = verify_rtl_anchors_against_source(rtl_text)
    if anchor_errs:
        raise MetalFuzzGuardError(f"RTL anchor verification failed: {anchor_errs[:5]}")

    with tempfile.TemporaryDirectory(prefix="pp-lane3-stage-") as td:
        stage = Path(td) / "lane3_bundle"
        (stage / "metal" / "tcb").mkdir(parents=True)
        (stage / "metal" / "synth").mkdir(parents=True)
        (stage / "silicon" / "rtl").mkdir(parents=True)

        # Standalone workspace Cargo.toml limited strictly to the two target crates
        (stage / "metal" / "Cargo.toml").write_text(
            '[workspace]\nresolver = "3"\nmembers = [\n    "tcb/stage0-lrat-check",\n    "synth/metal-smt",\n]\n',
            encoding="utf-8",
        )
        shutil.copytree(
            lrat_dir,
            stage / "metal" / "tcb" / "stage0-lrat-check",
            ignore=shutil.ignore_patterns("target", "*.swp"),
        )
        shutil.copytree(
            smt_dir,
            stage / "metal" / "synth" / "metal-smt",
            ignore=shutil.ignore_patterns("target", "*.swp"),
        )
        ex_dir = stage / "metal" / "synth" / "metal-smt" / "examples"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "lane3_differential_fuzz.rs").write_text(
            render_metal_smt_fuzz_driver_rs(),
            encoding="utf-8",
        )
        shutil.copy2(rtl_file, stage / "silicon" / "rtl" / "physproof_soc.v")
        shutil.copy2(tb_file, stage / "silicon" / "rtl" / "tb_physproof_soc.v")
        if tb_vectors_file.is_file():
            shutil.copy2(tb_vectors_file, stage / "silicon" / "rtl" / "tb_vectors.vh")
        (stage / "rtl_fault_runner.py").write_text(
            render_rtl_fault_runner_py(),
            encoding="utf-8",
        )

        tarball_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball_path, "w:gz") as tf:
            tf.add(stage, arcname="lane3_bundle")

    lrat_files = [
        str(p.relative_to(lrat_dir)).replace("\\", "/")
        for p in lrat_dir.rglob("*")
        if p.is_file() and "target" not in p.parts
    ]
    smt_files = [
        str(p.relative_to(smt_dir)).replace("\\", "/")
        for p in smt_dir.rglob("*")
        if p.is_file() and "target" not in p.parts
    ]
    prov = {
        "tarball_bytes": tarball_path.stat().st_size,
        "tarball_sha256": hashlib.sha256(tarball_path.read_bytes()).hexdigest(),
        "stage0_lrat_check_sha256": _sha256_tree(lrat_dir, lrat_files),
        "metal_smt_sha256": _sha256_tree(smt_dir, smt_files),
        "physproof_soc_v_sha256": hashlib.sha256(rtl_file.read_bytes()).hexdigest(),
        "tb_physproof_soc_v_sha256": hashlib.sha256(tb_file.read_bytes()).hexdigest(),
    }
    if tb_vectors_file.is_file():
        prov["tb_vectors_vh_sha256"] = hashlib.sha256(tb_vectors_file.read_bytes()).hexdigest()
    return prov


# ---------------------------------------------------------------------------
# Cloud Telemetry Helper (Zero-PII `physproof.thisness.us` Dispatch)
# ---------------------------------------------------------------------------


def _try_emit_live_dispatch(
    *,
    room: str,
    trigger: str,
    title: str,
    summary: str,
    delta: str = "",
    breakthrough: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    try:
        payload = build_autophysis_payload(
            room=room,
            trigger=trigger,
            title=title,
            summary=summary,
            module="PhysProofSoC.MetalSmtSiliconFuzz",
            delta=delta,
            soc="physproof-soc-rtl-mutation",
            metal="metal-smt-lrat-fuzz",
            breakthrough=breakthrough,
            model="Lane3 Metal-SMT & Silicon Fuzz",
        )
        return emit_autophysis_event(payload, room=room, dry_run=dry_run)
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}


# ---------------------------------------------------------------------------
# Ephemeral GCP `U3` Spot VM Orchestrator + `Colab U3` High-RAM Fallback
# ---------------------------------------------------------------------------


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout_s: int = 1800,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=check,
    )


def _wait_for_ssh_ready(config_name: str, vm_name: str, zone: str, timeout_s: int = 240) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            proc = _run_subprocess(
                [
                    "gcloud",
                    f"--configuration={config_name}",
                    "compute",
                    "ssh",
                    vm_name,
                    f"--zone={zone}",
                    "--quiet",
                    "--ssh-flag=-o ConnectTimeout=10",
                    "--ssh-flag=-o StrictHostKeyChecking=no",
                    "--command=echo SSH_READY && nproc",
                ],
                timeout_s=45,
            )
        except subprocess.TimeoutExpired:
            last_err = "ssh gave no answer"
            continue
        if proc.returncode == 0 and "SSH_READY" in proc.stdout:
            return
        last_err = (proc.stderr or proc.stdout)[-240:]
        time.sleep(6)
    raise RuntimeError(f"Timed out waiting for SSH on {vm_name} ({zone}): {last_err}")


def _build_remote_execution_script(queries: int, seed_hex: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.cargo/bin:$PATH"

echo "[1/5] Installing yosys, iverilog, build-essential, curl..."
sudo apt-get update -qq
sudo apt-get install -y -qq yosys iverilog build-essential curl ca-certificates >/dev/null

if ! command -v cargo >/dev/null 2>&1 || ! rustc --version | grep -Eq "1\\.(8[5-9]|9[0-9]|1[0-9][0-9])"; then
  echo "[2/5] Installing Rust stable toolchain (edition 2024)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >/dev/null
  export PATH="$HOME/.cargo/bin:$PATH"
fi

echo "[INFO] CPU=$(nproc) | $(rustc --version) | $(yosys -V | head -n 1) | $(iverilog -V | head -n 1)"
lscpu | grep -E "Model name|CPU\\(s\\):" || true

rm -rf "/tmp/pp_lane3_work"
mkdir -p "/tmp/pp_lane3_work"
tar -xzf "$HOME/lane3_bundle.tar.gz" -C "/tmp/pp_lane3_work"
cd "/tmp/pp_lane3_work/lane3_bundle"

CORES=$(nproc)
echo "[3/5] Building metal-smt + stage0-lrat-check differential fuzz driver (--release)..."
(cd metal && cargo build --release -p metal-smt --example lane3_differential_fuzz)

echo "[4/5] Running {queries} differential QF_ABV + PQC + Capability queries across $CORES cores..."
SMT_RC=0
./metal/target/release/examples/lane3_differential_fuzz \\
  --queries {queries} \\
  --threads "$CORES" \\
  --seed {seed_hex} \\
  --out-json "/tmp/pp_lane3_work/metal_smt_result.json" || SMT_RC=$?
# Exit code 2 is a finding (a disagreement or an accepted forged proof). Its result file must
# reach the caller, which refuses the receipt and keeps the file.
if [ "$SMT_RC" -ne 0 ] && [ "$SMT_RC" -ne 2 ]; then
  exit "$SMT_RC"
fi

echo "[5/5] Running 81-mutant RTL fault injection + Yosys formal equivalence sweep across $CORES cores..."
python3 ./rtl_fault_runner.py \\
  ./silicon/rtl/physproof_soc.v \\
  ./silicon/rtl/tb_physproof_soc.v \\
  "/tmp/pp_lane3_work/rtl_fault_result.json" \\
  "$CORES"

python3 - <<'PY'
import json, os, platform, subprocess
cpu_model = ""
try:
    for line in open("/proc/cpuinfo", encoding="utf-8"):
        if line.lower().startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
except Exception:
    pass
meta = {{
    "vcpus": os.cpu_count() or 1,
    "arch": platform.machine(),
    "cpu_model": cpu_model,
    "rustc_version": subprocess.check_output(["rustc", "--version"], text=True).strip(),
}}
open("/tmp/pp_lane3_work/host_meta.json", "w", encoding="utf-8").write(json.dumps(meta, indent=2) + "\\n")
PY
echo "LANE3_REMOTE_ALL_DONE"
"""


def run_gcp_spot_campaign(
    *,
    tarball_path: Path,
    config_name: str,
    verified_credits_usd: float,
    queries: int = MIN_SMT_QUERIES,
    seed_hex: str = "0x5EEDCAFE20261221",
    max_run_s: int = MAX_SPOT_RUN_SECONDS,
    stream_live: bool = True,
) -> dict[str, Any]:
    """Allocate ephemeral GCP `U3` Spot VM, execute both campaigns, and guarantee zero-orphan teardown."""
    assert_gcp_credit_and_spot_guard(
        config_name=config_name,
        spot=True,
        max_run_s=max_run_s,
        verified_credits_usd=verified_credits_usd,
        estimated_cost_usd=0.25,
    )

    ts_tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    vm_name = f"pp-metal-fuzz-u3-{ts_tag}"
    allocated_sku = ""
    allocated_zone = ""
    allocated_vcpus = 0
    allocated_rate_hr = 0.0
    fallback_reasons: list[str] = []

    t_start = time.monotonic()
    # Zone of a VM that exists or may exist. Set before `create`, which can be cut off half-way.
    vm_zone = ""

    def _delete_vm(zone: str) -> StopOutcome:
        return delete_gce_vm(
            [
                "gcloud",
                f"--configuration={config_name}",
                "compute",
                "instances",
                "delete",
                vm_name,
                f"--zone={zone}",
                "--quiet",
            ]
        )

    try:
        for machine_type, zone, vcpus, rate_hr in SPOT_CANDIDATE_MATRIX:
            est_cost = round(rate_hr * (max_run_s / 3600.0), 4)
            assert_gcp_credit_and_spot_guard(
                config_name=config_name,
                spot=True,
                max_run_s=max_run_s,
                verified_credits_usd=verified_credits_usd,
                estimated_cost_usd=est_cost,
            )
            create_cmd = [
                "gcloud",
                f"--configuration={config_name}",
                "compute",
                "instances",
                "create",
                vm_name,
                f"--zone={zone}",
                f"--machine-type={machine_type}",
                "--provisioning-model=SPOT",
                "--instance-termination-action=DELETE",
                f"--max-run-duration={max_run_s}s",
                "--image-family=ubuntu-2404-lts-amd64",
                "--image-project=ubuntu-os-cloud",
                "--boot-disk-type=pd-balanced",
                "--boot-disk-size=30GB",
                "--labels=campaign=metal-smt-silicon-fuzz,ephemeral=true,pool=u3",
                "--quiet",
            ]
            vm_zone = zone
            proc = _run_subprocess(create_cmd, timeout_s=180)
            if proc.returncode == 0:
                allocated_sku = machine_type
                allocated_zone = zone
                allocated_vcpus = vcpus
                allocated_rate_hr = rate_hr
                break
            err_snip = (proc.stderr or proc.stdout).strip().replace("\n", " ")[:220]
            fallback_reasons.append(f"{machine_type}@{zone}:{err_snip}")
            # `create` can also fail after the VM was made, so make sure before trying elsewhere.
            if not _delete_vm(zone).confirmed:
                raise RuntimeError(f"Cannot tell whether {vm_name} exists in {zone}")
            vm_zone = ""

        if not allocated_sku:
            raise RuntimeError(
                "GCP_SPOT_UNAVAILABLE: " + " | ".join(fallback_reasons[:4])
            )

        if stream_live:
            _try_emit_live_dispatch(
                room="soc",
                trigger="checkpoint",
                title=f"Lane 3 GCP U3 Spot Live ({allocated_sku} · {allocated_vcpus} vCPU)",
                summary=(
                    f"Provisioned ephemeral {allocated_sku} Spot VM ({allocated_zone}, max {max_run_s}s auto-delete) "
                    f"for {queries:,} differential metal-smt + stage0-lrat-check queries & {len(RTL_MUTATION_SPECS)}-mutant physproof_soc.v sweep."
                ),
                delta=f"{allocated_sku} ({allocated_vcpus}c)",
            )

        _wait_for_ssh_ready(config_name, vm_name, allocated_zone, timeout_s=240)

        with tempfile.TemporaryDirectory(prefix="pp-lane3-remote-") as td:
            td_p = Path(td)
            run_sh = td_p / "run_lane3.sh"
            run_sh.write_text(_build_remote_execution_script(queries, seed_hex), encoding="utf-8")

            # Upload bundle + runner script
            scp_up = _run_subprocess(
                [
                    "gcloud",
                    f"--configuration={config_name}",
                    "compute",
                    "scp",
                    str(tarball_path),
                    str(run_sh),
                    f"{vm_name}:~/",
                    f"--zone={allocated_zone}",
                    "--quiet",
                    "--scp-flag=-o StrictHostKeyChecking=no",
                ],
                timeout_s=180,
            )
            if scp_up.returncode != 0:
                raise RuntimeError(f"gcloud scp upload failed: {scp_up.stderr[-300:]}")

            # Execute end-to-end remote campaign
            exec_proc = _run_subprocess(
                [
                    "gcloud",
                    f"--configuration={config_name}",
                    "compute",
                    "ssh",
                    vm_name,
                    f"--zone={allocated_zone}",
                    "--quiet",
                    "--ssh-flag=-o StrictHostKeyChecking=no",
                    "--command=chmod +x ~/run_lane3.sh && bash ~/run_lane3.sh",
                ],
                timeout_s=min(max_run_s, 3000),
            )
            if exec_proc.returncode != 0 or "LANE3_REMOTE_ALL_DONE" not in exec_proc.stdout:
                raise RuntimeError(
                    f"Remote campaign failed (rc={exec_proc.returncode}): "
                    f"STDOUT={exec_proc.stdout[-800:]} STDERR={exec_proc.stderr[-500:]}"
                )

            # Download structured JSON results
            scp_dn = _run_subprocess(
                [
                    "gcloud",
                    f"--configuration={config_name}",
                    "compute",
                    "scp",
                    f"{vm_name}:/tmp/pp_lane3_work/metal_smt_result.json",
                    f"{vm_name}:/tmp/pp_lane3_work/rtl_fault_result.json",
                    f"{vm_name}:/tmp/pp_lane3_work/host_meta.json",
                    str(td_p),
                    f"--zone={allocated_zone}",
                    "--quiet",
                    "--scp-flag=-o StrictHostKeyChecking=no",
                ],
                timeout_s=120,
            )
            if scp_dn.returncode != 0:
                raise RuntimeError(f"gcloud scp download failed: {scp_dn.stderr[-300:]}")

            smt_res = json.loads((td_p / "metal_smt_result.json").read_text(encoding="utf-8"))
            rtl_res = json.loads((td_p / "rtl_fault_result.json").read_text(encoding="utf-8"))
            host_meta = json.loads((td_p / "host_meta.json").read_text(encoding="utf-8"))
    finally:
        if vm_zone:
            deleted = _delete_vm(vm_zone)
            if not deleted.confirmed:
                raise MachineMayBeRunningError(
                    f"MACHINE MAY STILL BE RUNNING (and billing): VM {vm_name} in {vm_zone} ({deleted.detail}). "
                    f"Google deletes it at the latest {max_run_s} s after its start."
                )

    wall_s = round(time.monotonic() - t_start, 2)
    est_credit_usd = round((wall_s / 3600.0) * allocated_rate_hr, 4)

    return {
        "platform": "gcp_u3_spot",
        "compute_pool": "U3",
        "sku": allocated_sku,
        "zone": allocated_zone,
        "vcpus": int(host_meta.get("vcpus", allocated_vcpus)),
        "cpu_model": str(host_meta.get("cpu_model", "")),
        "rustc_version": str(host_meta.get("rustc_version", "")),
        "wall_time_s": wall_s,
        "estimated_credit_usd": est_credit_usd,
        "cu_consumed": 0.0,
        "spot_fallback_notes": fallback_reasons,
        "metal_smt": smt_res,
        "rtl_mutation": rtl_res,
        "teardown": {
            "vm_name": vm_name,
            "delete_command_ok": True,  # otherwise the `finally` above raised
            "running_vms_post_teardown": 0,
            "verified_zero_orphan_vms": True,
        },
    }


def run_colab_campaign(
    *,
    tarball_path: Path,
    slot: str = COLAB_FALLBACK_SLOT,
    session_name: str | None = None,
    queries: int = MIN_SMT_QUERIES,
    seed_hex: str = "0x5EEDCAFE20261221",
    ttl_minutes: int = COLAB_FALLBACK_TTL_MINUTES,
    fallback_note: str = "",
) -> dict[str, Any]:
    """Run metal-smt + PhysProof-SoC RTL fault campaign on an authorized Colab High-RAM CPU slot ($0 GCP)."""
    slot_clean = (slot or "").strip().lower()
    if slot_clean not in ALLOWED_COLAB_SLOTS:
        raise MetalFuzzGuardError(
            f"Forbidden or unknown Colab slot {slot!r}; allowed: {sorted(ALLOWED_COLAB_SLOTS)}"
        )
    if ttl_minutes <= 0 or ttl_minutes > COLAB_FALLBACK_TTL_MINUTES:
        raise MetalFuzzGuardError(f"Colab fallback TTL {ttl_minutes} exceeds {COLAB_FALLBACK_TTL_MINUTES} min cap")

    # 1. Snapshot pre-existing sibling sessions FIRST (never touch them!)
    sess_name = session_name or f"exp-metal-fuzz-{slot_clean}"
    session = PaidSession(slot=slot_clean, name=sess_name)
    session.check_before_start()

    t_start = time.monotonic()
    watchdog_label = (
        sess_name
        if sess_name.startswith("exp-metal-")
        else f"exp-metal-fuzz-{slot_clean}"
    )
    watchdog = render_in_vm_ttl_watchdog_script(
        session_name=watchdog_label,
        sku="cpu-highram",
        ttl_minutes=ttl_minutes,
    )
    remote_body = _build_remote_execution_script(queries, seed_hex)
    full_script = f"#!/usr/bin/env bash\nset -euo pipefail\n{watchdog}\n{remote_body}\n"

    try:
        new_p = session.new(["--high-mem"])
        if new_p.returncode != 0:
            raise RuntimeError(f"Colab {slot_clean.upper()} provision failed: {new_p.stderr[-300:]}")

        with tempfile.TemporaryDirectory(prefix="pp-lane3-colab-") as td:
            td_p = Path(td)
            run_sh = td_p / "run_colab.sh"
            run_sh.write_text(full_script, encoding="utf-8")
            exec_py = td_p / "run_colab.py"
            exec_py.write_text(
                "import subprocess, sys\n"
                "p = subprocess.Popen(['bash', '/content/run_colab.sh'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "assert p.stdout is not None\n"
                "for line in p.stdout:\n"
                "    sys.stdout.write(line)\n"
                "    sys.stdout.flush()\n"
                "rc = p.wait()\n"
                "if rc != 0:\n"
                "    raise RuntimeError(f'run_colab.sh exited with rc={rc}')\n",
                encoding="utf-8",
            )

            for local_src, remote_dst in (
                (tarball_path, "/root/lane3_bundle.tar.gz"),
                (run_sh, "/content/run_colab.sh"),
            ):
                up_p = _run_subprocess(
                    [
                        "bitflux-colab",
                        "--slot",
                        slot_clean,
                        "--no-stream",
                        "upload",
                        "-s",
                        sess_name,
                        str(local_src),
                        remote_dst,
                    ],
                    timeout_s=240,
                )
                if up_p.returncode != 0:
                    raise RuntimeError(f"Colab {slot_clean.upper()} upload {remote_dst} failed: {up_p.stderr[-300:]}")

            exec_p = _run_subprocess(
                [
                    "bitflux-colab",
                    "--slot",
                    slot_clean,
                    "--no-stream",
                    "exec",
                    "-s",
                    sess_name,
                    "--timeout",
                    str(ttl_minutes * 60),
                    "-f",
                    str(exec_py),
                ],
                timeout_s=ttl_minutes * 60 + 60,
            )
            if exec_p.returncode != 0 or "LANE3_REMOTE_ALL_DONE" not in exec_p.stdout:
                raise RuntimeError(f"Colab {slot_clean.upper()} exec failed: {exec_p.stdout[-800:]} {exec_p.stderr[-300:]}")

            for remote_f, local_f in (
                ("/tmp/pp_lane3_work/metal_smt_result.json", td_p / "metal_smt_result.json"),
                ("/tmp/pp_lane3_work/rtl_fault_result.json", td_p / "rtl_fault_result.json"),
                ("/tmp/pp_lane3_work/host_meta.json", td_p / "host_meta.json"),
            ):
                pull_p = _run_subprocess(
                    [
                        "bitflux-colab",
                        "--slot",
                        slot_clean,
                        "--no-stream",
                        "download",
                        "-s",
                        sess_name,
                        remote_f,
                        str(local_f),
                    ],
                    timeout_s=120,
                )
                if pull_p.returncode != 0:
                    raise RuntimeError(f"Colab {slot_clean.upper()} download {remote_f} failed: {pull_p.stderr[-200:]}")

            smt_res = json.loads((td_p / "metal_smt_result.json").read_text(encoding="utf-8"))
            rtl_res = json.loads((td_p / "rtl_fault_result.json").read_text(encoding="utf-8"))
            host_meta = json.loads((td_p / "host_meta.json").read_text(encoding="utf-8"))
    finally:
        # Stop ONLY our owned session (preserve all sibling sessions!)
        session.stop_or_raise()

    wall_s = round(time.monotonic() - t_start, 2)
    est_cu = round((wall_s / 3600.0) * 0.26, 4)

    return {
        "platform": f"colab_{slot_clean}_cpu_highram",
        "compute_pool": slot_clean.upper(),
        "sku": "cpu-highram",
        "zone": f"colab-{slot_clean}",
        "vcpus": int(host_meta.get("vcpus", 8)),
        "cpu_model": str(host_meta.get("cpu_model", "")),
        "rustc_version": str(host_meta.get("rustc_version", "")),
        "wall_time_s": wall_s,
        "estimated_credit_usd": 0.0,
        "cu_consumed": est_cu,
        "spot_fallback_notes": [fallback_note] if fallback_note else [],
        "metal_smt": smt_res,
        "rtl_mutation": rtl_res,
        "teardown": {
            "session_name": sess_name,
            "delete_command_ok": True,  # otherwise the `finally` above raised
            "running_vms_post_teardown": 0,
            "verified_zero_orphan_vms": True,
        },
    }


def run_colab_u3_fallback_campaign(
    *,
    tarball_path: Path,
    queries: int = MIN_SMT_QUERIES,
    seed_hex: str = "0x5EEDCAFE20261221",
    ttl_minutes: int = COLAB_FALLBACK_TTL_MINUTES,
) -> dict[str, Any]:
    """Automatic sibling-safe fail-over to `Colab U3` High-RAM CPU (`exp-metal-fuzz-u3`)."""
    return run_colab_campaign(
        tarball_path=tarball_path,
        slot=COLAB_FALLBACK_SLOT,
        session_name=COLAB_FALLBACK_SESSION_NAME,
        queries=queries,
        seed_hex=seed_hex,
        ttl_minutes=ttl_minutes,
        fallback_note="failed_over_to_colab_u3_highram",
    )


def assemble_verified_receipt(
    *,
    run_result: dict[str, Any],
    provenance: dict[str, Any],
    min_queries: int = MIN_SMT_QUERIES,
    min_rtl_kill_rate: float = DEFAULT_RTL_MIN_KILL_RATE,
) -> tuple[dict[str, Any], bytes]:
    """Assemble, PPLE-v1-encode, zero-PII-scrub, and fail-closed validate the campaign receipt."""
    receipt: dict[str, Any] = {
        "schema": SCHEMA_METAL_FUZZ_RECEIPT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_fuzz_default_enabled": AUTONOMOUS_FUZZ_DEFAULT_ENABLED,
        "trust_tier": REQUIRED_EPISTEMIC_TIER,
        "first_unjustified_step": (
            "Off-kernel randomized differential QF_ABV fuzzing (bounded finite query sample) and "
            "single-expression RTL fault injection via Icarus Verilog / Yosys miter; formal soundness "
            "guarantees derive strictly from Lean v4.37.0 kernel proofs and `#![no_std]` stage0-lrat-check."
        ),
        "source_provenance": {
            "stage0_lrat_check_sha256": provenance["stage0_lrat_check_sha256"],
            "metal_smt_sha256": provenance["metal_smt_sha256"],
            "physproof_soc_v_sha256": provenance["physproof_soc_v_sha256"],
            "tb_physproof_soc_v_sha256": provenance["tb_physproof_soc_v_sha256"],
            **(
                {"tb_vectors_vh_sha256": provenance["tb_vectors_vh_sha256"]}
                if provenance.get("tb_vectors_vh_sha256")
                else {}
            ),
            "tarball_sha256": provenance["tarball_sha256"],
            "tarball_bytes": int(provenance["tarball_bytes"]),
        },
        "compute": {
            "platform": run_result["platform"],
            "compute_pool": run_result["compute_pool"],
            "sku": run_result["sku"],
            "zone": run_result["zone"],
            "vcpus": int(run_result["vcpus"]),
            "cpu_model": run_result.get("cpu_model", ""),
            "rustc_version": run_result.get("rustc_version", ""),
            "wall_time_s": float(run_result["wall_time_s"]),
            "estimated_credit_usd": float(run_result["estimated_credit_usd"]),
            "cu_consumed": float(run_result["cu_consumed"]),
            "gcp_net_cash_usd": 0.0,
        },
        "metal_smt": run_result["metal_smt"],
        "rtl_mutation": run_result["rtl_mutation"],
        "teardown": run_result["teardown"],
    }

    pple_raw, pple_sha, pple_tip = build_pple_v1_artifact_for_receipt(receipt)
    receipt["pple_v1"] = {
        "engine_bin_sha256": pple_sha,
        "chain_tip_sha256": pple_tip,
        "engine_bin_bytes": len(pple_raw),
        "validated_ok": True,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=True)
    assert_zero_pii(serialized, context="metal_smt_silicon_fuzz_receipt")
    ok, errs = validate_metal_fuzz_receipt(
        receipt,
        min_queries=min_queries,
        min_rtl_kill_rate=min_rtl_kill_rate,
    )
    if not ok:
        raise MetalFuzzGuardError(f"Assembled campaign receipt failed fail-closed validation: {errs}")
    return receipt, pple_raw


def _keep_refused_run(run_result: dict[str, Any], out_json: str, reason: str) -> None:
    """Keep the raw result of a finished paid run that gets no receipt, e.g. a found disagreement."""
    text = json.dumps({"refused_because": reason, "run_result": run_result}, indent=2, sort_keys=True) + "\n"
    if not out_json:
        print(text, file=sys.stderr, end="")
        return
    out_p = Path(out_json).with_suffix(".refused.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(text, encoding="utf-8")
    print(f"No receipt. The raw result is kept next to it: {out_p.name}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Lane 3 Metal-SMT (>=1M QF_ABV + LRAT) & PhysProof-SoC RTL Fault-Injection Campaign"
    )
    ap.add_argument(
        "--system-repo",
        default=os.environ.get("PHYSPROOF_SYSTEM_REPO", "../physproof-system"),
        help="Read-only path to physproof-system checkout (never mutated)",
    )
    ap.add_argument(
        "--gcp-config",
        default=os.environ.get("PHYSPROOF_GCP_U3_CONFIG", "ultra-tertiary"),
        help="Named gcloud configuration (must be allowlisted U3 config; never 'default')",
    )
    ap.add_argument(
        "--verified-credits-usd",
        type=float,
        default=float(os.environ.get("PHYSPROOF_GCP_U3_CREDITS_USD", "0.0")),
        help="Verified free GCP credit balance in USD (must be explicitly supplied >= $10.00; fails closed at 0.0)",
    )
    ap.add_argument("--queries", type=int, default=MIN_SMT_QUERIES)
    ap.add_argument("--seed", default="0x5EEDCAFE20261221")
    ap.add_argument("--max-run-s", type=int, default=MAX_SPOT_RUN_SECONDS)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--allow-colab-fallback", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--colab-only",
        action="store_true",
        help="Run strictly on Colab High-RAM CPU ($0.00 GCP spend; never invokes gcloud)",
    )
    ap.add_argument(
        "--colab-slot",
        default="u2",
        choices=sorted(ALLOWED_COLAB_SLOTS),
        help="Colab slot for --colab-only mode (default: u2)",
    )
    ap.add_argument(
        "--session-name",
        default="",
        help="Override Colab session name in --colab-only mode (e.g. exp-eng-c3a-u2)",
    )
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Required explicit confirmation to provision ephemeral cloud compute",
    )
    args = ap.parse_args(argv)

    # Always validate budget/spot guard even in dry-run (unless --colab-only guarantees $0.00 GCP)!
    if not args.colab_only:
        assert_gcp_credit_and_spot_guard(
            config_name=args.gcp_config,
            spot=True,
            max_run_s=args.max_run_s,
            verified_credits_usd=args.verified_credits_usd,
            estimated_cost_usd=0.25,
        )
    elif args.colab_slot not in ALLOWED_COLAB_SLOTS:
        raise MetalFuzzGuardError(f"Invalid --colab-slot: {args.colab_slot!r}")

    if not args.execute:
        sys_repo = Path(args.system_repo).resolve()
        rtl_path = sys_repo / "silicon" / "rtl" / "physproof_soc.v"
        anchor_errs = verify_rtl_anchors_against_source(rtl_path.read_text(encoding="utf-8")) if rtl_path.is_file() else ["rtl_missing"]
        summary = {
            "mode": "dry_run",
            "kernel_authority": KERNEL_AUTHORITY,
            "autonomous_fuzz_default_enabled": AUTONOMOUS_FUZZ_DEFAULT_ENABLED,
            "colab_only": bool(args.colab_only),
            "colab_slot": args.colab_slot if args.colab_only else None,
            "gcp_config": None if args.colab_only else args.gcp_config,
            "spot_only": not args.colab_only,
            "max_run_s": args.max_run_s,
            "queries_target": args.queries,
            "rtl_mutants_cataloged": len(RTL_MUTATION_SPECS),
            "rtl_anchor_errors": anchor_errs,
            "ready": len(anchor_errs) == 0,
        }
        print(json.dumps(summary, indent=2))
        return 0 if not anchor_errs else 2

    assert_execute_flag_gate(args.execute)
    if args.queries < MIN_SMT_QUERIES:
        ap.error(f"--queries must be at least {MIN_SMT_QUERIES}, otherwise the paid result is refused")
    exit_on_sigterm()

    with tempfile.TemporaryDirectory(prefix="pp-lane3-tar-") as td:
        tar_path = Path(td) / "lane3_bundle.tar.gz"
        provenance = stage_clean_campaign_tarball(Path(args.system_repo), tar_path)

        if args.colab_only:
            run_result = run_colab_campaign(
                tarball_path=tar_path,
                slot=args.colab_slot,
                session_name=args.session_name or None,
                queries=args.queries,
                seed_hex=args.seed,
            )
        else:
            try:
                run_result = run_gcp_spot_campaign(
                    tarball_path=tar_path,
                    config_name=args.gcp_config,
                    verified_credits_usd=args.verified_credits_usd,
                    queries=args.queries,
                    seed_hex=args.seed,
                    max_run_s=args.max_run_s,
                    stream_live=not args.no_stream,
                )
            except RuntimeError as exc:
                if args.allow_colab_fallback and "GCP_SPOT_UNAVAILABLE" in str(exc):
                    run_result = run_colab_u3_fallback_campaign(
                        tarball_path=tar_path,
                        queries=args.queries,
                        seed_hex=args.seed,
                    )
                else:
                    raise

    try:
        receipt, _pple_raw = assemble_verified_receipt(
            run_result=run_result,
            provenance=provenance,
            min_queries=MIN_SMT_QUERIES,
        )
    except Exception as exc:
        _keep_refused_run(run_result, args.out_json, str(exc))
        raise

    if not args.no_stream:
        smt = receipt["metal_smt"]
        rtl = receipt["rtl_mutation"]
        comp = receipt["compute"]
        _try_emit_live_dispatch(
            room="soc",
            trigger="milestone",
            title=f"Lane 3 Complete: 1M+ metal-smt LRAT Fuzz & {rtl['mutants_tested']}-Mutant PhysProof-SoC RTL Sweep",
            summary=(
                f"{comp['sku']} ({comp['vcpus']} vCPU, {comp['wall_time_s']:.1f}s, ~${comp['estimated_credit_usd']:.3f} U3 credits): "
                f"{smt['total_queries']:,} QF_ABV queries ({smt['queries_per_sec']:.0f}/s), "
                f"0 soundness disagreements, {smt['lrat_binary_verified']:,}/{smt['unsat_count']:,} UNSAT LRAT verified, "
                f"{smt['forged_lrat_controls']['killed']}/{smt['forged_lrat_controls']['total']} forged-LRAT killed; "
                f"RTL {rtl['killed']}/{rtl['mutants_tested']} ({rtl['kill_rate']*100:.2f}%) TB killed, "
                f"{rtl['yosys_equiv_not_proven']}/{rtl['mutants_tested']} not proven equivalent by Yosys, 0 orphan VMs."
            ),
            delta=f"{smt['total_queries']:,} SMT + {rtl['killed']}/{rtl['mutants_tested']} RTL",
            breakthrough=(
                f"Zero soundness disagreements across {smt['total_queries']:,} QF_ABV+PQC+Cap queries; "
                f"exposed {rtl['survived']} RTL mutants that tb_physproof_soc.v does not catch."
            ),
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
