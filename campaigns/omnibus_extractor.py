#!/usr/bin/env python3
"""Deterministic `Omnibus.lean` -> Two-Tier 3-Shard `#lab` v2 Emitter (`CNL-20261214-15F6`).

Pure Python >= 3.10 standard library (zero third-party dependencies).
Deterministically parses `PhysProof/Validation/Omnibus.lean` and all imported
`PhysProof/Validation/**/*.lean` modules to emit the three lazy-loaded `#lab` v2
JSON shards matching `physproof-live`'s exact wire schemas and gzip byte ceilings:

  1. `lab-v2.json`        (`schema="ppl-lab-v2"`,          <= 36 KiB gz / <= 256 KiB raw)
  2. `lab-omnibus.json`   (`schema="ppl-lab-omnibus-v1"`,  <= 65 KiB gz / <= 1 MiB raw)
       — All `validationRegistry` predictions, `refutationRegistry` refutations,
         `bandRegistry` enclosures, and `rawValidationRegistry` E4 discharges (each
         count must equal the `*_length` theorem in `Omnibus.lean`), tagging each
         prediction & band with:
           * `containment_mode`: `"strict_subset" | "interval_overlap" | "disjoint"`
           * `padding_ratio`: finite theoretical-band-width / experimental-2sigma-width
           * `prior_regime`: `"DirectPriorFree" | "ConditionalBranch" | "UnauditedLegacy" | ...`
           * `prior_regime_audit`: `"ExplicitlyAudited" | "UnauditedLegacy"` as in Lean
  3. `lab-campaigns.json` (`schema="ppl-lab-campaigns-v1"`, <= 25 KiB gz / <= 512 KiB raw)
       — Structured `C1-C5` Colab-GPU campaign & `B1-B4` Measure Bridge cards carrying
         explicit 4-tuple `(etier, causal_status, kernel_scope, off_kernel_scope)`
         honesty badges and `G0-SPDX` firewall tier labels.

Zero PII, zero local paths, zero hostnames, deterministic sorted JSON output.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

from campaigns.quest_publisher import (
    SCHEMA_LAB_CAMPAIGNS,
    SCHEMA_LAB_OMNIBUS,
    SCHEMA_LAB_V2,
    validate_r2_lab_payload,
)
from forge.lean_comments import strip_lean_comments_preserve_strings
from guards.pple_receipt import assert_zero_pii
from guards.spdx_audit import (
    SPDX_TIER_CC0,
    SPDX_TIER_CC_BY_4,
    SPDX_TIER_PERMISSIVE,
    SPDX_TIER_SPDX_NULL,
)

MAX_LAB_V2_GZ_BYTES = 36 * 1024
MAX_LAB_OMNIBUS_GZ_BYTES = 65 * 1024
MAX_LAB_CAMPAIGNS_GZ_BYTES = 25 * 1024

_PRIOR_REGIME_VALID: frozenset[str] = frozenset(
    {
        "DirectPriorFree",
        "ConditionalBranch",
        "GlobalFitQuarantined",
        "HistoricalBenchQuarantined",
    }
)
_PRIOR_REGIME_AUDIT_VALID: frozenset[str] = frozenset({"ExplicitlyAudited", "UnauditedLegacy"})


# ---------------------------------------------------------------------------
# Safe Lean numeric & interval expression parser (no `eval`)
# ---------------------------------------------------------------------------


def _split_top_level_braces(list_body: str) -> list[str]:
    """Extract top-level `{ ... }` struct literals from a Lean list body."""
    items: list[str] = []
    depth = 0
    start = -1
    in_str = False
    i = 0
    n = len(list_body)
    while i < n:
        ch = list_body[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                items.append(list_body[start:i])
                start = -1
        i += 1
    return items


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_lean_args(expr: str) -> list[str]:
    """Split top-level whitespace-separated Lean function arguments (respecting parens)."""
    args: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr.strip():
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch.isspace() and depth == 0:
            if buf:
                args.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        args.append("".join(buf))
    return args


def _strip_type_ascriptions(expr: str) -> str:
    """Remove Lean type annotations like `(123 : ℝ)` or `(... : ℚ)` and `↑` coercions."""
    s = expr.replace("↑", " ").replace("·", " ")
    # Repeatedly strip `: ℝ`, `: ℚ`, `: ℕ`, `: ℤ`, `: Rat`, `: Real`, `: Nat`, `: Int` before `)` or end
    s = re.sub(r"\s*:\s*(?:ℝ|ℚ|ℕ|ℤ|Real|Rat|Nat|Int)\b", "", s)
    # Replace Lean `Real.pi` / `Real.sqrt` / `Real.logb`
    s = re.sub(r"\bReal\.pi\b", "PI", s)
    s = re.sub(r"\bReal\.sqrt\s+([0-9.]+|\([^()]+\))", r"sqrt(\1)", s)
    s = re.sub(r"\bReal\.logb\s+([0-9.]+|\([^()]+\))\s+([0-9.]+|\([^()]+\))", r"logb(\1, \2)", s)
    s = re.sub(r"\bReal\.log\s+([0-9.]+|\([^()]+\))", r"log(\1)", s)
    s = s.replace("^", "**")
    return s.strip()


def _safe_eval_ast(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "PI":
            return math.pi
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"unknown symbol {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_ast(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return val
        raise ValueError("unsupported unary op")
    if isinstance(node, ast.BinOp):
        left = _safe_eval_ast(node.left, env)
        right = _safe_eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0.0:
                raise ValueError("division by zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 300:
                raise ValueError("exponent too large")
            return left**right
        raise ValueError("unsupported binop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = [_safe_eval_ast(a, env) for a in node.args]
        if node.func.id == "sqrt" and len(args) == 1 and args[0] >= 0.0:
            return math.sqrt(args[0])
        if node.func.id == "log" and len(args) == 1 and args[0] > 0.0:
            return math.log(args[0])
        if node.func.id == "logb" and len(args) == 2 and args[0] > 0.0 and args[0] != 1.0 and args[1] > 0.0:
            return math.log(args[1], args[0])
        if node.func.id == "abs" and len(args) == 1:
            return abs(args[0])
        raise ValueError(f"unsupported call {node.func.id}")
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def eval_lean_numeric_expr(expr: str, env: dict[str, float] | None = None) -> float | None:
    """Safely evaluate a Lean rational/real numeric literal expression to finite float."""
    cleaned = _strip_type_ascriptions(expr)
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _safe_eval_ast(tree, env or {})
        return val if math.isfinite(val) else None
    except Exception:
        return None


def parse_lean_interval_bound(
    raw_expr: str,
    env: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Parse a Lean `Set ℝ` interval expression into structured `{kind, lo, hi, complement}`."""
    s = _strip_outer_parens(re.sub(r"\s+", " ", raw_expr).strip())
    complement = False
    if s.endswith("ᶜ"):
        complement = True
        s = _strip_outer_parens(s[:-1].strip())

    for kind in ("Icc", "Ioc", "Ico", "Ioo"):
        m = re.match(rf"^(?:Set\.)?{kind}\s+(.+)$", s)
        if m:
            args = _split_lean_args(m.group(1))
            if len(args) == 2:
                lo = eval_lean_numeric_expr(args[0], env)
                hi = eval_lean_numeric_expr(args[1], env)
                return {"kind": kind, "lo": lo, "hi": hi, "complement": complement}

    for kind, is_lower in (("Ici", True), ("Ioi", True), ("Iic", False), ("Iio", False)):
        m = re.match(rf"^(?:Set\.)?{kind}\s+(.+)$", s)
        if m:
            args = _split_lean_args(m.group(1))
            if len(args) >= 1:
                val = eval_lean_numeric_expr(" ".join(args), env)
                return {
                    "kind": kind,
                    "lo": val if is_lower else None,
                    "hi": None if is_lower else val,
                    "complement": complement,
                }

    return {"kind": "expr", "lo": None, "hi": None, "complement": complement}


def classify_containment_and_padding(
    *,
    value: float | None,
    uncertainty: float | None,
    bound: dict[str, Any],
) -> tuple[str, float | None]:
    """Compute `(containment_mode, padding_ratio)` for a `Measurement.consistentWith` claim.

    `Consistency.lean` proves `m.interval ⊆ bound`, so verified entries default to
    `"strict_subset"` when an endpoint cannot be parsed. When the measurement interval
    `[v - u, v + u]` and at least one endpoint of the bound are parsed:
      - `padding_ratio = (hi - lo) / (2 * u)` (rounded to 4 decimals; both endpoints, `u > 0`);
      - If `[v - u, v + u] ⊆ [lo, hi]` (within 1e-12 float tolerance), returns
        `"strict_subset"`; if the intervals overlap without full subset inclusion,
        returns `"interval_overlap"`; if they do not meet at all, returns `"disjoint"`.
    A missing endpoint of a one-sided bound counts as infinite.
    """
    lo = bound.get("lo")
    hi = bound.get("hi")
    if value is None or uncertainty is None or bound.get("complement"):
        return "strict_subset", None

    m_lo = value - uncertainty
    m_hi = value + uncertainty
    if lo is not None or hi is not None:
        tol = 1e-12 * max(1.0, abs(lo or 0.0), abs(hi or 0.0), abs(m_lo), abs(m_hi))
        b_lo = -math.inf if lo is None else lo
        b_hi = math.inf if hi is None else hi
        is_subset = (b_lo - tol <= m_lo) and (m_hi <= b_hi + tol)
        overlaps = (m_lo <= b_hi + tol) and (b_lo - tol <= m_hi)
        mode = "strict_subset" if is_subset else ("interval_overlap" if overlaps else "disjoint")
        if lo is not None and hi is not None and uncertainty > 0.0 and hi > lo:
            ratio = (hi - lo) / (2.0 * uncertainty)
            if math.isfinite(ratio) and ratio >= 0.0:
                return mode, round(ratio, 4)
        return mode, None

    return "strict_subset", None


# ---------------------------------------------------------------------------
# Lean Validation corpus indexer
# ---------------------------------------------------------------------------
def _extract_block_fields(block: str) -> dict[str, str]:
    """Extract `field := value` entries from a Lean `where` or `{ ... }` block."""
    fields: dict[str, str] = {}
    # Match lines starting with optional indent + fieldName := expr (possibly multiline)
    lines = block.splitlines()
    cur_key: str | None = None
    cur_vals: list[str] = []
    for line in lines:
        m = re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:=\s*(.*)$", line)
        if m:
            if cur_key is not None:
                fields[cur_key] = " ".join(cur_vals).strip().rstrip(",")
            cur_key = m.group(1)
            cur_vals = [m.group(2).strip()]
        elif cur_key is not None:
            stripped = line.strip()
            if not stripped or re.match(
                r"^(?:def|noncomputable|private|theorem|lemma|inductive|structure|class|instance|end|namespace|assert_|#)",
                stripped,
            ):
                fields[cur_key] = " ".join(cur_vals).strip().rstrip(",")
                cur_key = None
                cur_vals = []
            else:
                cur_vals.append(stripped)
    if cur_key is not None:
        fields[cur_key] = " ".join(cur_vals).strip().rstrip(",")
    return fields


def _unquote_lean_str(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return s


def _parse_lean_ctor(raw: str, valid: frozenset[str], *, context: str) -> str:
    """Read an enum constructor such as `.ConditionalBranch`; an unknown value is an error."""
    name = raw.strip().rsplit(".", 1)[-1]
    if name not in valid:
        raise ValueError(f"{context}: unknown value {raw.strip()!r}, expected one of {sorted(valid)}")
    return name


def _resolve_prior_regime(
    kv: dict[str, str],
    target: str,
    prior_regimes: dict[str, dict[str, str]],
) -> tuple[str, str]:
    """Return `(prior_regime, prior_regime_audit)` for one registry entry.

    In Lean both fields have defaults (`.DirectPriorFree`, `.UnauditedLegacy`). A
    `DirectPriorFree` that nobody audited and no `PriorRegimeOf` instance declares is
    only that default, so it is published as `"UnauditedLegacy"`.
    """
    audit = _parse_lean_ctor(
        kv.get("priorRegimeAudit", ".UnauditedLegacy"),
        _PRIOR_REGIME_AUDIT_VALID,
        context=f"{target} priorRegimeAudit",
    )
    declared = prior_regimes.get(target) or prior_regimes.get(target.split(".")[-1])
    if "priorRegime" in kv:
        regime = _parse_lean_ctor(kv["priorRegime"], _PRIOR_REGIME_VALID, context=f"{target} priorRegime")
    elif declared:
        regime = declared["prior_regime"]
    else:
        regime = "DirectPriorFree"
    if regime == "DirectPriorFree" and audit == "UnauditedLegacy" and not declared:
        regime = "UnauditedLegacy"
    return regime, audit


def _check_registry_length(omn_src: str, registry: str, found: int) -> None:
    """Compare the number of extracted entries with the `<registry>_length` theorem."""
    m = re.search(
        rf"\btheorem\s+{registry}_length\s*:\s*{registry}\.length\s*=\s*(\d+)",
        omn_src,
    )
    if not m:
        raise ValueError(f"Omnibus.lean: theorem {registry}_length not found, cannot check the entry count")
    if found != int(m.group(1)):
        raise ValueError(
            f"Omnibus.lean: extracted {found} entries from {registry}, but {registry}_length says {m.group(1)}"
        )


def _module_domain(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0] in (
        "ParticlePhysics",
        "CondensedMatter",
        "CosmologyGravity",
        "QuantumGravity",
        "QuantumInfo",
        "RawData",
    ):
        return parts[0]
    return "CoreValidation"


def _index_validation_corpus(val_dir: Path) -> dict[str, Any]:
    """Index Measurements, TestablePrediction instances, PriorRegimeOf tags & numeric defs."""
    measurements: dict[str, dict[str, Any]] = {}
    predictions: dict[str, dict[str, Any]] = {}
    prior_regimes: dict[str, dict[str, str]] = {}
    raw_provenances: dict[str, dict[str, Any]] = {}
    raw_discharges: dict[str, dict[str, Any]] = {}
    numeric_consts: dict[str, float] = {}

    lean_files = sorted(val_dir.rglob("*.lean"))

    # Pass 1: simple numeric scalar constants (`def foo : ℚ := ...` or `: ℝ := ...`)
    num_def_re = re.compile(
        r"^(?:private\s+|noncomputable\s+)?def\s+([A-Za-z0-9_.]+)\s*:\s*(?:ℚ|ℝ|Rat|Real)\s*:=\s*([^\n]+)",
        re.MULTILINE,
    )
    for p in lean_files:
        clean = strip_lean_comments_preserve_strings(p.read_text(encoding="utf-8", errors="replace"))
        for m in num_def_re.finditer(clean):
            val = eval_lean_numeric_expr(m.group(2), numeric_consts)
            if val is not None:
                numeric_consts[m.group(1)] = val

    # Pass 2: Measurements, TestablePredictions, PriorRegimeOf, RawDataDischarges
    decl_split_re = re.compile(
        r"^(?=(?:private\s+|noncomputable\s+)?(?:def|instance|theorem|inductive|structure|class|end\s+))",
        re.MULTILINE,
    )

    for p in lean_files:
        rel = p.relative_to(val_dir).as_posix()
        mod_name = "PhysProof.Validation." + rel[:-5].replace("/", ".")
        domain = _module_domain(rel)
        clean = strip_lean_comments_preserve_strings(p.read_text(encoding="utf-8", errors="replace"))

        for block in decl_split_re.split(clean):
            head = block.lstrip()
            if not head:
                continue

            # Measurement definition
            m_meas = re.match(
                r"^(?:private\s+|noncomputable\s+)?def\s+([A-Za-z0-9_.]+)\s*:\s*Measurement\s*(?:where|:=\s*\{)",
                head,
            )
            if m_meas:
                m_name = m_meas.group(1)
                body = head[m_meas.end() :]
                fields = _extract_block_fields(body)
                val_f = eval_lean_numeric_expr(fields.get("value", ""), numeric_consts)
                unc_f = eval_lean_numeric_expr(fields.get("uncertainty", ""), numeric_consts)
                year_raw = fields.get("year", "")
                year_i = int(year_raw) if year_raw.isdigit() else None
                rec = {
                    "id": m_name,
                    "module": mod_name,
                    "domain": domain,
                    "experiment_name": _unquote_lean_str(fields.get("experimentName", m_name)),
                    "source": _unquote_lean_str(fields.get("source", "")),
                    "doi": _unquote_lean_str(fields.get("doi", "")),
                    "year": year_i,
                    "value": round(val_f, 12) if val_f is not None else None,
                    "uncertainty": round(unc_f, 12) if unc_f is not None else None,
                }
                measurements[m_name] = rec
                if "." in m_name:
                    measurements.setdefault(m_name.split(".")[-1], rec)
                continue

            # TestablePrediction instance
            m_tp = re.match(
                r"^(?:private\s+|noncomputable\s+)?instance[^:]*:\s*TestablePrediction\s+([A-Za-z0-9_.]+)\s*(?:where|:=\s*\{)",
                head,
            )
            if m_tp:
                exp_name = m_tp.group(1)
                body = head[m_tp.end() :]
                fields = _extract_block_fields(body)
                rec_tp = {
                    "experiment": exp_name,
                    "module": mod_name,
                    "domain": domain,
                    "measurement_ref": fields.get("measurement", "").strip(),
                    "bound_expr": fields.get("theoreticalBound", "").strip(),
                }
                predictions[exp_name] = rec_tp
                if "." in exp_name:
                    predictions.setdefault(exp_name.split(".")[-1], rec_tp)
                continue

            # PriorRegimeOf instance (Wave 0 circularity quarantine tags)
            m_pr = re.match(
                r"^(?:private\s+|noncomputable\s+)?instance[^:]*:\s*PriorRegimeOf\s+([A-Za-z0-9_.]+)\s*(?:where|:=\s*\{)",
                head,
            )
            if m_pr:
                t_name = m_pr.group(1)
                body = head[m_pr.end() :]
                fields = _extract_block_fields(body)
                prior_regimes[t_name] = {
                    "prior_regime": _parse_lean_ctor(
                        fields.get("priorRegime", ""),
                        _PRIOR_REGIME_VALID,
                        context=f"PriorRegimeOf {t_name} priorRegime",
                    ),
                    "prior_note": _unquote_lean_str(fields.get("priorNote", "")),
                }
                continue

            # RawDatasetProvenance definition (E4 provenance metadata)
            m_prov = re.match(
                r"^(?:private\s+|noncomputable\s+)?def\s+([A-Za-z0-9_.]+)\s*:\s*(?:PhysProof\.Validation\.RawData\.)?RawDatasetProvenance\s*(?:where|:=\s*\{)",
                head,
            )
            if m_prov:
                p_name = m_prov.group(1)
                body = head[m_prov.end() :]
                fields = _extract_block_fields(body)
                tc_raw = fields.get("trialCount", "")
                ts_raw = fields.get("dataReleaseTimestampUtc", "")
                prov_rec = {
                    "trial_count": int(tc_raw) if tc_raw.isdigit() else None,
                    "data_release_timestamp_utc": int(ts_raw) if ts_raw.isdigit() else None,
                    "zero_bundled_raw_data": fields.get("zeroBundledRawData", "").strip() == "true",
                    "sha256": _unquote_lean_str(fields.get("sha256", "")),
                    "dataset_id": _unquote_lean_str(fields.get("datasetId", p_name)),
                }
                raw_provenances[p_name] = prov_rec
                continue

            # RawDataDischarge definition (E4)
            m_raw = re.match(
                r"^(?:private\s+|noncomputable\s+)?def\s+([A-Za-z0-9_.]+)\s*:\s*(?:PhysProof\.Validation\.RawData\.)?RawDataDischarge\s*(?:where|:=\s*\{)",
                head,
            )
            if m_raw:
                d_name = m_raw.group(1)
                body = head[m_raw.end() :]
                fields = _extract_block_fields(body)
                cs_raw = fields.get("causalStatus", "RetrospectiveCanonical").strip().lstrip(".")
                if "." in cs_raw:
                    cs_raw = cs_raw.split(".")[-1]
                prov_ref = fields.get("provenance", "").strip()
                prov = raw_provenances.get(prov_ref, {})
                n_trials = (
                    int(fields["nTrials"])
                    if fields.get("nTrials", "").isdigit()
                    else prov.get("trial_count")
                )
                raw_rec = {
                    "id": d_name,
                    "module": mod_name,
                    "causal_status": cs_raw,
                    "etier": 4,
                    "n_trials": n_trials,
                    "k_wins": int(fields["kWins"]) if fields.get("kWins", "").isdigit() else None,
                    "zero_bundled_raw_data": prov.get("zero_bundled_raw_data"),
                    "data_release_timestamp_utc": prov.get("data_release_timestamp_utc"),
                    "fixed_horizon_p_bound": eval_lean_numeric_expr(
                        fields.get("fixedHorizonPBound", ""), numeric_consts
                    ),
                    "anytime_ville_p_bound": eval_lean_numeric_expr(
                        fields.get("anytimeVillePBound", ""), numeric_consts
                    ),
                    "kernel_scope": "Init-only DyadicLBInt anytime-valid Ville e-process & exact binomial tail",
                    "off_kernel_scope": "None (100% raw trial count reduction; zeroBundledRawData=true)",
                }
                raw_discharges[d_name] = raw_rec
                raw_discharges[f"{mod_name}.{d_name}"] = raw_rec

    return {
        "measurements": measurements,
        "predictions": predictions,
        "prior_regimes": prior_regimes,
        "raw_discharges": raw_discharges,
        "numeric_consts": numeric_consts,
    }


def _parse_struct_kv(struct_body: str) -> dict[str, str]:
    """Parse a single inline Lean `{ k1 := v1, k2 := v2 }` entry cleanly."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    for ch in struct_body:
        if in_str:
            buf.append(ch)
            if ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())

    kv: dict[str, str] = {}
    for p in parts:
        if ":=" in p:
            k, v = p.split(":=", 1)
            kv[k.strip()] = re.sub(r"\s+", " ", v.strip())
    return kv


def extract_omnibus_data(physproof_repo: Path) -> dict[str, Any]:
    """Parse `Omnibus.lean` + `Validation/**/*.lean` into complete structured datasets."""
    val_dir = physproof_repo / "PhysProof" / "Validation"
    omn_path = val_dir / "Omnibus.lean"
    if not omn_path.is_file():
        raise FileNotFoundError(f"Omnibus.lean not found under {val_dir.name}")

    idx = _index_validation_corpus(val_dir)
    omn_src = strip_lean_comments_preserve_strings(omn_path.read_text(encoding="utf-8"))

    # 1. All validationChunk* entries
    pred_rows: list[dict[str, Any]] = []
    chunk_re = re.compile(
        r"noncomputable def validationChunk\d+\s*:\s*List ValidatedPrediction\s*:=\s*\[(.*?)\n\s*\]",
        re.DOTALL,
    )
    for cm in chunk_re.finditer(omn_src):
        for raw_item in _split_top_level_braces(cm.group(1)):
            kv = _parse_struct_kv(raw_item)
            exp_id = kv.get("Experiment", "").strip()
            thm_id = kv.get("consistent", "").strip()
            if not exp_id:
                continue
            tp = idx["predictions"].get(exp_id) or idx["predictions"].get(exp_id.split(".")[-1]) or {}
            m_ref = tp.get("measurement_ref", "")
            meas = idx["measurements"].get(m_ref) or idx["measurements"].get(m_ref.split(".")[-1]) or {}
            bound = parse_lean_interval_bound(tp.get("bound_expr", ""), idx["numeric_consts"])
            c_mode, pad_ratio = classify_containment_and_padding(
                value=meas.get("value"),
                uncertainty=meas.get("uncertainty"),
                bound=bound,
            )
            prior_regime, prior_audit = _resolve_prior_regime(kv, exp_id, idx["prior_regimes"])

            row: dict[str, Any] = {
                "id": exp_id,
                "thm": thm_id,
                "dom": tp.get("domain") or meas.get("domain") or "CoreValidation",
                "mod": tp.get("module") or meas.get("module") or "",
                "meas": m_ref or None,
                "name": meas.get("experiment_name") or exp_id,
                "val": meas.get("value"),
                "unc": meas.get("uncertainty"),
                "yr": meas.get("year"),
                "doi": meas.get("doi") or "",
                "bk": bound["kind"],
                "blo": round(bound["lo"], 12) if bound["lo"] is not None else None,
                "bhi": round(bound["hi"], 12) if bound["hi"] is not None else None,
                "containment_mode": c_mode,
                "padding_ratio": pad_ratio,
                "prior_regime": prior_regime,
                "prior_regime_audit": prior_audit,
            }
            pred_rows.append(row)
    _check_registry_length(omn_src, "validationRegistry", len(pred_rows))

    # 2. All refutationRegistry entries
    ref_rows: list[dict[str, Any]] = []
    ref_m = re.search(
        r"noncomputable def refutationRegistry\s*:\s*List RefutedBound\s*:=\s*\[(.*?)\n\s*\]",
        omn_src,
        re.DOTALL,
    )
    if ref_m:
        for raw_item in _split_top_level_braces(ref_m.group(1)):
            kv = _parse_struct_kv(raw_item)
            datum = kv.get("datum", "").strip()
            rival = kv.get("rivalBand", "").strip()
            thm = kv.get("refuted", "").strip()
            if not datum:
                continue
            meas = idx["measurements"].get(datum) or idx["measurements"].get(datum.split(".")[-1]) or {}
            rb = parse_lean_interval_bound(rival, idx["numeric_consts"])
            ref_rows.append(
                {
                    "datum": datum,
                    "thm": thm,
                    "dom": meas.get("domain") or "CoreValidation",
                    "val": meas.get("value"),
                    "unc": meas.get("uncertainty"),
                    "rk": rb["kind"],
                    "rlo": round(rb["lo"], 12) if rb["lo"] is not None else None,
                    "rhi": round(rb["hi"], 12) if rb["hi"] is not None else None,
                }
            )

    _check_registry_length(omn_src, "refutationRegistry", len(ref_rows))

    # 3. All bandRegistry entries
    band_rows: list[dict[str, Any]] = []
    band_m = re.search(
        r"noncomputable def bandRegistry\s*:\s*List BandClaim\s*:=\s*\[(.*?)\n\s*\]",
        omn_src,
        re.DOTALL,
    )
    if band_m:
        for raw_item in _split_top_level_braces(band_m.group(1)):
            kv = _parse_struct_kv(raw_item)
            datum = kv.get("datum", "").strip()
            b_expr = kv.get("band", "").strip()
            thm = kv.get("holds", "").strip()
            if not datum:
                continue
            meas = idx["measurements"].get(datum) or idx["measurements"].get(datum.split(".")[-1]) or {}
            bd = parse_lean_interval_bound(b_expr, idx["numeric_consts"])
            c_mode, pad_ratio = classify_containment_and_padding(
                value=meas.get("value"),
                uncertainty=meas.get("uncertainty"),
                bound=bd,
            )
            prior_regime, prior_audit = _resolve_prior_regime(kv, datum, idx["prior_regimes"])
            band_rows.append(
                {
                    "datum": datum,
                    "thm": thm,
                    "dom": meas.get("domain") or "CoreValidation",
                    "val": meas.get("value"),
                    "unc": meas.get("uncertainty"),
                    "bk": bd["kind"],
                    "blo": round(bd["lo"], 12) if bd["lo"] is not None else None,
                    "bhi": round(bd["hi"], 12) if bd["hi"] is not None else None,
                    "containment_mode": c_mode,
                    "padding_ratio": pad_ratio,
                    "prior_regime": prior_regime,
                    "prior_regime_audit": prior_audit,
                }
            )
    _check_registry_length(omn_src, "bandRegistry", len(band_rows))

    # 4. All rawValidationRegistry E4 discharges
    raw_rows: list[dict[str, Any]] = []
    raw_m = re.search(
        r"def rawValidationRegistry\s*:\s*List [^\n]+:=\s*\[(.*?)\]",
        omn_src,
        re.DOTALL,
    )
    if raw_m:
        for item in raw_m.group(1).split(","):
            sym = item.strip()
            if not sym:
                continue
            info = idx["raw_discharges"].get(sym) or idx["raw_discharges"].get(sym.split(".")[-1])
            if not info:
                raise ValueError(f"rawValidationRegistry entry {sym}: definition not found")
            if info["zero_bundled_raw_data"] is not True:
                raise ValueError(
                    f"rawValidationRegistry entry {sym}: no provenance with zeroBundledRawData := true found"
                )
            raw_rows.append(
                {
                    "id": sym,
                    "module": info["module"],
                    "etier": 4,
                    "causal_status": info["causal_status"],
                    "n_trials": info.get("n_trials"),
                    "k_wins": info.get("k_wins"),
                    "fixed_horizon_p_bound": info.get("fixed_horizon_p_bound"),
                    "anytime_ville_p_bound": info.get("anytime_ville_p_bound"),
                    "kernel_scope": info["kernel_scope"],
                    "off_kernel_scope": info["off_kernel_scope"],
                }
            )
    _check_registry_length(omn_src, "rawValidationRegistry", len(raw_rows))

    return {
        "predictions": pred_rows,
        "refutations": ref_rows,
        "bands": band_rows,
        "raw_discharges": raw_rows,
    }


# ---------------------------------------------------------------------------
# Three-Shard Builder (`lab-v2.json`, `lab-omnibus.json`, `lab-campaigns.json`)
# ---------------------------------------------------------------------------
def _detect_git_sha(repo: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = proc.stdout.strip().lower()
        if proc.returncode == 0 and len(sha) == 40:
            return sha
    except Exception:
        pass
    return ""


def _build_campaigns_catalog(raw_discharges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the 5 Colab-GPU campaigns (`C1-C5` with `C3a`/`C3b` split) with honest 4-tuples."""
    return [
        {
            "id": "C1",
            "wave": "W2",
            "title": "NIST Shalm 2015 / Bierhorst 2018 Photonic Bell E4",
            "sku": "cpu-highram+l4",
            "cu_budget": 0.30,
            "gate": "G2+G3",
            "spdx_tier": SPDX_TIER_CC0,
            "spdx_label": "17 U.S.C. § 105 (zeroBundledRawData=true)",
            "etier": 4,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Init-only Bell16Outcome + fastPow2 + 4+4 normalize128Hi/Lo K=1 holdout Ville e-process (<450 KB gz, <250 ms Wasm32)",
            "off_kernel_scope": "None (100% raw integer click/setting count reduction; 01_11 quarantined strictly for PEF calibration; 03_31 blocked)",
            "targets": ["02_54", "03_43_afterfixingModeLocking", "19_45_nolightconeshift", "17_04_completeblind"],
            "raw_discharges_linked": [r["id"] for r in raw_discharges],
        },
        {
            "id": "C2",
            "wave": "W3",
            "title": "LVK GW250114 & O4 GWTC-4.0 Spinning Kerr Area & Ringdown",
            "sku": "a100/h100-fp64",
            "cu_budget": 4.50,
            "gate": "G6",
            "spdx_tier": SPDX_TIER_CC_BY_4,
            "spdx_label": "CC0-1.0 strain / MIT TGR / CC-BY-4.0 PE (runtime-only)",
            "etier": 5,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Exact spinning A_Kerr(M,chi) inequality & Malmquist P_det reweighting witness (rejecting full-IMR & M^2 proxies)",
            "off_kernel_scope": "FP64 A100/H100 disjoint inspiral vs t0-swept post-transient ringdown Toeplitz HMC & O4b concordance check",
            "targets": ["GW250114_082203-v1", "Zenodo-17018009", "Zenodo-17602505", "Zenodo-16740117"],
        },
        {
            "id": "C3a",
            "wave": "W2",
            "title": "CERN CC0 CMS Run 2 DoubleMuon NanoAODv9 LEE & u1_b_minus_l",
            "sku": "cpu-highram",
            "cu_budget": 1.00,
            "gate": "G4",
            "spdx_tier": SPDX_TIER_CC0,
            "spdx_label": "CC0-1.0 CERN Open Data (4x native xrdcp, /tmp eviction)",
            "etier": 4,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Gross-Vitells Euler-characteristic LEE bound & rational Poisson/CL_s bin exclusion for u1_b_minus_l (u1_lmu_ltau stays HOLD)",
            "off_kernel_scope": "None (100% raw CC0 dimuon count reduction via 4-worker root://eospublic.cern.ch:1094)",
            "targets": ["CMS-recid-30522", "CMS-recid-30555"],
        },
        {
            "id": "C3b",
            "wave": "W2",
            "title": "CMS 138 fb^-1 t-Channel Leptoquarks (S3/U1, HEPData ins2904423)",
            "sku": "l4",
            "cu_budget": 0.50,
            "gate": "G1-Human",
            "spdx_tier": SPDX_TIER_CC_BY_4,
            "spdx_label": "Human interactive download + SHA-256/ATTRIBUTION.json pin (0 Turnstile bypass)",
            "etier": 5,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Pure-Init Class A TheoryCert exclusion certificate for 5 TeV S3/U1 leptoquarks",
            "off_kernel_scope": "Off-kernel L4 pyhf HistFactory profile-likelihood optimization (class_c_empirical_unverified_by_kernel)",
            "targets": ["HEPData-ins2904423", "arXiv:2503.20023"],
        },
        {
            "id": "C4",
            "wave": "W3",
            "title": "Joint FP64 JAX Cosmology & Delta M_zp-Conditioned Ellipsoids",
            "sku": "cpu-highram+a100/h100-fp64",
            "cu_budget": 3.00,
            "gate": "G6",
            "spdx_tier": SPDX_TIER_SPDX_NULL,
            "spdx_label": "MIT candl-like/Union3 + Apache-2.0 BlackJAX + CC-BY-4.0 DESI/ACT (/tmp-only wiped spdx=null SNIa)",
            "etier": 5,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Typed (z_bin, ObservableTag) BAO matching (catching z=2.33 transpose) + rational LDL^T Delta M_zp ellipsoid disjointness",
            "off_kernel_scope": "CPU CLASS + FP64 A100/H100 BlackJAX NSS nested sampling & anesthetic d_G (class_c_empirical_unverified_by_kernel)",
            "targets": ["ACT_DR6_TTTEEE", "DESI-Y3-BAO", "Union3-v1.0.1"],
        },
        {
            "id": "C5",
            "wave": "W2",
            "title": "Multi-Qubit QPU Shot Archives, DiamondSDP & Lieb-Robinson Bounds",
            "sku": "l4",
            "cu_budget": 0.70,
            "gate": "G7-Lean",
            "spdx_tier": SPDX_TIER_CC_BY_4,
            "spdx_label": "6x CC-BY-4.0 Zenodo QPU archives (runtime-only; 0 B in PhysProof/R2)",
            "etier": 5,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "O(1) rational dual-SDP witness (DiamondSDP) + Lieb-Robinson decay + finite-shot concentration slack eps(N,delta)",
            "off_kernel_scope": "Off-kernel L4 classical shadow/bitstring tomography over 6 CC-BY-4.0 archives (QuEra preSequence masked)",
            "targets": [
                "Zenodo-20768087",
                "Zenodo-17817109",
                "Zenodo-23683180",
                "Zenodo-14641262",
                "Zenodo-23339851",
                "Zenodo-24031814",
            ],
        },
    ]


def _build_bridges_catalog() -> list[dict[str, Any]]:
    """Build the 4 Cross-Domain Measure Bridges (`B1-B4`)."""
    return [
        {
            "id": "B1",
            "wave": "W1",
            "gate": "G8",
            "title": "Fine-Structure Constant (alpha) 4-Way Bridge",
            "headline": "5.49 sigma Rb-87 vs Cs-133 recoil clash; <0.44 sigma AKN19/24 vs Volkov24 5-loop QED dual branch; 24 ppb NIST QHE & PSI Mu-MASS 2S-2P",
            "etier": BRIDGE_TARGET_ETIER,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "AlphaFourWayBridge dual-branch 5-loop QED (AHKN19/Volkov24/AHKN24 Set V) + 24 ppb NIST-1998 QHE + PSI Mu-MASS 2S-2P Lamb shift",
            "off_kernel_scope": "Published Morel Rb-87, Parker Cs-133, Fan electron g-2, NIST calculable-capacitor QHE & PSI Mu-MASS measurements",
        },
        {
            "id": "B2",
            "wave": "W1",
            "gate": "G8",
            "title": "CKM First-Row Unitarity & Neutron Lifetime Bridge",
            "headline": ">4.3 sigma UCNtau bottle (877.75 s) vs NIST beam (887.7 s) tau_n tension; exact Delta_R^V-cancelling superallowed ratio",
            "etier": BRIDGE_TARGET_ETIER,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Exact Delta_R^V/G_F/K-cancelling neutron-to-0+ superallowed ratio identity enforcing ln(2) lifetime convention & beam refutation",
            "off_kernel_scope": "Published UCNtau, PERKEO III, NIST beam, Hardy-Towner 2020 & Ma et al. Lattice QCD inner-RC measurements",
        },
        {
            "id": "B3",
            "wave": "W1",
            "gate": "GW0",
            "title": "Kerr Black-Hole Horizon, Ringdown & Shadow Bridge (8.02 Mass / 16 Curvature Decades)",
            "headline": "GW250114 (62.7 M_sun) to Sgr A* & M87* (6.5e9 M_sun) with Leaver l=m=2 QNM & GRMHD alpha_1 in [1.06, 1.15]",
            "etier": BRIDGE_TARGET_ETIER,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "Exact 8.02 mass / 16 curvature decades + Leaver 1985 QNM enclosures + GW250114 Schwarzschild refutation + GRMHD alpha_1 calibration",
            "off_kernel_scope": "LVK GW250114 & EHT Sgr A* / M87* 230 GHz published ringdown & shadow measurements",
        },
        {
            "id": "B4",
            "wave": "W1+W3",
            "gate": "G6",
            "title": "Early- vs. Late-Universe Expansion & Growth Bridge",
            "headline": "4.29 sigma P-ACT-LB2 (68.43+/-0.27) vs SH0ES (73.04+/-1.04) H_0; KiDS-Legacy S_8 concordance; Efstathiou -0.0360+/-0.0080 mag & DESI DR2 LDL^T",
            "etier": BRIDGE_TARGET_ETIER,
            "causal_status": "RetrospectiveCanonical",
            "kernel_scope": "FLRW E(z)^2>0, physical Etherington reciprocity, BAO (H_0,r_d) invariance, DESI DR2 Lya swap guard, KiDS S_8 concordance & rational LDL^T bounds",
            "off_kernel_scope": "ACT DR6 P-ACT-LB2, CCHP JWST 2024, KiDS-Legacy, DESI DR2, Efstathiou SNe & Wave 3 BlackJAX NSS posterior covariance",
        },
    ]


BRIDGE_PENDING_LABEL = "W1 · LEAN PENDING · ILLUSTRATIVE UI PREVIEW (not kernel-checked)"
BRIDGE_MERGED_LABEL = "etier=3 (E3 · FORMAL BRIDGE)"
BRIDGE_TARGET_ETIER = 3

# Canonical Wave 1 Measure Bridge Lean specifications verified directly against PhysProof source.
_BRIDGE_LEAN_SPECS: dict[str, dict[str, Any]] = {
    "B1": {
        "rel_path": "PhysProof/Validation/ParticlePhysics/AlphaFourWayBridge.lean",
        "module": "PhysProof.Validation.ParticlePhysics.AlphaFourWayBridge",
        "verdict": "alpha_four_way_bridge_verdict",
        "theorems": [
            "PhysProof.AlphaFourWayBridge.alpha_four_way_bridge_verdict",
            "PhysProof.AlphaFourWayBridge.five_loop_branch_resolves_recoil_clash_refuted",
            "PhysProof.AlphaFourWayBridge.qheCalculableCapacitorAlphaTest_consistent",
            "PhysProof.AlphaFourWayBridge.muoniumLambShiftTest_consistent",
            "PhysProof.AlphaFourWayBridge.muonium_lamb_inconsistent_with_hydrogen_band",
        ],
    },
    "B2": {
        "rel_path": "PhysProof/Validation/ParticlePhysics/VudNeutronSuperallowedRatio.lean",
        "module": "PhysProof.Validation.ParticlePhysics.VudNeutronSuperallowedRatio",
        "verdict": "vud_neutron_superallowed_bridge_verdict",
        "theorems": [
            "PhysProof.VudNeutronSuperallowedRatio.vud_neutron_superallowed_bridge_verdict",
            "PhysProof.VudNeutronSuperallowedRatio.vud_ratio_cancels_inner_rc",
            "PhysProof.VudNeutronSuperallowedRatio.bottle_restores_superallowed_vud_beam_does_not",
            "PhysProof.VudNeutronSuperallowedRatio.beam_lifetime_restores_superallowed_vud_refuted",
            "PhysProof.VudNeutronSuperallowedRatio.ucnTauBottleLifetimeTest_consistent",
        ],
    },
    "B3": {
        "rel_path": "PhysProof/Validation/CosmologyGravity/KerrRingdownShadowBridge.lean",
        "module": "PhysProof.Validation.CosmologyGravity.KerrRingdownShadowBridge",
        "verdict": "kerr_ringdown_shadow_bridge_verdict",
        "theorems": [
            "PhysProof.KerrRingdownShadowBridge.kerr_ringdown_shadow_bridge_verdict",
            "PhysProof.KerrRingdownShadowBridge.m87_to_gw250114_mass_ratio_eight_decades",
            "PhysProof.KerrRingdownShadowBridge.nine_mass_decade_bridge_refuted",
            "PhysProof.KerrRingdownShadowBridge.gw250114_tau_refutes_schwarzschild_band",
            "PhysProof.KerrRingdownShadowBridge.sgra_shadow_resolves_kerr_spin_refuted",
        ],
    },
    "B4": {
        "rel_path": "PhysProof/Validation/CosmologyGravity/ExpansionGrowthBridge.lean",
        "module": "PhysProof.Validation.CosmologyGravity.ExpansionGrowthBridge",
        "verdict": "expansion_growth_bridge_verdict",
        "theorems": [
            "PhysProof.ExpansionGrowthBridge.expansion_growth_bridge_verdict",
            "PhysProof.ExpansionGrowthBridge.etherington_duality",
            "PhysProof.ExpansionGrowthBridge.desi_dr2_lya_dm_dh_swap_refuted",
            "PhysProof.ExpansionGrowthBridge.desi_desy5_w0wa_excludes_lcdm_for_any_pd_correlation",
            "PhysProof.ExpansionGrowthBridge.s8_act_kids_concordance",
            "PhysProof.ExpansionGrowthBridge.efstathiou_des5y_lowz_offset_dark_energy_systematics",
        ],
    },
}


def _detect_landed_bridges(physproof_repo: Path) -> dict[str, dict[str, Any]]:
    """Inspect `physproof_repo` to discover genuinely merged B1-B4 Lean modules and theorems."""
    all_lean_path = physproof_repo / "PhysProof" / "All.lean"
    all_lean_text = (
        all_lean_path.read_text(encoding="utf-8", errors="replace")
        if all_lean_path.is_file()
        else None
    )
    detected: dict[str, dict[str, Any]] = {}
    for bid, spec in _BRIDGE_LEAN_SPECS.items():
        lean_file = physproof_repo / spec["rel_path"]
        if not lean_file.is_file():
            continue
        if all_lean_text is not None and f"import {spec['module']}" not in all_lean_text:
            continue
        src = lean_file.read_text(encoding="utf-8", errors="replace")
        declared = set(re.findall(r"^theorem\s+([A-Za-z0-9_]+)", src, re.M))
        if spec["verdict"] not in declared:
            continue
        if f"assert_pure_kernel" not in src:
            continue
        present_thms = [
            fq for fq in spec["theorems"] if fq.rsplit(".", 1)[-1] in declared
        ]
        if not present_thms:
            continue
        detected[bid] = {
            "lean_modules": [spec["module"]],
            "theorems": present_thms,
            "theorem_count": len(declared),
        }
    return detected


def _mark_planned_status(
    campaigns: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    *,
    run_receipts: dict[str, str] | None = None,
    landed_bridges: dict[str, list[str]] | None = None,
    detected_bridges: dict[str, dict[str, Any]] | None = None,
    campaign_metadata: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Separate target tiers from achieved tiers so nothing un-run or un-merged renders as achieved."""
    receipts = run_receipts or {}
    manual_landed = landed_bridges or {}
    auto_landed = detected_bridges or {}
    meta_by_id = campaign_metadata or {}
    for bid, mods in manual_landed.items():
        found = (auto_landed.get(bid) or {}).get("lean_modules", [])
        missing = [m for m in mods if m not in found]
        if missing:
            raise ValueError(f"bridge {bid}: {missing} not found as a merged bridge module in the PhysProof repository")
    for c in campaigns:
        target = int(c["etier"])
        receipt = receipts.get(c["id"])
        meta = meta_by_id.get(c["id"]) or {}
        wave_slug = str(c["wave"]).lower().replace("+", "_")
        c["target_etier"] = target
        c["achieved_etier"] = target if receipt else None
        c["run_receipt"] = receipt
        # Only populate attestation_receipt when an actual Ed25519 signature is supplied
        c["attestation_receipt"] = meta.get("ed25519_attestation_receipt") if receipt else None
        if receipt:
            c["status"] = "VERIFIED"
            c["display_label"] = f"etier={target}"
        elif meta.get("gated_status"):
            c["status"] = str(meta["gated_status"])
            c["display_label"] = f"TARGET etier={target} · {c['status']} (no run receipt yet)"
        else:
            c["status"] = f"planned_{wave_slug}"
            c["display_label"] = f"TARGET etier={target} · PLANNED {c['wave']} (no run receipt yet)"
        for opt_k in (
            "sku",
            "fp64_hardware",
            "gpu_fallback_reason",
            "off_kernel_scope",
            "merkle_root",
            "cu_spent",
            "lean_module",
            "lean_modules",
            "proof_key",
            "proof_keys",
            "wasm_proofs",
            "headline_metrics",
        ):
            if opt_k in meta and meta[opt_k] is not None:
                c[opt_k] = meta[opt_k]
        if not receipt:
            c["kernel_scope"] = "PLANNED: " + c["kernel_scope"]
    for b in bridges:
        auto = auto_landed.get(b["id"])
        if auto:
            modules = list(auto["lean_modules"])
            theorems = list(auto["theorems"])
            thm_count = int(auto["theorem_count"])
        else:
            modules = []
            theorems = []
            thm_count = 0
        merged = bool(modules and theorems)
        b["target_etier"] = BRIDGE_TARGET_ETIER
        b["achieved_etier"] = BRIDGE_TARGET_ETIER if merged else None
        b["kernel_checked"] = merged
        b["lean_status"] = "merged" if merged else "pending"
        b["lean_modules"] = modules
        b["theorems"] = theorems
        b["theorem_count"] = thm_count
        b["status"] = "merged_w1" if merged else "planned_w1"
        b["display_label"] = BRIDGE_MERGED_LABEL if merged else BRIDGE_PENDING_LABEL
        b["negative_controls_status"] = "landed" if merged else "planned"
        if not merged:
            b["kernel_scope"] = "PLANNED: " + b["kernel_scope"]


def build_three_lab_v2_shards(
    physproof_repo: Path,
    *,
    physproof_sha: str | None = None,
    generated_utc: str = "2026-12-14T03:00:00Z",
    run_receipts: dict[str, str] | None = None,
    landed_bridges: dict[str, list[str]] | None = None,
    campaign_metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build and budget-validate `lab-v2.json`, `lab-omnibus.json`, and `lab-campaigns.json`."""
    extracted = extract_omnibus_data(physproof_repo)
    preds = extracted["predictions"]
    refs = extracted["refutations"]
    bands = extracted["bands"]
    raws = extracted["raw_discharges"]
    sha = (physproof_sha or _detect_git_sha(physproof_repo)).strip().lower()[:40]

    # Compute summary telemetry for lab-v2.json
    domain_counts: dict[str, int] = {}
    prior_regime_counts: dict[str, int] = {}
    containment_counts: dict[str, int] = {}
    padded_gt_10x = 0
    for p in preds:
        domain_counts[p["dom"]] = domain_counts.get(p["dom"], 0) + 1
        prior_regime_counts[p["prior_regime"]] = prior_regime_counts.get(p["prior_regime"], 0) + 1
        containment_counts[p["containment_mode"]] = containment_counts.get(p["containment_mode"], 0) + 1
        if p["padding_ratio"] is not None and p["padding_ratio"] > 10.0:
            padded_gt_10x += 1

    campaigns = _build_campaigns_catalog(raws)
    bridges = _build_bridges_catalog()
    detected_bridges = _detect_landed_bridges(physproof_repo)
    _mark_planned_status(
        campaigns,
        bridges,
        run_receipts=run_receipts,
        landed_bridges=landed_bridges,
        detected_bridges=detected_bridges,
        campaign_metadata=campaign_metadata,
    )

    # Shard 2: /data/lab-omnibus.json (<= 65 KB gz)
    lab_omnibus: dict[str, Any] = {
        "schema": SCHEMA_LAB_OMNIBUS,
        "version": "1.0.0",
        "generated_utc": generated_utc,
        "physproof_sha": sha,
        "counts": {
            "predictions": len(preds),
            "refutations": len(refs),
            "bands": len(bands),
            "raw_discharges": len(raws),
            "padded_gt_10x": padded_gt_10x,
        },
        "predictions": preds,
        "refutations": refs,
        "bands": bands,
        "raw_discharges": raws,
    }
    omn_raw, omn_gz = validate_r2_lab_payload("head/lab-omnibus.json", lab_omnibus)

    # Shard 3: /data/lab-campaigns.json (<= 25 KB gz)
    lab_campaigns: dict[str, Any] = {
        "schema": SCHEMA_LAB_CAMPAIGNS,
        "version": "1.0.0",
        "generated_utc": generated_utc,
        "charter_id": "CNL-20261214-15F6",
        "physproof_sha": sha,
        "lane_b_budget": {
            "per_run_cap_cu": 15.0,
            "daily_cap_cu": 25.0,
            "program_cap_cu": 40.0,
            "reserve_floor_cu": 3500.0,
            "daytime_local_gpu_ban": "07:00-01:00",
            "gpu_ttl_minutes": 90,
            "cpu_ttl_minutes": 120,
        },
        "spdx_firewall": {
            "cc0_public_domain": SPDX_TIER_CC0,
            "permissive_runtime": SPDX_TIER_PERMISSIVE,
            "cc_by_4_runtime_only": SPDX_TIER_CC_BY_4,
            "spdx_null_ephemeral_tmp_only": SPDX_TIER_SPDX_NULL,
            "zero_non_cc0_in_physproof_and_r2": True,
        },
        "campaigns": campaigns,
        "bridges": bridges,
        "raw_e4_discharges": raws,
    }
    camp_raw, camp_gz = validate_r2_lab_payload("head/lab-campaigns.json", lab_campaigns)

    # Shard 1: /data/lab-v2.json (<= 36 KB gz)
    lab_v2: dict[str, Any] = {
        "schema": SCHEMA_LAB_V2,
        "version": "2.0.0",
        "generated_utc": generated_utc,
        "charter_id": "CNL-20261214-15F6",
        "physproof_sha": sha,
        "provenance": {
            "zero_bundled_raw_data": True,
            "cold_boot_delta_bytes": 0,
            "pplg_v3_abi_drift_bytes": 0,
        },
        "lenses": [
            {"id": "campaigns", "label": "Campaigns E4/E3.5", "shard": "/lab-campaigns.json"},
            {"id": "bridges", "label": "4 Measure Bridges", "shard": "/lab-campaigns.json"},
            {"id": "omnibus", "label": "Omnibus Ledger", "shard": "/lab-omnibus.json"},
            {"id": "micro_labs", "label": "Foundational Micro-Labs", "shard": "/lab-pi.json"},
            {"id": "telemetry", "label": "Colab GPU Telemetry", "shard": "/lab-quest.json"},
        ],
        "omnibus_summary": {
            "predictions_count": len(preds),
            "refutations_count": len(refs),
            "bands_count": len(bands),
            "raw_e4_count": len(raws),
            "padded_gt_10x_count": padded_gt_10x,
            "domains": dict(sorted(domain_counts.items())),
            "prior_regimes": dict(sorted(prior_regime_counts.items())),
            "containment_modes": dict(sorted(containment_counts.items())),
        },
        "shards": {
            "lab_omnibus": {
                "url": "/lab-omnibus.json",
                "raw_bytes": len(omn_raw),
                "gz_bytes": omn_gz,
                "sha256": hashlib.sha256(omn_raw).hexdigest(),
            },
            "lab_campaigns": {
                "url": "/lab-campaigns.json",
                "raw_bytes": len(camp_raw),
                "gz_bytes": camp_gz,
                "sha256": hashlib.sha256(camp_raw).hexdigest(),
            },
        },
        "campaign_cards": [
            {
                "id": c["id"],
                "wave": c["wave"],
                "title": c["title"],
                "cu_budget": c["cu_budget"],
                "etier": c["etier"],
                "target_etier": c["target_etier"],
                "achieved_etier": c["achieved_etier"],
                "status": c["status"],
                "display_label": c["display_label"],
                "run_receipt": c["run_receipt"],
                "attestation_receipt": c["attestation_receipt"],
                "causal_status": c["causal_status"],
                "gate": c["gate"],
                **{
                    k: c[k]
                    for k in (
                        "sku",
                        "fp64_hardware",
                        "gpu_fallback_reason",
                        "merkle_root",
                        "cu_spent",
                        "lean_module",
                        "lean_modules",
                        "proof_key",
                        "proof_keys",
                        "wasm_proofs",
                    )
                    if k in c
                },
            }
            for c in campaigns
        ],
        "bridge_cards": [
            {
                "id": b["id"],
                "wave": b["wave"],
                "title": b["title"],
                "headline": b["headline"],
                "etier": b["etier"],
                "target_etier": b["target_etier"],
                "achieved_etier": b["achieved_etier"],
                "status": b["status"],
                "lean_status": b["lean_status"],
                "display_label": b["display_label"],
                "kernel_checked": b["kernel_checked"],
                "lean_modules": b["lean_modules"],
                "theorems": b["theorems"],
                "theorem_count": b["theorem_count"],
                "negative_controls_status": b["negative_controls_status"],
                "causal_status": b["causal_status"],
                "gate": b["gate"],
            }
            for b in bridges
        ],
    }
    v2_raw, v2_gz = validate_r2_lab_payload("head/lab-v2.json", lab_v2)

    return {
        "lab_v2": lab_v2,
        "lab_omnibus": lab_omnibus,
        "lab_campaigns": lab_campaigns,
        "metrics": {
            "lab_v2_raw_bytes": len(v2_raw),
            "lab_v2_gz_bytes": v2_gz,
            "lab_v2_budget_gz": MAX_LAB_V2_GZ_BYTES,
            "lab_omnibus_raw_bytes": len(omn_raw),
            "lab_omnibus_gz_bytes": omn_gz,
            "lab_omnibus_budget_gz": MAX_LAB_OMNIBUS_GZ_BYTES,
            "lab_campaigns_raw_bytes": len(camp_raw),
            "lab_campaigns_gz_bytes": camp_gz,
            "lab_campaigns_budget_gz": MAX_LAB_CAMPAIGNS_GZ_BYTES,
            "counts": lab_omnibus["counts"],
        },
    }


def emit_three_lab_v2_shards(
    *,
    physproof_repo: Path,
    out_dir: Path,
    physproof_sha: str | None = None,
    generated_utc: str = "2026-12-14T03:00:00Z",
    run_receipts: dict[str, str] | None = None,
    landed_bridges: dict[str, list[str]] | None = None,
    campaign_metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract and write `lab-v2.json`, `lab-omnibus.json`, and `lab-campaigns.json`."""
    bundle = build_three_lab_v2_shards(
        physproof_repo,
        physproof_sha=physproof_sha,
        generated_utc=generated_utc,
        run_receipts=run_receipts,
        landed_bridges=landed_bridges,
        campaign_metadata=campaign_metadata,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # No trailing newline: the sha256 and sizes in lab-v2.json are those of exactly these bytes.
    for fname, key in (
        ("lab-v2.json", "lab_v2"),
        ("lab-omnibus.json", "lab_omnibus"),
        ("lab-campaigns.json", "lab_campaigns"),
    ):
        text = json.dumps(bundle[key], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        assert_zero_pii(text, context=fname)
        (out_dir / fname).write_text(text, encoding="utf-8", newline="\n")
    return bundle["metrics"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Omnibus.lean -> 3-shard #lab v2 JSON emitter"
    )
    parser.add_argument("--physproof-repo", required=True, help="Path to PhysProof repository")
    parser.add_argument("--out-dir", required=True, help="Directory to write lab-{v2,omnibus,campaigns}.json")
    parser.add_argument("--physproof-sha", default=None, help="Optional 40-char PhysProof commit SHA")
    parser.add_argument("--generated-utc", default="2026-12-14T03:00:00Z")
    parser.add_argument(
        "--run-receipt",
        action="append",
        default=[],
        metavar="CAMPAIGN=RECEIPT",
        help="Mark a campaign achieved only with a real run receipt (repeatable)",
    )
    parser.add_argument(
        "--landed-bridge",
        action="append",
        default=[],
        metavar="BRIDGE=LEAN_MODULE",
        help="Stop with an error unless this bridge's Lean module is merged in the PhysProof repository (repeatable)",
    )
    parser.add_argument(
        "--campaign-meta-json",
        default=None,
        help="Optional JSON file mapping campaign IDs to verified merkle_root, cu_spent, lean_module, proof_key, gated_status",
    )
    args = parser.parse_args(argv)

    receipts: dict[str, str] = {}
    for item in args.run_receipt:
        key, sep, val = item.partition("=")
        if not sep or not key.strip() or not val.strip():
            parser.error(f"--run-receipt expects CAMPAIGN=RECEIPT, got {item!r}")
        receipts[key.strip()] = val.strip()
    landed: dict[str, list[str]] = {}
    for item in args.landed_bridge:
        key, sep, val = item.partition("=")
        if not sep or not key.strip() or not val.strip():
            parser.error(f"--landed-bridge expects BRIDGE=LEAN_MODULE, got {item!r}")
        landed.setdefault(key.strip(), []).append(val.strip())
    camp_meta: dict[str, dict[str, Any]] | None = None
    if args.campaign_meta_json:
        camp_meta = json.loads(Path(args.campaign_meta_json).read_text(encoding="utf-8"))

    metrics = emit_three_lab_v2_shards(
        physproof_repo=Path(args.physproof_repo).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        physproof_sha=args.physproof_sha,
        generated_utc=args.generated_utc,
        run_receipts=receipts,
        landed_bridges=landed,
        campaign_metadata=camp_meta,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
