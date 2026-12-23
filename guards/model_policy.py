#!/usr/bin/env python3
"""Constitutional Model-Floor Policy Gate (`guards.model_policy`).

Mechanically enforces the PhysProof Constitutional Model Floor (`M#11633`, amended):
  1. Proving, Coding, Swarms & Blind Audits (`run_scope="standard"`):
     MUST use `Gemini Neon` (`XHigh` [default] | `High` | `Medium` | `Low` |
     `Orchestrator (Neon)`).
  2. Research, Reconnaissance & Planning (`run_scope="research"`):
     Allows `Gemini Carbon` (`High` [default] | `Medium` | `Low` |
     `Orchestrator (Carbon)`) as well as `Gemini Neon`. `Carbon` is strictly
     rejected in `standard` and `corpus_module_swarm` scopes.
  3. Broad All-Module Corpus Sweeps (`run_scope="corpus_module_swarm"`):
     `Gemini Helium` (`High` | `XHigh` | `Medium` | `Low`) is permitted ONLY
     for broad corpus-wide / every-module swarm runs with `target_module_count >= 50`.
  4. Unconditionally Hard-Banned Across All Scopes (`0` exceptions):
     `Argon` (`Gemini 4 Argon`), `Flash` (`flash`, `flash_lite`, `Gemini *-Flash`),
     `Hydrogen`, ambiguous/unverified aliases (`""`, `"inherit"`, `"default"`,
     `"auto"`, `"pro"`), and active 7B open-weights provers (permitted strictly
     when `legacy_offline_fixture_only=True` inside offline historical regression
     fixtures).

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import re
import sys
from typing import Any

POLICY_SCHEMA_VERSION = "physproof-model-policy/v1"
DEFAULT_PHYSPROOF_MODEL = "Gemini Neon (XHigh)"
DEFAULT_RESEARCH_MODEL = "Gemini Carbon (High)"
MIN_CORPUS_SWARM_MODULES = 50
ALLOWED_RUN_SCOPES: frozenset[str] = frozenset({"standard", "research", "corpus_module_swarm"})

_AMBIGUOUS_ALIASES: frozenset[str] = frozenset(
    {"", "inherit", "default", "auto", "none", "null", "pro", "standard"}
)

_FLASH_BAN_RE = re.compile(r"\bflash(?:\s+lite)?\b")
_ARGON_BAN_RE = re.compile(r"\bargon\b")
_SUB_NEON_GENERAL_RE = re.compile(r"\bhydrogen\b")
_OPEN_WEIGHTS_SUB_NEON_RE = re.compile(
    r"\b(?:deepseek\s+prover|kimina\s+prover|goedel\s+prover|qwen2\s*5?\s*coder|qwen|llama|mistral|7b|8b|3b|1\s*5b)\b"
)

_ORCHESTRATOR_NEON_RE = re.compile(r"^orchestrator\s+neon$")
_ORCHESTRATOR_CARBON_RE = re.compile(r"^orchestrator\s+carbon$")
_NEON_SPEC_RE = re.compile(
    r"^(?:gemini\s+(?:4\s+)?)?neon(?:\s+(low|medium|high|xhigh|extra(?:\s+high)?))?$"
)
_CARBON_SPEC_RE = re.compile(
    r"^(?:gemini\s+(?:4\s+)?)?carbon(?:\s+(low|medium|high))?$"
)
_HELIUM_SPEC_RE = re.compile(
    r"^(?:gemini\s+(?:4\s+)?)?helium(?:\s+(low|medium|high|xhigh|extra(?:\s+high)?))?$"
)

_TIER_CANONICAL_LABEL: dict[str, tuple[str, str]] = {
    "low": ("low", "Low"),
    "medium": ("medium", "Medium"),
    "high": ("high", "High"),
    "xhigh": ("xhigh", "XHigh"),
    "extra": ("xhigh", "XHigh"),
    "extra high": ("xhigh", "XHigh"),
}


class ModelPolicyViolationError(ValueError):
    """Fail-closed exception raised when a model violates the PhysProof Neon floor."""

    def __init__(self, message: str, *, reason_code: str, model_id: str = "") -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.model_id = model_id


@dataclass(frozen=True)
class CanonicalModelSpec:
    raw_model_id: str
    canonical_id: str
    family: str  # "neon" | "helium" | "legacy_offline_fixture"
    tier: str  # "low" | "medium" | "high" | "xhigh" | "orchestrator" | "legacy_fixture"
    run_scope: str
    target_module_count: int
    is_corpus_swarm_exception: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_model_id(raw: str) -> str:
    """Lowercase and normalize punctuation/separators into single spaces."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def assert_physproof_model_allowed(
    model_id: str,
    *,
    run_scope: str = "standard",
    target_module_count: int = 1,
    legacy_offline_fixture_only: bool = False,
) -> CanonicalModelSpec:
    """Validate and canonicalize `model_id` against the PhysProof Neon model floor.

    Raises `ModelPolicyViolationError` fail-closed on any violation.
    """
    if run_scope not in ALLOWED_RUN_SCOPES:
        raise ModelPolicyViolationError(
            f"Unsupported run_scope={run_scope!r}; expected one of {sorted(ALLOWED_RUN_SCOPES)}.",
            reason_code="invalid_run_scope",
            model_id=str(model_id),
        )
    if isinstance(target_module_count, bool) or not isinstance(target_module_count, int) or target_module_count < 1:
        raise ModelPolicyViolationError(
            f"Invalid target_module_count={target_module_count!r}; must be a positive integer.",
            reason_code="invalid_target_module_count",
            model_id=str(model_id),
        )
    if not isinstance(model_id, str):
        raise ModelPolicyViolationError(
            f"model_id must be a non-empty string (got {type(model_id).__name__}).",
            reason_code="ambiguous_or_blank_model",
            model_id="",
        )

    raw = model_id.strip()
    norm = _normalize_model_id(raw)
    if not raw or norm in _AMBIGUOUS_ALIASES:
        raise ModelPolicyViolationError(
            f"Ambiguous or blank model_id {model_id!r} is forbidden (explicitly specify '{DEFAULT_PHYSPROOF_MODEL}').",
            reason_code="ambiguous_or_blank_model",
            model_id=raw,
        )

    # Explicit hard-ban checks (independently mutation-tested in guards/guard_mutation.py)
    if _FLASH_BAN_RE.search(norm):
        raise ModelPolicyViolationError(
            f"HARD-BANNED model {model_id!r}: Flash / Flash-Lite models are unconditionally forbidden on PhysProof (0 exceptions).",
            reason_code="hard_ban_flash",
            model_id=raw,
        )

    if _ARGON_BAN_RE.search(norm):
        raise ModelPolicyViolationError(
            f"HARD-BANNED model {model_id!r}: Argon models are unconditionally forbidden on PhysProof (0 exceptions).",
            reason_code="hard_ban_argon",
            model_id=raw,
        )

    if _SUB_NEON_GENERAL_RE.search(norm) or (
        not legacy_offline_fixture_only and _OPEN_WEIGHTS_SUB_NEON_RE.search(norm)
    ):
        raise ModelPolicyViolationError(
            f"HARD-BANNED sub-Neon model {model_id!r}: Hydrogen and active 7B open-weights provers are forbidden on PhysProof.",
            reason_code="hard_ban_sub_neon",
            model_id=raw,
        )

    if legacy_offline_fixture_only and _OPEN_WEIGHTS_SUB_NEON_RE.search(norm):
        return CanonicalModelSpec(
            raw_model_id=raw,
            canonical_id=raw,
            family="legacy_offline_fixture",
            tier="legacy_fixture",
            run_scope=run_scope,
            target_module_count=target_module_count,
            is_corpus_swarm_exception=False,
        )

    m_orch_carbon = _ORCHESTRATOR_CARBON_RE.match(norm)
    m_carbon = _CARBON_SPEC_RE.match(norm)
    if m_orch_carbon or m_carbon:
        if run_scope != "research":
            raise ModelPolicyViolationError(
                f"Gemini Carbon ({model_id!r}) is authorized strictly for run_scope='research' "
                f"(got run_scope={run_scope!r}); swarms, coding, and theorem proving require '{DEFAULT_PHYSPROOF_MODEL}'.",
                reason_code="carbon_forbidden_outside_research_scope",
                model_id=raw,
            )
        if m_orch_carbon:
            return CanonicalModelSpec(
                raw_model_id=raw,
                canonical_id="Orchestrator (Carbon)",
                family="carbon",
                tier="orchestrator",
                run_scope=run_scope,
                target_module_count=target_module_count,
                is_corpus_swarm_exception=False,
            )
        assert m_carbon is not None
        raw_ctier = m_carbon.group(1) or "high"
        ctier_key, ctier_label = _TIER_CANONICAL_LABEL[raw_ctier]
        return CanonicalModelSpec(
            raw_model_id=raw,
            canonical_id=f"Gemini Carbon ({ctier_label})",
            family="carbon",
            tier=ctier_key,
            run_scope=run_scope,
            target_module_count=target_module_count,
            is_corpus_swarm_exception=False,
        )

    if _ORCHESTRATOR_NEON_RE.match(norm):
        return CanonicalModelSpec(
            raw_model_id=raw,
            canonical_id="Orchestrator (Neon)",
            family="neon",
            tier="orchestrator",
            run_scope=run_scope,
            target_module_count=target_module_count,
            is_corpus_swarm_exception=False,
        )

    m_neon = _NEON_SPEC_RE.match(norm)
    if m_neon:
        raw_tier = m_neon.group(1) or "xhigh"
        tier_key, tier_label = _TIER_CANONICAL_LABEL[raw_tier]
        return CanonicalModelSpec(
            raw_model_id=raw,
            canonical_id=f"Gemini Neon ({tier_label})",
            family="neon",
            tier=tier_key,
            run_scope=run_scope,
            target_module_count=target_module_count,
            is_corpus_swarm_exception=False,
        )

    m_helium = _HELIUM_SPEC_RE.match(norm)
    if m_helium:
        if run_scope != "corpus_module_swarm":
            raise ModelPolicyViolationError(
                f"Gemini Helium ({model_id!r}) is forbidden in run_scope={run_scope!r}; "
                f"Helium is permitted strictly for run_scope='corpus_module_swarm' with target_module_count >= {MIN_CORPUS_SWARM_MODULES}.",
                reason_code="helium_forbidden_in_standard_scope",
                model_id=raw,
            )
        if target_module_count < MIN_CORPUS_SWARM_MODULES:
            raise ModelPolicyViolationError(
                f"Gemini Helium ({model_id!r}) requires target_module_count >= {MIN_CORPUS_SWARM_MODULES} "
                f"(got {target_module_count}) in corpus_module_swarm scope.",
                reason_code="helium_below_min_modules",
                model_id=raw,
            )
        raw_tier = m_helium.group(1) or "high"
        tier_key, tier_label = _TIER_CANONICAL_LABEL[raw_tier]
        return CanonicalModelSpec(
            raw_model_id=raw,
            canonical_id=f"Gemini Helium ({tier_label})",
            family="helium",
            tier=tier_key,
            run_scope=run_scope,
            target_module_count=target_module_count,
            is_corpus_swarm_exception=True,
        )

    raise ModelPolicyViolationError(
        f"Unrecognized or disallowed model {model_id!r}: PhysProof requires '{DEFAULT_PHYSPROOF_MODEL}' "
        f"('Gemini Carbon' strictly for run_scope='research'; 'Gemini Helium (High|XHigh)' strictly for "
        f"corpus_module_swarm with >= {MIN_CORPUS_SWARM_MODULES} modules).",
        reason_code="unrecognized_model",
        model_id=raw,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PhysProof Constitutional Neon Model-Floor Policy Gate"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_chk = sub.add_parser("check", help="Validate a model identifier against the Neon floor")
    p_chk.add_argument("--model", required=True, help="Model ID or UI label")
    p_chk.add_argument(
        "--scope",
        default="standard",
        choices=sorted(ALLOWED_RUN_SCOPES),
        help="Execution scope",
    )
    p_chk.add_argument(
        "--modules",
        type=int,
        default=1,
        help="Target module count (required >= 50 for Helium corpus_module_swarm)",
    )
    args = parser.parse_args(argv)
    try:
        spec = assert_physproof_model_allowed(
            args.model,
            run_scope=args.scope,
            target_module_count=args.modules,
        )
    except ModelPolicyViolationError as exc:
        print(
            json.dumps(
                {
                    "schema": POLICY_SCHEMA_VERSION,
                    "ok": False,
                    "reason_code": exc.reason_code,
                    "error": str(exc),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "schema": POLICY_SCHEMA_VERSION,
                "ok": True,
                "spec": spec.to_dict(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
