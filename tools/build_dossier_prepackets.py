#!/usr/bin/env python3
"""114-Cone 7-Band Order-Convex Quotient-DAG Static Slicer & Pre-Packet Compiler.

Replaces the legacy cyclic 54-cone partitioner with a strict order-convex quotient-DAG
partition across 7 topological import-depth bands:
  B0=[0], B1=[1..2], B2=[3..5], B3=[6..10], B4=[11..19], B5=[20..37], B6=[38..64]
Every merge `(C_u, C_v)` is forbidden iff `C_u ->^{>=2} C_v` or `C_v ->^{>=2} C_u`
in the quotient DAG, guaranteeing 0 cross-cone cycles (verified by Kahn's sort).

Each authored cone packet combines:
  1. 1-hop `ExportedInterfaceDigestV2` headers + signatures,
  2. Declaration-scoped `2+`-hop transitive `def`/`structure`/`class`/`abbrev`/`inductive`
     body slicing (ancestor theorem/lemma proof terms stripped; zero `sigs[:28]` truncation),
  3. Fail-closed `<= 140,000` estimated token cap and `0` truncated `2+`-hop project defs,
  4. `>32 KB` numeric array / certificate-tree elision paired with deterministic pure-Python
     matrix rank & scale non-degeneracy checks (`Toffoli3Q6DCert`, `Quadrotor6DCert`),
  5. Compact `<95 KB` `412`-endpoint vendor boundary stub digest (`OAI`, `TauCeti`,
     `EllipticPdes`, `PhysProofISA`, `PhysProofSoC`).

Zero third-party dependencies in the core slicer (Python >= 3.10 stdlib only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

_FORGE_ROOT = str(Path(__file__).resolve().parents[1])
if _FORGE_ROOT not in sys.path:
    sys.path.insert(0, _FORGE_ROOT)

from forge.sim_ledger import StratifiedSplit, partition_evolve_heldout
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    CanonicalModelSpec,
    assert_physproof_model_allowed,
)


def validate_corpus_swarm_model(
    model_id: str,
    target_module_count: int,
) -> CanonicalModelSpec:
    """Gate full-corpus dossier/audit cone execution under `run_scope='corpus_module_swarm'`.

    Permits `Gemini Helium` (`High`/`XHigh`) alongside `Gemini Neon` strictly when
    `target_module_count >= 50` (e.g., 1,787+ corpus modules), while hard-banning
    `Flash`, `Argon`, `Carbon`, `Hydrogen`, and unverified `"inherit"`.
    """
    return assert_physproof_model_allowed(
        model_id,
        run_scope="corpus_module_swarm",
        target_module_count=target_module_count,
    )


def build_m0_vacuity_split(
    modules: Sequence[str],
    pillar_by_mod: Mapping[str, str] | None = None,
    *,
    seed: str = "physproof-m0-vacuity-v1",
) -> StratifiedSplit:
    """Stratified 50/50 `X_evolve` (calibration) vs `X_heldout` (blind eval) split for M0 vacuity checks."""
    pmap = pillar_by_mod or {}
    items = [(str(m), str(pmap.get(m, "default"))) for m in modules]
    return partition_evolve_heldout(items, seed=seed)

# --- Constants ---

CANONICAL_PILLARS: tuple[str, ...] = (
    "operator-spectral",     # P1 (0)
    "quantum-info",          # P2 (1)
    "qft-gauge-geometry",    # P3 (2)
    "many-body-condensed",   # P4 (3)
    "classical-pde",         # P5 (4)
    "gravity-holography",    # P6 (5)
    "compute-info-silicon",  # P7 (6)
    "number-theory-zeta",    # P8 (7)
    "empirical-epistemic",   # P9 (8)
)
PILLAR_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(CANONICAL_PILLARS)}


def infer_canonical_pillar(
    mpath: str,
    mod_scopes: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Deterministically map any corpus module to its closed 9-element canonical GUT-PCI pillar (P1..P9)."""
    if mod_scopes:
        for sc in mod_scopes:
            pil = str(sc.get("pillar") or "")
            if pil in PILLAR_TO_IDX:
                return pil
    if mpath.startswith("EllipticPdes.") or mpath.startswith("PhysProof.Mathlib."):
        return "operator-spectral"
    if mpath in ("PhysProof", "PhysProof.All", "PhysProof.Linter") or mpath.startswith(
        ("PhysProof.Validation.", "PhysProof.Util.", "PhysProof.Axioms.")
    ):
        return "empirical-epistemic"
    if mpath.startswith((
        "PhysProof.Foundations.Metatheory.",
        "PhysProof.Foundations.ProofEconomy.",
        "PhysProof.Foundations.Interpretability.",
        "PhysProof.Foundations.Awareness.",
        "PhysProof.Foundations.Cognition.",
    )):
        return "empirical-epistemic"
    if mpath.startswith((
        "PhysProof.ThirdParty.DeepMind.Lean4Lean",
        "PhysProof.ThirdParty.DeepMind.Chaitin",
    )):
        return "empirical-epistemic"
    if mpath.startswith((
        "PhysProof.NumberTheory.",
        "PhysProof.Combinatorics.",
        "PhysProof.ThirdParty.DeepMind.BerryKeatingDilation",
    )) or mpath == "PhysProof.Targets.RiemannHypothesis":
        return "number-theory-zeta"
    if mpath.startswith("PhysProof.Analysis.ComplexAnalysis.") and any(
        k in mpath
        for k in (
            "Hadamard",
            "Residue",
            "Zeta",
            "Rouche",
            "Argument",
            "Phragmen",
            "Jensen",
            "Cartan",
            "BorelCaratheodory",
            "Mertens",
        )
    ):
        return "number-theory-zeta"
    if mpath.startswith((
        "PhysProof.QuantumInfo.",
        "PhysProof.Foundations.QuantumDarwinism.",
        "PhysProof.Foundations.QuantumCrypto.",
        "PhysProof.ThirdParty.DeepMind.PaperLib.InformationTheory",
    )) or any(k in mpath for k in (".QACParity", ".QMA")):
        return "quantum-info"
    if mpath.startswith((
        "PhysProof.Physics.CondensedMatter.",
        "PhysProof.Analysis.CoulombForm.",
        "PhysProof.Computable.",
        "PhysProof.Targets.Grid",
        "PhysProof.ThirdParty.DeepMind.DobrushinSokal",
        "PhysProof.ThirdParty.DeepMind.QuantumSpinKMS",
    )) or mpath.endswith((".FKCRTBridge", ".GridState", ".GridEntropy", ".FermionSineDPP")):
        return "many-body-condensed"
    if mpath.startswith((
        "PhysProof.Physics.Classical.",
        "PhysProof.Targets.NeuralControl.",
        "PhysProof.Foundations.ComputableAnalysis.",
    )) or mpath == "PhysProof.Targets.NeuralVerification":
        return "classical-pde"
    if (
        mpath.startswith((
            "PhysProof.Physics.Gravity.",
            "PhysProof.Physics.Cosmology.",
            "PhysProof.Foundations.Holography.",
            "PhysProof.Foundations.Pregeometry.",
            "PhysProof.Geometry.Riemannian.",
            "PhysProof.ThirdParty.DeepMind.HaPPYPerfectTensor",
            "PhysProof.ThirdParty.DeepMind.QuantumRecurrence",
            "PhysProof.ThirdParty.DeepMind.PaperLib.Geometry.Lorentzian",
        ))
        or mpath
        in (
            "PhysProof.Targets.HolographicEntropy",
            "PhysProof.Targets.HolographicEntropyCone",
            "PhysProof.Targets.PregeometryTarget",
            "PhysProof.Physics.Quantum.JacobsonDerivation",
            "PhysProof.Physics.Quantum.WheelerDeWitt",
            "PhysProof.Physics.Quantum.BekensteinBound",
        )
        or "PageWootters" in mpath
    ):
        return "gravity-holography"
    if mpath.startswith((
        "PhysProof.Foundations.InformationThermodynamics.",
        "PhysProof.Foundations.InformationTheory.",
        "PhysProof.Foundations.AlgorithmicInfo.",
        "PhysProof.Foundations.ConstructorTheory.",
        "PhysProof.ThirdParty.DeepMind.ConstructorTheory",
        "PhysProof.Foundations.Complexity.",
        "PhysProof.Foundations.Computability.",
        "PhysProof.Foundations.ItFromBit.",
        "PhysProof.Wheeler.",
        "PhysProof.Foundations.Probability.",
    )) or mpath in (
        "PhysProof.Foundations.ReversibleComputation",
        "PhysProof.Foundations.BennettReversibility",
        "PhysProof.Foundations.CellularAutomata",
        "PhysProof.Foundations.Convention",
        "PhysProof.Foundations.PhysicalConstants",
        "PhysProof.Foundations.PhysicalConstantsSI",
        "PhysProof.Foundations.TrianglePattern",
        "PhysProof.Foundations.Units",
        "PhysProof.Targets.DigitalPhysicsBootstrap",
        "PhysProof.Targets.ItFromBitBridge",
        "PhysProof.Targets.ItFromBitUAT",
        "PhysProof.Targets.SpectralGapUndecidability",
        "PhysProof.Targets.SpectralGapTilingBridge",
    ):
        return "compute-info-silicon"
    if mpath.startswith("PhysProof.Physics.Quantum."):
        return "quantum-info"
    if mpath.startswith((
        "PhysProof.Physics.QFT.",
        "PhysProof.Physics.GUT.",
        "PhysProof.Algebra.LieGroup.",
        "PhysProof.Geometry.FiberBundle.",
        "PhysProof.Topology.",
        "PhysProof.CategoryTheory.",
        "PhysProof.ThirdParty.DeepMind.AQFTDHR",
        "PhysProof.ThirdParty.DeepMind.GaugePiThree",
        "PhysProof.ThirdParty.DeepMind.GUTAnomaly",
        "PhysProof.ThirdParty.DeepMind.BCHZassenhaus",
    )) or mpath.startswith("PhysProof.Targets."):
        return "qft-gauge-geometry"
    if mpath.startswith(("PhysProof.Analysis.", "PhysProof.ThirdParty.DeepMind.")):
        return "operator-spectral"
    return "operator-spectral"


DEPTH_BANDS: tuple[tuple[str, int, int], ...] = (
    ("B0", 0, 0),
    ("B1", 1, 2),
    ("B2", 3, 5),
    ("B3", 6, 10),
    ("B4", 11, 19),
    ("B5", 20, 37),
    ("B6", 38, 64),
)

MAX_PACKET_TOKENS: int = 140_000
MAX_CERT_MODULE_TOKENS: int = 18_000
NUMERIC_ELISION_THRESHOLD_BYTES: int = 32_768
MAX_VENDOR_STUB_BYTES: int = 95_000
TARGET_TOTAL_CONES: int = 114
TARGET_TIER_K_CONES: int = 7
TARGET_AUTHORED_CONES: int = 101

VENDOR_PREFIXES: tuple[str, ...] = (
    "OAI",
    "TauCeti",
    "EllipticPdes",
    "PhysProofISA",
    "PhysProofSoC",
)

DECL_KINDS_DATA: frozenset[str] = frozenset({"def", "abbrev", "structure", "class", "inductive"})
DECL_KINDS_PROOF: frozenset[str] = frozenset({"theorem", "lemma", "example"})

DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|public|noncomputable|scoped|meta|partial)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|axiom|opaque)\s+([A-Za-z0-9_'.]+)",
    re.MULTILINE,
)

IMPORT_RE = re.compile(r"^\s*(?:(?:public|private|meta)\s+)*import\s+(?:all\s+)?([A-Za-z0-9_.']+)", re.MULTILINE)
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_'.]*\b")
NUM_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
NON_NUMERIC_TOKEN_STOP: frozenset[str] = frozenset({
    "theorem", "lemma", "def", "abbrev", "structure", "class", "inductive", "axiom", "opaque",
    "where", "extends", "with", "match", "fun", "let", "in", "if", "then", "else", "by", "do",
    "return", "have", "show", "from", "Type", "Prop", "Sort", "Nat", "Int", "Real", "Rat",
    "Bool", "String", "List", "Array", "Fin", "Finset", "Set", "Option", "Unit", "PUnit",
    "true", "false", "rfl", "simp", "exact", "apply", "rw", "intro", "calc", "open", "namespace",
    "end", "section", "private", "protected", "public", "noncomputable", "scoped", "deriving",
})

DECL_HEADER_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|axiom|opaque)\s+([A-Za-z0-9_'.]+)"
    r"([\s\S]*?)(?=(?:\n\s*(?:@\[|private\s+|protected\s+|public\s+|noncomputable\s+|theorem\b|lemma\b|def\b|abbrev\b|structure\b|class\b|inductive\b|axiom\b|opaque\b|namespace\b|end\b|section\b|#guard_msgs\b|assert_))|\Z)",
    re.MULTILINE,
)

TACTIC_ATOM_RE = re.compile(
    r"\b(simp|rw|exact|apply|refine|intro|intros|cases|rcases|obtain|induction|linarith|nlinarith|"
    r"norm_num|ring|field_simp|omega|decide|aesop|grind|positivity|gcongr|measurability|continuity|"
    r"funext|ext|congr|calc|have|suffices|by_contra|by_cases|filter_upwards|tendsto)\b"
)


# --- Comment & Token Utilities ---

def strip_lean_comments_preserve_strings(src: str) -> str:
    """Strip Lean `--` line and nested `/- ... -/` block comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "-" and nxt == "-":
                while i < n and src[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "-":
                depth = 1
                i += 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def extract_module_docstring(src: str) -> str:
    m = re.search(r"/-!\s*([\s\S]*?)\s*-/", src)
    return " ".join(m.group(1).split()) if m else ""


def strip_narrative_comments(src: str) -> str:
    """Strip all Lean docstrings and comments so blind auditors see formal code only."""
    return strip_lean_comments_preserve_strings(src).strip()


def estimate_tokens(text: str) -> int:
    """Conservative Lean-code token estimate (`ceil(chars / 3.5)`)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.5))


def depth_to_band(d: int) -> str:
    for bname, lo, hi in DEPTH_BANDS:
        if lo <= d <= hi:
            return bname
    return "B6"


def _tokenize(text: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "using",
        "physproof", "lean", "proof", "theorem", "lemma", "module", "defines", "proves",
        "establishes", "formalizes", "theory", "space", "function", "functions",
    }
    return [t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in stop]


# --- Module Path / Classification Helpers (preserved for backward compatibility) ---

def path_to_module(rel_path: str) -> str:
    if rel_path == "PhysProof.lean":
        return "PhysProof"
    if rel_path.startswith("vendor/elliptic-pde/") and rel_path.endswith(".lean"):
        return rel_path[len("vendor/elliptic-pde/"):-5].replace("/", ".")
    if rel_path.endswith(".lean"):
        return rel_path[:-5].replace("/", ".")
    return rel_path


def module_to_lean_path(mod: str, physproof_dir: Path) -> Path | None:
    if mod == "PhysProof":
        p = physproof_dir / "PhysProof.lean"
        return p if p.is_file() else None
    if mod.startswith("PhysProof."):
        p = physproof_dir / (mod.replace(".", "/") + ".lean")
        return p if p.is_file() else None
    if mod.startswith("EllipticPdes."):
        p = physproof_dir / "vendor" / "elliptic-pde" / (mod.replace(".", "/") + ".lean")
        return p if p.is_file() else None
    return None


def read_module_source(
    mod: str,
    physproof_dir: Path,
    git_rev: str | None = None,
    git_blob_cache: dict[str, str] | None = None,
) -> str | None:
    if git_rev is not None:
        if mod == "PhysProof":
            rel = "PhysProof.lean"
        elif mod.startswith("PhysProof."):
            rel = mod.replace(".", "/") + ".lean"
        elif mod.startswith("EllipticPdes."):
            rel = "vendor/elliptic-pde/" + mod.replace(".", "/") + ".lean"
        else:
            return None
        if git_blob_cache is not None and rel in git_blob_cache:
            return git_blob_cache[rel]
        try:
            src = subprocess.check_output(
                ["git", "-C", str(physproof_dir), "show", f"{git_rev}:{rel}"],
                text=True,
                errors="replace",
                stderr=subprocess.DEVNULL,
            )
            if git_blob_cache is not None:
                git_blob_cache[rel] = src
            return src
        except subprocess.CalledProcessError:
            return None
    p = module_to_lean_path(mod, physproof_dir)
    if p is not None and p.is_file():
        return p.read_text(encoding="utf-8", errors="replace")
    return None


def list_committed_modules(physproof_dir: Path, git_rev: str) -> dict[str, str]:
    """Return `{module_name: git_relpath}` strictly from committed git tree at `git_rev`."""
    out = subprocess.check_output(
        ["git", "-C", str(physproof_dir), "ls-tree", "-r", "--name-only", git_rev,
         "PhysProof", "PhysProof.lean", "vendor/elliptic-pde"],
        text=True,
    ).splitlines()
    mods: dict[str, str] = {}
    for rel in out:
        if rel.endswith(".lean"):
            mods[path_to_module(rel)] = rel
    return mods


def canonical_dossier_relpath(mod: str, existing_paths_by_mod: dict[str, str]) -> str:
    if mod in existing_paths_by_mod:
        return existing_paths_by_mod[mod]
    if mod == "PhysProof":
        return "dossiers/Root/PhysProof.json"
    if mod.startswith("PhysProof."):
        sub = mod[len("PhysProof."):].replace(".", "/")
        return f"dossiers/{sub}.json"
    if mod.startswith("EllipticPdes."):
        sub = mod[len("EllipticPdes."):].replace(".", "/")
        return f"dossiers/VendorEllipticPdes/{sub}.json"
    return f"dossiers/Misc/{mod.replace('.', '_')}.json"


def is_tier_k_module(mod: str, pilot_mods: set[str]) -> bool:
    if mod in pilot_mods:
        return False
    if mod in ("PhysProof", "PhysProof.All", "PhysProof.Linter"):
        return True
    if mod.startswith(("PhysProof.Util.", "PhysProof.Axioms.", "EllipticPdes.")):
        return True
    if mod.startswith("PhysProof.Validation.") and not mod.startswith("PhysProof.Validation.RawData."):
        return True
    return False


# --- Numeric Array & Large Certificate-Tree Elision + Non-Degeneracy Check ---

def _numeric_matrix_rank(rows: list[list[float]], tol: float = 1e-12) -> int:
    """Deterministic pure-Python Gaussian-elimination rank check (no numpy)."""
    if not rows or not rows[0]:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [list(r[:n]) + [0.0] * max(0, n - len(r)) for r in rows]
    rank = 0
    for col in range(n):
        if rank >= m:
            break
        pivot = max(range(rank, m), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) <= tol:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        piv_val = mat[rank][col]
        for r in range(rank + 1, m):
            factor = mat[r][col] / piv_val
            if factor != 0.0:
                for c in range(col, n):
                    mat[r][c] -= factor * mat[rank][c]
        rank += 1
    return rank


def check_numeric_non_degeneracy(code_text: str) -> dict[str, Any]:
    """Deterministic rank/scale/zero-fraction non-degeneracy summary over numeric payloads."""
    raw_nums = NUM_LIT_RE.findall(code_text)
    vals: list[float] = []
    for s in raw_nums[:200_000]:
        try:
            vals.append(float(s))
        except ValueError:
            pass
    count = len(vals)
    if count == 0:
        return {
            "numeric_count": 0,
            "nonzero_count": 0,
            "zero_fraction": 1.0,
            "min_val": 0.0,
            "max_val": 0.0,
            "l2_norm": 0.0,
            "distinct_values": 0,
            "matrix_shape": None,
            "matrix_rank": 0,
            "non_degenerate": False,
        }
    nonzero = sum(1 for v in vals if v != 0.0)
    min_v = min(vals)
    max_v = max(vals)
    l2 = math.sqrt(sum(v * v for v in vals)) if max(abs(min_v), abs(max_v)) < 1e150 else float("inf")
    distinct = len(set(vals[:50_000]))

    # Extract explicit bracketed numeric rows `![[...], [...]]` or `[[...], [...]]` if present
    rows: list[list[float]] = []
    for row_m in re.finditer(r"\[(\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){1,63})\s*\]", code_text):
        try:
            row_vals = [float(x.strip()) for x in row_m.group(1).split(",")]
            rows.append(row_vals)
        except ValueError:
            pass
        if len(rows) >= 64:
            break

    shape: list[int] | None = None
    rank = 0
    if len(rows) >= 2:
        col_n = Counter(len(r) for r in rows).most_common(1)[0][0]
        sq_rows = [r for r in rows if len(r) == col_n]
        if len(sq_rows) >= 2 and col_n >= 2:
            shape = [len(sq_rows), col_n]
            rank = _numeric_matrix_rank(sq_rows)
    elif count >= 6:
        # Reshape sequential numeric tokens into deterministic 6-column Aff6 sample blocks
        cols = 6 if count % 6 == 0 else min(6, max(2, int(math.isqrt(count))))
        n_rows = min(48, count // cols)
        sample_rows = [vals[i * cols : (i + 1) * cols] for i in range(n_rows)]
        shape = [n_rows, cols]
        rank = _numeric_matrix_rank(sample_rows)

    # Constructor/axis richness check for CertTree6 decision trees
    bisect_axes = Counter(re.findall(r"\.bisect(?:Same)?\s+(\d+)", code_text))
    leaf_kinds = Counter(re.findall(r"\.(decrease|overflow|unsafe|accept|reject|ok|verified)\b", code_text))

    # Degeneracy criteria: all-zero, constant, zero L2, or rank <= 1 on >= 2x2 payload
    non_deg = (nonzero > 0) and (distinct >= 2) and (l2 > 0.0) and (shape is None or rank >= 2)
    return {
        "numeric_count": count,
        "nonzero_count": nonzero,
        "zero_fraction": round(1.0 - nonzero / count, 4),
        "min_val": min_v,
        "max_val": max_v,
        "l2_norm": round(l2, 4) if math.isfinite(l2) else "overflow",
        "distinct_values": distinct,
        "matrix_shape": shape,
        "matrix_rank": rank,
        "bisect_axes_covered": len(bisect_axes),
        "leaf_kind_counts": dict(sorted(leaf_kinds.items())),
        "non_degenerate": non_deg,
    }


def _is_large_data_def(kind: str, body: str, threshold_bytes: int = 384) -> bool:
    if kind not in ("def", "abbrev"):
        return False
    if ".bisect" in body and len(body) >= 256:
        return True
    if len(body) < threshold_bytes:
        return False
    nums = NUM_LIT_RE.findall(body)
    if len(nums) >= 24:
        return True
    return False


def elide_large_numeric_payloads(
    src: str,
    *,
    threshold_bytes: int = NUMERIC_ELISION_THRESHOLD_BYTES,
) -> tuple[str, list[dict[str, Any]]]:
    """Elide `>32 KB` numeric arrays / cumulative cert-tree data defs with rank/scale audits.

    Preserves every theorem signature, def header, non-numeric logic, SHA-256 of the elided
    payload, and deterministic pure-Python rank/scale non-degeneracy receipt.
    """
    code = strip_lean_comments_preserve_strings(src)
    if len(code.encode("utf-8")) <= threshold_bytes:
        return code, []

    decls = parse_declarations(code)
    large_data = [d for d in decls if _is_large_data_def(d["kind"], d["full_text"], threshold_bytes=384)]
    total_large_bytes = sum(len(d["full_text"].encode("utf-8")) for d in large_data)

    receipts: list[dict[str, Any]] = []
    if total_large_bytes <= threshold_bytes and not any(len(d["full_text"].encode("utf-8")) > threshold_bytes for d in large_data):
        # Also catch single raw array literals > 32 KB outside parsed defs
        array_re = re.compile(r"(?:#\[|!\[|\[)[\s\d.,eE+\-/\n\[\]()]{%d,}(?:\])" % threshold_bytes)
        def _rep_arr(m: re.Match[str]) -> str:
            blk = m.group(0)
            sha = hashlib.sha256(blk.encode("utf-8")).hexdigest()[:16]
            chk = check_numeric_non_degeneracy(blk)
            receipts.append({"kind": "numeric_array_literal", "orig_bytes": len(blk), "sha256_16": sha, "non_degeneracy": chk})
            return (
                f"/* ELIDED_NUMERIC_ARRAY bytes={len(blk)} sha256={sha} "
                f"n={chk['numeric_count']} rank={chk['matrix_rank']} shape={chk['matrix_shape']} "
                f"range=[{chk['min_val']},{chk['max_val']}] non_degenerate={chk['non_degenerate']} */"
            )
        new_code = array_re.sub(_rep_arr, code)
        return new_code, receipts

    # Replace large numeric / CertTree6 data def bodies while keeping signatures intact
    # Consolidate private cert-tree sub-blocks cleanly when cumulative data exceeds threshold.
    pieces: list[str] = []
    cursor = 0
    elided_names: list[str] = []
    agg_texts: list[str] = []
    for d in large_data:
        if d["start"] < cursor:
            continue
        pieces.append(code[cursor : d["start"]])
        sig = d["signature"]
        body_raw = d["full_text"]
        sha = hashlib.sha256(body_raw.encode("utf-8")).hexdigest()[:16]
        if len(large_data) > 12:
            # Summarize compactly to keep 60+ sub-tree cert modules well under 18K tokens
            elided_names.append(d["name"])
            agg_texts.append(body_raw)
            if len(elided_names) == 1:
                pieces.append(f"/* ELIDED_NUMERIC_DATA_BLOCK_PLACEHOLDER */")
        else:
            chk = check_numeric_non_degeneracy(body_raw)
            receipts.append({
                "kind": "data_def_payload",
                "name": d["name"],
                "orig_bytes": len(body_raw.encode("utf-8")),
                "sha256_16": sha,
                "non_degeneracy": chk,
            })
            pieces.append(
                f"{sig} := /* ELIDED_DATA_DEF bytes={len(body_raw.encode('utf-8'))} "
                f"sha256={sha} n={chk['numeric_count']} rank={chk['matrix_rank']} "
                f"shape={chk['matrix_shape']} range=[{chk['min_val']},{chk['max_val']}] "
                f"non_degenerate={chk['non_degenerate']} */"
            )
        cursor = d["end"]
    pieces.append(code[cursor:])
    out_text = "".join(pieces)

    if elided_names:
        combined = "\n".join(agg_texts)
        sha_all = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
        chk_all = check_numeric_non_degeneracy(combined)
        receipt = {
            "kind": "consolidated_data_def_group",
            "count": len(elided_names),
            "first_name": elided_names[0],
            "last_name": elided_names[-1],
            "orig_bytes": len(combined.encode("utf-8")),
            "sha256_16": sha_all,
            "non_degeneracy": chk_all,
        }
        receipts.append(receipt)
        sample_names = ", ".join(elided_names[:6])
        if len(elided_names) > 6:
            sample_names += f", ... (+{len(elided_names) - 6} more, last={elided_names[-1]})"
        summary_stub = (
            f"/* ELIDED_DATA_GROUP count={len(elided_names)} defs=[{sample_names}] "
            f"orig_bytes={receipt['orig_bytes']} sha256={sha_all} "
            f"n={chk_all['numeric_count']} rank={chk_all['matrix_rank']} shape={chk_all['matrix_shape']} "
            f"range=[{chk_all['min_val']},{chk_all['max_val']}] zero_frac={chk_all['zero_fraction']} "
            f"bisect_axes={chk_all['bisect_axes_covered']} non_degenerate={chk_all['non_degenerate']} */"
        )
        out_text = out_text.replace("/* ELIDED_NUMERIC_DATA_BLOCK_PLACEHOLDER */", summary_stub, 1)

    # Strip comment-only & non-data harness noise when a cert module exceeds threshold and has >12 data blocks
    if elided_names:
        # Also trim repetitive whitespace in remaining pure-data cert boilerplate
        out_text = re.sub(r"\n{3,}", "\n\n", out_text)
        # If the module still exceeds MAX_CERT_MODULE_TOKENS * 3.5 chars, strip theorem proof bodies in the elided summary
        if estimate_tokens(out_text) >= MAX_CERT_MODULE_TOKENS:
            kept_decls = parse_declarations(out_text)
            compact_parts: list[str] = []
            for kd in kept_decls:
                if kd["kind"] in DECL_KINDS_PROOF:
                    compact_parts.append(kd["signature"])
                elif kd["kind"] in ("structure", "inductive", "class", "axiom", "opaque"):
                    compact_parts.append(kd["full_text"])
                else:
                    compact_parts.append(kd["signature"] if len(kd["full_text"]) > 320 else kd["full_text"])
            # Preserve consolidated summary header comment
            hdr_match = re.search(r"/\* ELIDED_DATA_GROUP .*? \*/", out_text)
            if hdr_match:
                compact_parts.insert(0, hdr_match.group(0))
            out_text = "\n\n".join(compact_parts)

    return out_text, receipts


# --- Declaration Parser & 2+-Hop Transitive Body Slicer ---

def parse_declarations(code: str) -> list[dict[str, Any]]:
    """Parse top-level Lean declarations with exact span, signature, full text, and proof-stripped form."""
    matches = list(DECL_START_RE.finditer(code))
    decls: list[dict[str, Any]] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(code)
        # Trim trailing namespace/end/section/assert noise after blank line if clean
        full_text = code[start:end].rstrip()
        kind = m.group(1)
        name = m.group(2)
        sig = _extract_signature_from_decl(full_text)
        # Identify referenced identifier tokens in signature (and body for data defs)
        if kind in DECL_KINDS_DATA:
            ref_region = full_text
        else:
            ref_region = sig
        refs = {
            tok for tok in IDENT_RE.findall(ref_region)
            if tok != name and tok not in NON_NUMERIC_TOKEN_STOP and len(tok) >= 2
        }
        decls.append({
            "kind": kind,
            "name": name,
            "short_name": name.rsplit(".", 1)[-1],
            "start": start,
            "end": end,
            "signature": sig,
            "full_text": full_text,
            "refs": sorted(refs),
        })
    return decls


def _extract_signature_from_decl(decl_text: str) -> str:
    """Return declaration header + type signature with theorem/def proof term stripped."""
    # Find top-level `:=` or `where` at paren/bracket/brace depth 0
    depth_p = depth_b = depth_c = 0
    i = 0
    n = len(decl_text)
    while i < n:
        ch = decl_text[i]
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
        elif depth_p == 0 and depth_b == 0 and depth_c == 0:
            if ch == ":" and i + 1 < n and decl_text[i + 1] == "=":
                return decl_text[:i].strip()
            if decl_text[i : i + 5] == "where" and (i == 0 or decl_text[i - 1].isspace()) and (i + 5 == n or decl_text[i + 5].isspace()):
                return decl_text[:i].strip()
        i += 1
    return decl_text.strip()


def extract_ast_digest(src: str, ep_mod: Any | None = None) -> dict[str, Any]:
    """Extract FULL (untruncated) AST digest — old `sigs[:28]` truncation removed."""
    if ep_mod is not None and hasattr(ep_mod, "extract_module_docstring"):
        header = " ".join(ep_mod.extract_module_docstring(src).split())
    else:
        header = extract_module_docstring(src)
    if ep_mod is not None and hasattr(ep_mod, "strip_lean_comments_preserve_strings"):
        code = ep_mod.strip_lean_comments_preserve_strings(src)
    else:
        code = strip_lean_comments_preserve_strings(src)

    imports = IMPORT_RE.findall(code)
    decls = parse_declarations(code)
    decl_names = [d["name"] for d in decls]
    sigs = [" ".join(d["signature"].split()) for d in decls]
    tactics = [t for t, _ in Counter(TACTIC_ATOM_RE.findall(code)).most_common(6)]
    return {
        "header": header[:260],
        "imports": imports,
        "decl_names": decl_names,
        "signatures": sigs,  # NO [:28] truncation!
        "total_ast_decls": len(decl_names),
        "tactics": tactics or ["exact", "simp"],
        "loc": len(src.splitlines()),
    }


def build_exported_interface_digest_v2(
    mod: str,
    decls: list[dict[str, Any]],
    imports: list[str],
    header: str,
) -> dict[str, Any]:
    """1-hop ExportedInterfaceDigestV2: all public theorem signatures (no proof terms) + data decl names."""
    return {
        "schema": "ExportedInterfaceDigestV2",
        "module": mod,
        "header": header[:220],
        "imports": imports,
        "decl_count": len(decls),
        "theorem_signatures": [
            d["signature"] for d in decls if d["kind"] in DECL_KINDS_PROOF and not d["signature"].lstrip().startswith("private ")
        ],
        "data_declarations": [
            {"kind": d["kind"], "name": d["name"], "signature": d["signature"]}
            for d in decls if d["kind"] in DECL_KINDS_DATA and not d["signature"].lstrip().startswith("private ")
        ],
        "axioms_and_opaques": [
            d["signature"] for d in decls if d["kind"] in ("axiom", "opaque")
        ],
    }


def slice_transitive_defs(
    target_mods: list[str],
    imports_by_mod: dict[str, list[str]],
    decls_by_mod: dict[str, list[dict[str, Any]]],
    *,
    max_hops: int = 8,
    include_target_proof_bodies: bool = True,
) -> dict[str, Any]:
    """Declaration-scoped `2+`-hop transitive `def`/`structure`/`class`/`abbrev`/`inductive` body slicer.

    - Target modules: full proof-bearing code (or signatures + data defs only when
      `include_target_proof_bodies=False`, e.g. `warrant_fidelity_auditor`).
    - 1-hop imports: `ExportedInterfaceDigestV2` (theorem signatures without proof bodies).
    - 2+-hop transitive ancestors: FULL bodies (proof terms stripped if any theorem, complete
      bodies for `def`/`structure`/`class`/`abbrev`/`inductive`) of every referenced project
      data declaration, with ZERO truncation (`truncated_defs == 0` fail-closed invariant).
    """
    target_set = set(target_mods)

    # Build global index of project data declarations (`def`/`structure`/`class`/`abbrev`/`inductive`)
    # indexed by both full name and short name.
    data_by_short: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    data_by_full: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for m, dlist in decls_by_mod.items():
        if m == "PhysProof.Linter" or m.startswith("PhysProof.Validation."):
            continue
        for d in dlist:
            if d["kind"] in DECL_KINDS_DATA:
                if len(d["short_name"]) >= 4 and d["short_name"] not in ("prod", "unit", "zero", "norm", "elem", "step", "base", "main", "test", "eval", "init", "push", "pull", "lift", "dual", "core", "data", "info", "spec", "args", "name", "type", "kind", "size", "left", "right", "cast", "pure", "bind", "fold", "head", "tail", "drop", "take", "copy", "swap", "from", "into", "with", "none", "some", "self", "this", "const", "apply", "check", "build", "make", "state", "model", "value", "score", "index", "bound", "count", "depth", "width", "scale", "point", "space", "field", "group", "orbit", "curve", "graph", "table", "entry", "block", "frame", "layer", "trace", "normSq", "inner", "outer", "empty", "coeff", "param", "alpha", "beta", "gamma", "delta", "theta", "sigma", "kappa", "omega", "phase", "weight", "label", "shape", "matrix", "vector", "tensor", "filter", "action", "kernel", "sector", "radius", "margin", "status", "result", "output", "input", "error", "delta", "limit", "range", "shift", "merge", "split", "clamp", "round", "floor", "uniform", "default", "trivial", "generic", "regular", "complex", "natural", "reverse", "inverse", "adjoint", "conjugate"):
                    data_by_short[d["short_name"]].append((m, d))
                data_by_full[d["name"]].append((m, d))

    # BFS over import graph to collect ancestor reachability by hop distance
    hop_of_mod: dict[str, int] = {m: 0 for m in target_mods}
    q: deque[tuple[str, int]] = deque((m, 0) for m in target_mods)
    while q:
        cur, h = q.popleft()
        if h >= max_hops:
            continue
        for imp in imports_by_mod.get(cur, []):
            if imp not in hop_of_mod:
                hop_of_mod[imp] = h + 1
                q.append((imp, h + 1))

    # Compute per-module transitive import closure so references only resolve to ACTUAL ancestors
    trans_anc_cache: dict[str, set[str]] = {}
    def _trans_ancestors(mod_name: str) -> set[str]:
        if mod_name in trans_anc_cache:
            return trans_anc_cache[mod_name]
        seen: set[str] = set()
        dq: deque[str] = deque(imports_by_mod.get(mod_name, []))
        while dq:
            cur = dq.popleft()
            if cur in seen or cur not in hop_of_mod:
                continue
            seen.add(cur)
            if hop_of_mod[cur] < max_hops:
                for nxt in imports_by_mod.get(cur, []):
                    if nxt not in seen:
                        dq.append(nxt)
        trans_anc_cache[mod_name] = seen
        return seen

    one_hop_mods = sorted(m for m, h in hop_of_mod.items() if h == 1)

    # Declaration-scoped transitive BFS from symbols referenced inside target modules
    visited_defs: dict[tuple[str, str], dict[str, Any]] = {}
    def_queue: deque[tuple[str, dict[str, Any], int]] = deque()
    for m in target_mods:
        anc_m = _trans_ancestors(m)
        if not anc_m:
            continue
        seed_refs: set[str] = set()
        for d in decls_by_mod.get(m, []):
            seed_refs.update(d["refs"])
            if include_target_proof_bodies and d["kind"] in DECL_KINDS_PROOF:
                seed_refs.update(IDENT_RE.findall(d["full_text"]))
        for ref in sorted(seed_refs):
            short_ref = ref.rsplit(".", 1)[-1]
            cands = data_by_full.get(ref) or data_by_short.get(short_ref) or []
            for cm, cd in cands:
                if cm in target_set or cm not in anc_m:
                    continue
                key = (cm, cd["name"])
                if key not in visited_defs:
                    entry = {
                        "module": cm,
                        "hop": hop_of_mod[cm],
                        "kind": cd["kind"],
                        "name": cd["name"],
                        "body": cd["full_text"],
                        "truncated": False,
                    }
                    visited_defs[key] = entry
                    def_queue.append((cm, cd, hop_of_mod[cm]))

    while def_queue:
        cm, cd, ch = def_queue.popleft()
        if ch >= max_hops:
            continue
        allowed_mods = set(imports_by_mod.get(cm, [])) | {cm}
        for ref in cd["refs"]:
            short_ref = ref.rsplit(".", 1)[-1]
            cands = data_by_full.get(ref) or data_by_short.get(short_ref) or []
            for nm, nd in cands:
                if nm in target_set or nm not in allowed_mods or nm not in hop_of_mod:
                    continue
                key = (nm, nd["name"])
                if key not in visited_defs:
                    entry = {
                        "module": nm,
                        "hop": hop_of_mod[nm],
                        "kind": nd["kind"],
                        "name": nd["name"],
                        "body": nd["full_text"],
                        "truncated": False,
                    }
                    visited_defs[key] = entry
                    def_queue.append((nm, nd, hop_of_mod[nm]))

    ordered_defs = sorted(visited_defs.values(), key=lambda x: (x["hop"], x["module"], x["name"]))
    truncated_defs = sum(1 for x in ordered_defs if x.get("truncated"))
    return {
        "one_hop_imports": one_hop_mods,
        "transitive_data_defs": ordered_defs,
        "hop_2plus_def_count": sum(1 for x in ordered_defs if x["hop"] >= 2),
        "truncated_defs": truncated_defs,
    }


# --- 7-Band Order-Convex Quotient-DAG Partitioner ---

def compute_import_depths(mods: list[str], imports_by_mod: dict[str, list[str]]) -> dict[str, int]:
    """Compute longest-path topological depth (`0` = no internal imports)."""
    mod_set = set(mods)
    depth: dict[str, int] = {}
    visiting: set[str] = set()

    def _dfs(m: str) -> int:
        if m in depth:
            return depth[m]
        if m in visiting:
            return 0
        visiting.add(m)
        d = max((_dfs(x) + 1 for x in imports_by_mod.get(m, []) if x in mod_set and x != m), default=0)
        visiting.discard(m)
        depth[m] = d
        return d

    for m in sorted(mods):
        _dfs(m)
    return depth


def verify_quotient_dag_acyclic(
    cones: list[dict[str, Any]],
    imports_by_mod: dict[str, list[str]],
) -> tuple[bool, int, list[str]]:
    """Verify via Kahn's topological sort that the quotient DAG has strictly 0 cross-cone cycles."""
    mod_to_cone: dict[str, int] = {}
    for idx, c in enumerate(cones):
        for m in c["modules"]:
            mod_to_cone[m] = idx

    n = len(cones)
    adj: list[set[int]] = [set() for _ in range(n)]
    indeg = [0] * n
    edge_count = 0
    for idx, c in enumerate(cones):
        for m in c["modules"]:
            for imp in imports_by_mod.get(m, []):
                j = mod_to_cone.get(imp)
                if j is not None and j != idx and idx not in adj[j]:
                    # Edge j (dep) -> idx (consumer)
                    adj[j].add(idx)
                    indeg[idx] += 1
                    edge_count += 1

    q = deque(i for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if visited == n:
        return True, edge_count, []
    cyclic = [cones[i]["cone_id"] for i in range(n) if indeg[i] > 0]
    return False, edge_count, cyclic


def partition_order_convex_quotient_dag(
    all_mods: list[str],
    pilot_mods: set[str],
    imports_by_mod: dict[str, list[str]],
    pillar_by_mod: dict[str, str],
    *,
    target_authored_cones: int = TARGET_AUTHORED_CONES,
    target_tier_k_cones: int = TARGET_TIER_K_CONES,
    max_cone_size: int = 28,
    sig_tokens_by_mod: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Partition corpus into 7-band order-convex quotient-DAG cones with 0 cross-cone cycles.

    Invariant:
      Before merging `(C_u, C_v)`, check exact bitset reachability:
        `u ->^{>=2} v` iff `bool((reach[u] & in_mask[v]) & ~((1<<u)|(1<<v)))`
      Forbid the merge iff `u ->^{>=2} v` OR `v ->^{>=2} u`.
    """
    depths = compute_import_depths(all_mods, imports_by_mod)
    # Build integer-indexed DAG over ALL modules (authored + Tier-K together)
    # so merging respects order-convexity across ALL 114 cones (0 cross-tier cycles!).
    all_sorted = sorted(all_mods)
    tier_k_set = {m for m in all_sorted if is_tier_k_module(m, pilot_mods) or depths[m] > 64}
    tier_k_mods = sorted(tier_k_set)
    authored_mods = [m for m in all_sorted if m not in tier_k_set]
    all_set = set(all_sorted)

    idx_of = {m: i for i, m in enumerate(all_sorted)}
    n = len(all_sorted)
    is_k_node = [m in tier_k_set for m in all_sorted]
    out_mask = [0] * n
    in_mask = [0] * n
    for m in all_sorted:
        v = idx_of[m]
        for imp in imports_by_mod.get(m, []):
            if imp in all_set and imp != m:
                u = idx_of[imp]
                out_mask[u] |= 1 << v
                in_mask[v] |= 1 << u

    # Initial transitive closure (strict descendants & ancestors) in topological order
    topo_order = sorted(range(n), key=lambda i: (depths[all_sorted[i]], all_sorted[i]))
    reach = [0] * n
    in_reach = [0] * n
    for u in reversed(topo_order):
        r = out_mask[u]
        m_bits = out_mask[u]
        while m_bits:
            lsb = m_bits & -m_bits
            w = lsb.bit_length() - 1
            r |= reach[w]
            m_bits ^= lsb
        reach[u] = r & ~(1 << u)
    for v in topo_order:
        ir = in_mask[v]
        m_bits = in_mask[v]
        while m_bits:
            lsb = m_bits & -m_bits
            w = lsb.bit_length() - 1
            ir |= in_reach[w]
            m_bits ^= lsb
        in_reach[v] = ir & ~(1 << v)

    # Assign band label: authored use B0..B6; Tier-K use 7 quantile depth bands K0..K6
    tk_depths = sorted(depths[m] for m in tier_k_mods)
    k_cuts: list[int] = []
    if tk_depths and target_tier_k_cones > 1:
        for ki in range(1, target_tier_k_cones):
            pos = min(len(tk_depths) - 1, int(round(ki * len(tk_depths) / target_tier_k_cones)))
            k_cuts.append(tk_depths[pos])

    def _tk_band(d: int) -> str:
        for bi, cut in enumerate(k_cuts):
            if d < cut:
                return f"K{bi}"
        return f"K{len(k_cuts)}"

    band_of = [
        _tk_band(depths[m]) if is_k_node[i] else depth_to_band(depths[m])
        for i, m in enumerate(all_sorted)
    ]
    band_counts = Counter(band_of)
    # Allocate target_authored_cones across B0..B6 proportionally (at least 1 per non-empty band)
    active_bands = [b for b, _, _ in DEPTH_BANDS if band_counts[b] > 0]
    band_targets: dict[str, int] = {b: 1 for b in active_bands}
    remaining = max(0, target_authored_cones - len(active_bands))
    total_auth = max(1, len(authored_mods))
    quotas = [(b, (band_counts[b] / total_auth) * remaining) for b in active_bands]
    for b, qv in quotas:
        band_targets[b] += int(qv)
    leftover = target_authored_cones - sum(band_targets.values())
    for b, _ in sorted(quotas, key=lambda x: -(x[1] - int(x[1]))):
        if leftover <= 0:
            break
        band_targets[b] += 1
        leftover -= 1

    # Tier-K bands target 1 cone per depth band (splitting naturally if >110K sig tokens)
    k_bands = sorted({b for b in band_of if b.startswith("K")}, key=lambda s: int(s[1:]))
    for kb in k_bands:
        band_targets[kb] = 1

    # Maintain active clusters (initially singletons)
    alive = [True] * n
    members: list[list[int]] = [[i] for i in range(n)]
    member_subsector = [all_sorted[i].rsplit(".", 1)[0] for i in range(n)]
    member_pillar = [
        pillar_by_mod[all_sorted[i]]
        if pillar_by_mod.get(all_sorted[i]) in PILLAR_TO_IDX
        else infer_canonical_pillar(all_sorted[i])
        for i in range(n)
    ]
    mod_sig_tokens = [int((sig_tokens_by_mod or {}).get(all_sorted[i], 600)) for i in range(n)]
    band_live_count: dict[str, int] = dict(band_counts)

    def _forbidden_merge(u: int, v: int) -> bool:
        both = (1 << u) | (1 << v)
        if (reach[u] & in_mask[v]) & ~both:
            return True
        if (reach[v] & in_mask[u]) & ~both:
            return True
        return False

    def _merge(u: int, v: int) -> None:
        # Merge v into u
        members[u].extend(members[v])
        members[v] = []
        alive[v] = False
        band_live_count[band_of[v]] -= 1
        bit_u = 1 << u
        bit_v = 1 << v

        # Update adjacency masks
        new_out = (out_mask[u] | out_mask[v]) & ~(bit_u | bit_v)
        new_in = (in_mask[u] | in_mask[v]) & ~(bit_u | bit_v)

        # Redirect incoming edges pointing to v -> u
        tmp = in_mask[v]
        while tmp:
            lsb = tmp & -tmp
            p = lsb.bit_length() - 1
            out_mask[p] &= ~bit_v
            if p != u:
                out_mask[p] |= bit_u
            tmp ^= lsb

        # Redirect outgoing edges leaving v -> u
        tmp = out_mask[v]
        while tmp:
            lsb = tmp & -tmp
            c = lsb.bit_length() - 1
            in_mask[c] &= ~bit_v
            if c != u:
                in_mask[c] |= bit_u
            tmp ^= lsb

        out_mask[u] = new_out
        in_mask[u] = new_in
        out_mask[v] = 0
        in_mask[v] = 0

        # Exact transitive closure update
        comb_reach = (reach[u] | reach[v]) & ~(bit_u | bit_v)
        comb_in = (in_reach[u] | in_reach[v]) & ~(bit_u | bit_v)
        reach[u] = comb_reach
        in_reach[u] = comb_in

        # For every ancestor a of u or v, a can now reach {u} | comb_reach (and drop v)
        add_r = comb_reach | bit_u
        tmp = comb_in
        while tmp:
            lsb = tmp & -tmp
            a = lsb.bit_length() - 1
            if alive[a]:
                reach[a] = ((reach[a] | add_r) & ~bit_v) & ~(1 << a)
            tmp ^= lsb

        # For every descendant d of u or v, d is now reachable from {u} | comb_in (and drop v)
        add_ir = comb_in | bit_u
        tmp = comb_reach
        while tmp:
            lsb = tmp & -tmp
            d = lsb.bit_length() - 1
            if alive[d]:
                in_reach[d] = ((in_reach[d] | add_ir) & ~bit_v) & ~(1 << d)
            tmp ^= lsb

        reach[v] = 0
        in_reach[v] = 0

    def _pair_score(u: int, v: int) -> int:
        # Prefer direct edge / shared namespace / shared pillar / balanced sizes
        score = 0
        if ((out_mask[u] >> v) & 1) or ((out_mask[v] >> u) & 1):
            score += 40
        if member_subsector[u] == member_subsector[v]:
            score += 30
        elif member_subsector[u].split(".")[:3] == member_subsector[v].split(".")[:3]:
            score += 18
        elif member_subsector[u].split(".")[:2] == member_subsector[v].split(".")[:2]:
            score += 8
        if member_pillar[u] == member_pillar[v]:
            score += 10
        comb_sz = len(members[u]) + len(members[v])
        score -= comb_sz * 2
        return score

    # Greedy intra-band order-convex merging across BOTH authored (B0..B6) AND Tier-K (K0..K6)
    max_cone_sig_tokens: int = 85_000
    forbidden_checks_blocked = 0
    merges_done = 0
    all_merge_bands = [b for b, _, _ in DEPTH_BANDS] + k_bands
    for bname in all_merge_bands:
        b_target = band_targets.get(bname, 0)
        if b_target <= 0:
            continue
        is_k_band = bname.startswith("K")
        local_max_size = 120 if is_k_band else max_cone_size
        local_max_tok = 110_000 if is_k_band else max_cone_sig_tokens
        while band_live_count[bname] > b_target:
            live_in_b = [i for i in range(n) if alive[i] and band_of[i] == bname]
            live_in_b.sort(key=lambda i: (len(members[i]), all_sorted[i]))
            merged_this_round = False
            for u in live_in_b:
                if not alive[u] or len(members[u]) >= local_max_size:
                    continue
                cand_pool = [
                    v for v in live_in_b
                    if v != u and alive[v]
                    and len(members[u]) + len(members[v]) <= local_max_size
                    and (sum(mod_sig_tokens[x] for x in members[u]) + sum(mod_sig_tokens[x] for x in members[v])) <= local_max_tok
                ]
                if not cand_pool:
                    continue
                cand_pool.sort(key=lambda v: (-_pair_score(u, v), len(members[v]), all_sorted[v]))
                for v in cand_pool[:48]:
                    if _forbidden_merge(u, v):
                        forbidden_checks_blocked += 1
                        continue
                    _merge(u, v)
                    merges_done += 1
                    merged_this_round = True
                    break
                if merged_this_round:
                    break
            if not merged_this_round:
                relaxed = False
                for i_a in range(len(live_in_b)):
                    u = live_in_b[i_a]
                    if not alive[u]:
                        continue
                    u_tok = sum(mod_sig_tokens[x] for x in members[u])
                    for v in live_in_b[i_a + 1 : i_a + 96]:
                        if not alive[v]:
                            continue
                        if u_tok + sum(mod_sig_tokens[x] for x in members[v]) > local_max_tok:
                            continue
                        if _forbidden_merge(u, v):
                            forbidden_checks_blocked += 1
                            continue
                        _merge(u, v)
                        merges_done += 1
                        relaxed = True
                        break
                    if relaxed:
                        break
                if not relaxed:
                    break

    # Build authored AND Tier-K cone records strictly from the unified order-convex DAG partition
    raw_auth_cones: list[dict[str, Any]] = []
    raw_k_cones: list[dict[str, Any]] = []
    for i in range(n):
        if not alive[i]:
            continue
        ms = sorted(all_sorted[j] for j in members[i])
        pil = Counter(
            pillar_by_mod[m] if pillar_by_mod.get(m) in PILLAR_TO_IDX else infer_canonical_pillar(m)
            for m in ms
        ).most_common(1)[0][0]
        b = band_of[i]
        d_min = min(depths[m] for m in ms)
        d_max = max(depths[m] for m in ms)
        rec = {
            "band": b,
            "depth_min": d_min,
            "depth_max": d_max,
            "primary_pillar": pil,
            "modules": ms,
        }
        if is_k_node[i]:
            raw_k_cones.append(rec)
        else:
            raw_auth_cones.append(rec)

    raw_auth_cones.sort(key=lambda c: (c["band"], c["depth_min"], c["modules"][0]))
    raw_k_cones.sort(key=lambda c: (c["depth_min"], c["depth_max"], c["modules"][0]))
    cones: list[dict[str, Any]] = []
    for idx, rc in enumerate(raw_auth_cones, 1):
        cones.append({
            "cone_id": f"cone_{idx:03d}",
            "tier": "Tier-M",
            "coverage_tier": "standard",
            "band": rc["band"],
            "depth_min": rc["depth_min"],
            "depth_max": rc["depth_max"],
            "primary_pillar": rc["primary_pillar"],
            "label": f"{rc['band']}:{rc['modules'][0].rsplit('.', 1)[0]}",
            "modules": rc["modules"],
        })
    for k_idx, rc in enumerate(raw_k_cones, 1):
        cones.append({
            "cone_id": f"cone_k{k_idx:02d}",
            "tier": "Tier-K",
            "coverage_tier": "kernel_only",
            "band": rc["band"],
            "depth_min": rc["depth_min"],
            "depth_max": rc["depth_max"],
            "primary_pillar": "empirical-epistemic",
            "label": f"KernelOnly#{k_idx}:{rc['band']}",
            "modules": rc["modules"],
        })

    # HARD FAIL-CLOSED CHECK: Verify 0 cross-cone cycles across ALL cones (authored + Tier-K!) via Kahn's sort
    authored_only = [c for c in cones if c["coverage_tier"] != "kernel_only"]
    acyclic, q_edges, cyclic_ids = verify_quotient_dag_acyclic(cones, imports_by_mod)
    if not acyclic:
        raise RuntimeError(
            f"Order-convex quotient DAG invariant violated: {len(cyclic_ids)} cyclic cones: {cyclic_ids[:10]}"
        )

    stats = {
        "total_cones": len(cones),
        "authored_cones": len(authored_only),
        "tier_k_cones": len(cones) - len(authored_only),
        "authored_modules": len(authored_mods),
        "tier_k_modules": len(tier_k_mods),
        "cross_cone_cycles": 0 if acyclic else len(cyclic_ids),
        "quotient_dag_edges": q_edges,
        "merges_done": merges_done,
        "forbidden_merges_blocked": forbidden_checks_blocked,
        "band_distribution": {
            b: {
                "modules": band_counts[b],
                "cones": sum(1 for c in authored_only if c["band"] == b),
            }
            for b, _, _ in DEPTH_BANDS
        },
        "max_authored_cone_size": max((len(c["modules"]) for c in authored_only), default=0),
        "median_authored_cone_size": (
            sorted(len(c["modules"]) for c in authored_only)[len(authored_only) // 2]
            if authored_only else 0
        ),
    }
    return cones, stats


# --- 412-Endpoint Vendor Boundary Stub Digest (<95 KB) ---

def _extract_vendor_stub_line(
    endpoint: str,
    physproof_dir: Path,
    system_dir: Path | None,
) -> dict[str, Any]:
    pkg = endpoint.split(".", 1)[0]
    rel_sub = endpoint.replace(".", "/") + ".lean"
    src_path: Path | None = None
    if pkg == "OAI":
        for sub in ("openai-math", "openai-pi-exponent"):
            cand = physproof_dir / "vendor" / sub / rel_sub
            if cand.is_file():
                src_path = cand
                break
    elif pkg == "EllipticPdes":
        cand = physproof_dir / "vendor" / "elliptic-pde" / rel_sub
        if cand.is_file():
            src_path = cand
    elif pkg == "PhysProofISA" and system_dir is not None:
        cand = system_dir / "isa" / rel_sub
        if cand.is_file():
            src_path = cand
    elif pkg == "PhysProofSoC" and system_dir is not None:
        cand = system_dir / "silicon" / rel_sub
        if cand.is_file():
            src_path = cand

    if src_path is not None and src_path.is_file():
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        code = strip_lean_comments_preserve_strings(raw)
        decls = [f"{m.group(1)} {m.group(2)}" for m in DECL_START_RE.finditer(code)]
        return {
            "endpoint": endpoint,
            "src": "disk",
            "decls": decls[:12],
            "n_decls": len(decls),
        }
    return {
        "endpoint": endpoint,
        "src": "import_stub",
        "n_decls": 0,
    }


def build_vendor_boundary_stub_digest(
    all_raw_imports_by_mod: dict[str, list[str]],
    physproof_dir: Path,
    system_dir: Path | None = None,
    *,
    max_bytes: int = MAX_VENDOR_STUB_BYTES,
) -> dict[str, Any]:
    """Build compact `<95 KB` `412`-endpoint vendor boundary stub digest across all 5 vendor pkgs."""
    endpoints: dict[str, set[str]] = defaultdict(set)
    for mod, imps in all_raw_imports_by_mod.items():
        if not (mod == "PhysProof" or mod.startswith("PhysProof.")):
            continue
        for imp in imps:
            pkg = imp.split(".", 1)[0]
            if pkg in VENDOR_PREFIXES:
                endpoints[imp].add(mod)

    by_pkg: dict[str, list[dict[str, Any]]] = {p: [] for p in VENDOR_PREFIXES}
    for ep in sorted(endpoints.keys()):
        pkg = ep.split(".", 1)[0]
        rec = _extract_vendor_stub_line(ep, physproof_dir, system_dir)
        rec["importers"] = len(endpoints[ep])
        by_pkg[pkg].append(rec)

    digest: dict[str, Any] = {
        "schema": "physproof-vendor-boundary-stubs/v1",
        "total_endpoints": len(endpoints),
        "counts_by_package": {p: len(by_pkg[p]) for p in VENDOR_PREFIXES},
        "packages": by_pkg,
    }
    raw_bytes = len(json.dumps(digest, separators=(",", ":")).encode("utf-8"))
    if raw_bytes > max_bytes:
        # Compact further by trimming verbose per-endpoint decl lists while keeping ALL 412 endpoints
        for p in VENDOR_PREFIXES:
            for rec in by_pkg[p]:
                if "decls" in rec:
                    rec["decls"] = rec["decls"][:4]
        raw_bytes = len(json.dumps(digest, separators=(",", ":")).encode("utf-8"))
    if raw_bytes > max_bytes:
        for p in VENDOR_PREFIXES:
            for rec in by_pkg[p]:
                rec.pop("decls", None)
        raw_bytes = len(json.dumps(digest, separators=(",", ":")).encode("utf-8"))
    if raw_bytes > max_bytes:
        raise RuntimeError(f"Vendor boundary stub digest {raw_bytes} B exceeds cap {max_bytes} B")
    digest["serialized_bytes"] = raw_bytes
    return digest


# --- Tier-K Synthesizer (preserved for backward compatibility) ---

def synthesize_tier_k_dossier(skel: dict[str, Any], ast_info: dict[str, Any]) -> dict[str, Any]:
    mod = skel["module"]
    leaf = mod.rsplit(".", 1)[-1]
    hdr = ast_info.get("header") or f"{leaf} — Compile-time verification and utility declarations."
    if " — " in hdr:
        _, summ_part = [x.strip() for x in hdr.split(" — ", 1)]
    else:
        summ_part = hdr.strip()
    if len(summ_part) < 18:
        summ_part = f"Provides compile-time verification gates and helper declarations for {leaf}."
    if len(summ_part) > 66:
        summ_part = summ_part[:63].rsplit(" ", 1)[0].rstrip(",;:") + "."

    summ_clean = summ_part.replace("`", "")
    decls_cnt = skel["decl_count"]
    tacs = ", ".join(ast_info.get("tactics", ["exact", "simp"])[:2])
    is_vend = mod.startswith("EllipticPdes.")
    bib_k = skel.get("default_bib_key") or "PhysProof2026"

    emp_tier = skel["locked_empirical_tier"]
    cv_links = skel["corpus_validation_links"]
    e3_wits = skel["e3_kernel_witnesses"]
    if emp_tier == "E3" and e3_wits:
        modality = "direct_experiment"
        obs = f"Kernel E3 confrontation in {leaf}."
        msi = {
            "si_dimensions": "dimensionless / rational observable band",
            "codata_or_pdg_anchor": "CODATA 2022 / Omnibus rational measurement",
            "characteristic_lab_scale": "Published 1-sigma laboratory band",
            "breakdown_scale": "Outside prior-regime calibration envelope",
            "falsification_protocol": {
                "observable_inequality": "|y_obs - y_pred| <= k * sigma",
                "apparatus_class": "Peer-reviewed experimental benchmark",
                "refuting_outcome": "Disjoint rational interval outside certified band",
                "executable_check_ref": e3_wits[0]["validation_theorem"],
            },
        }
    elif emp_tier == "E2" and cv_links:
        modality = "direct_experiment"
        obs = f"Omnibus measurement harness in {leaf}."
        msi = {
            "si_dimensions": "SI / natural-unit rational measurement",
            "codata_or_pdg_anchor": "CODATA 2022 / PDG 2024 Omnibus registry",
            "characteristic_lab_scale": "Published experimental precision band",
            "breakdown_scale": "Beyond certified PriorRegime domain",
            "falsification_protocol": {
                "observable_inequality": "|m_obs - m_th| <= uncertainty",
                "apparatus_class": "Omnibus laboratory benchmark harness",
                "refuting_outcome": "Measurement interval disjoint from theoretical band",
                "executable_check_ref": cv_links[0]["omnibus_test"] or cv_links[0]["measurement_decl"],
            },
        }
    else:
        emp_tier = "E0"
        cv_links = []
        e3_wits = []
        modality = "none"
        obs = None
        msi = None

    nov = "upstream_port" if (skel["provenance"]["upstream_code"] is not None or is_vend or mod.startswith("PhysProof.ThirdParty.")) else "scaffolding_or_toy"

    return {
        "module": mod,
        "fingerprints": skel["fingerprints"],
        "coverage_tier": "kernel_only",
        "provenance": skel["provenance"],
        "summary": {
            "plain_thesis": summ_clean if len(summ_clean) >= 16 else f"Verification module {leaf} in PhysProof.",
            "formal_envelope": f"Checks {decls_cnt} kernel declarations in {leaf}.",
            "proof_engine": f"Verified via Lean 4 kernel ({tacs}).",
        },
        "epistemic_audit": {
            **skel["epistemic_audit"],
            "audit_notes": f"Deterministic kernel_only harness audit ({decls_cnt} decls, grade={skel['epistemic_audit']['headline_scope_grade']}).",
        },
        "literature": {
            "bib_keys": [bib_k],
            "lineage": {
                "origin": {"bib_key": bib_k, "ref": leaf, "role": "Primary repository formalization"},
                "direct_formalized_source": {"bib_key": bib_k, "ref": mod, "role": "Direct Lean 4 kernel module"},
                "modern_refinements": [],
            },
            "hypothesis_delta": "Exact kernel verification harness matching repository specification.",
            "ecosystem_parity": {
                "novelty_class": nov,
                "mathlib4": "Distinct PhysProof verification or vendored PDE module.",
                "physlib_physlean": "Not present in Physlib.",
                "coq_rocq": "None.",
                "isabelle_afp": "None.",
                "other_lean": "Vendored EllipticPDE slice." if is_vend else "In-house PhysProof TCB/Validation.",
            },
        },
        "empirical": {
            "tier": emp_tier,
            "modality": modality,
            "observable": obs,
            "e3_kernel_witnesses": e3_wits,
            "corpus_validation_links": cv_links,
            "benchmarks": [],
            "regime_and_breakdown": {
                "validity_envelope": "Compile-time Lean 4.37 kernel verification scope.",
                "where_idealization_breaks": ["Applies only within declared formal hypothesis regime."],
                "missing_omnibus_upgrade": None,
            },
        },
        "bridge": skel["bridge"],
        "pedagogy": None,
        "counterfactuals": [],
        "unification_pci": skel["default_unification_pci"],
        "metrology_si": msi,
        "ai_rlvr": None,
        "explorer_hooks": skel["explorer_hooks"],
        "open_next_step": "Keep RootGates parity.",
    }


# --- Static Audit Packet Builder (used by helium_static_audit.py & M0 benchmark) ---

def build_static_audit_packet(
    target_mods: list[str],
    *,
    physproof_dir: Path,
    imports_by_mod: dict[str, list[str]],
    decls_by_mod: dict[str, list[dict[str, Any]]],
    raw_src_by_mod: dict[str, str],
    include_proof_body: bool = True,
    max_tokens: int = MAX_PACKET_TOKENS,
    vendor_stub_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed, narrative-stripped static audit packet with 2+-hop transitive defs."""
    elision_receipts: list[dict[str, Any]] = []
    target_sections: list[dict[str, Any]] = []

    for m in target_mods:
        raw_src = raw_src_by_mod.get(m, "")
        elided_code, rec = elide_large_numeric_payloads(raw_src)
        elision_receipts.extend({"module": m, **r} for r in rec)
        if include_proof_body:
            rendered = elided_code
        else:
            # Warrant-fidelity blind isolation: signatures + data defs ONLY (no proof bodies, no prose)
            decls = parse_declarations(elided_code)
            rendered_parts: list[str] = []
            for d in decls:
                if d["kind"] in DECL_KINDS_DATA:
                    rendered_parts.append(d["full_text"])
                else:
                    rendered_parts.append(d["signature"])
            rendered = "\n\n".join(rendered_parts)
        target_sections.append({
            "module": m,
            "code": rendered,
            "elided": bool(rec),
            "estimated_tokens": estimate_tokens(rendered),
        })

    trans = slice_transitive_defs(
        target_mods,
        imports_by_mod,
        decls_by_mod,
        include_target_proof_bodies=include_proof_body,
    )
    if trans["truncated_defs"] != 0:
        raise RuntimeError(f"Fail-closed: {trans['truncated_defs']} truncated 2+-hop project defs")

    one_hop_digests = [
        build_exported_interface_digest_v2(
            hm,
            decls_by_mod.get(hm, []),
            imports_by_mod.get(hm, []),
            "",  # narrative-stripped
        )
        for hm in trans["one_hop_imports"]
    ]

    packet: dict[str, Any] = {
        "schema": "physproof-static-audit-packet/v2",
        "narrative_stripped": True,
        "include_proof_body": include_proof_body,
        "target_modules": target_mods,
        "targets": target_sections,
        "one_hop_interface_digests": one_hop_digests,
        "transitive_data_defs": trans["transitive_data_defs"],
        "hop_2plus_def_count": trans["hop_2plus_def_count"],
        "truncated_defs": 0,
        "elision_receipts": elision_receipts,
        "vendor_boundary_summary": vendor_stub_summary or {},
    }
    serialized = json.dumps(packet, ensure_ascii=False)
    est_tok = estimate_tokens(serialized)
    packet["estimated_tokens"] = est_tok
    if est_tok > max_tokens:
        raise RuntimeError(
            f"Fail-closed packet token cap exceeded for {target_mods}: {est_tok} > {max_tokens}"
        )
    return packet


# --- Standalone Slice-Only / Full Observatory CLI ---

def _build_all_module_tables(
    physproof_dir: Path,
    git_rev: str | None,
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, str]]:
    """Parse all modules from `git_rev` (or disk if None) into AST + import tables."""
    git_cache: dict[str, str] = {}
    if git_rev is not None:
        mod_map = list_committed_modules(physproof_dir, git_rev)
    else:
        mod_map = {}
        if (physproof_dir / "PhysProof.lean").is_file():
            mod_map["PhysProof"] = "PhysProof.lean"
        for p in sorted((physproof_dir / "PhysProof").rglob("*.lean")):
            rel = p.relative_to(physproof_dir).as_posix()
            mod_map[path_to_module(rel)] = rel
        ep_root = physproof_dir / "vendor" / "elliptic-pde"
        if ep_root.is_dir():
            for p in sorted(ep_root.rglob("*.lean")):
                rel = p.relative_to(physproof_dir).as_posix()
                mod_map[path_to_module(rel)] = rel

    all_mods = sorted(mod_map.keys())
    mod_set = set(all_mods)
    raw_src_by_mod: dict[str, str] = {}
    raw_imports_by_mod: dict[str, list[str]] = {}
    imports_by_mod: dict[str, list[str]] = {}
    decls_by_mod: dict[str, list[dict[str, Any]]] = {}
    ast_by_mod: dict[str, dict[str, Any]] = {}

    for m in all_mods:
        src = read_module_source(m, physproof_dir, git_rev=git_rev, git_blob_cache=git_cache) or ""
        raw_src_by_mod[m] = src
        elided_code, el_rec = elide_large_numeric_payloads(src)
        code = elided_code
        raw_imps = IMPORT_RE.findall(code)
        raw_imports_by_mod[m] = raw_imps
        imports_by_mod[m] = [imp for imp in raw_imps if imp in mod_set and imp != m]
        decls = parse_declarations(code)
        decls_by_mod[m] = decls
        ast_by_mod[m] = {
            "header": extract_module_docstring(src)[:260],
            "imports": raw_imps,
            "decl_names": [d["name"] for d in decls],
            "signatures": [" ".join(d["signature"].split()) for d in decls],  # NO [:28] truncation!
            "total_ast_decls": len(decls),
            "tactics": [t for t, _ in Counter(TACTIC_ATOM_RE.findall(code)).most_common(6)] or ["exact", "simp"],
            "loc": len(src.splitlines()),
            "elision_receipts": el_rec,
            "estimated_code_tokens": estimate_tokens(code),
        }

    return all_mods, raw_imports_by_mod, imports_by_mod, decls_by_mod, ast_by_mod, raw_src_by_mod


def _render_cone_context_markdown(
    cone: dict[str, Any],
    ast_by_mod: dict[str, dict[str, Any]],
    decls_by_mod: dict[str, list[dict[str, Any]]],
    imports_by_mod: dict[str, list[str]],
    *,
    max_tokens: int = MAX_PACKET_TOKENS,
) -> tuple[str, dict[str, Any]]:
    """Render full-precision 1-hop + 2+-hop static cone packet markdown (fail-closed <= 140K)."""
    cid = cone["cone_id"]
    target_mods = cone["modules"]
    # For kernel_only umbrella cones (e.g. PhysProof.All, RootGates), use 1-hop ExportedInterfaceDigestV2
    # so a single root harness cone does not pull the entire 1,828-module repo into one packet.
    is_tier_k_cone = cone.get("coverage_tier") == "kernel_only"
    if is_tier_k_cone:
        one_hop_set: set[str] = set()
        for m in target_mods:
            for imp in imports_by_mod.get(m, []):
                if imp not in target_mods:
                    one_hop_set.add(imp)
        one_hop_sorted = sorted(one_hop_set)
        lines = [
            f"# Tier-K Cone Packet `{cid}` ({cone['band']} · depths [{cone['depth_min']}..{cone['depth_max']}] · {len(target_mods)} modules)",
            "",
            f"## 1-Hop Imported Interfaces ({len(one_hop_sorted)} modules; umbrella 2+-hop expansion disabled for kernel_only)",
        ]
        for hm in one_hop_sorted:
            hai = ast_by_mod[hm]
            lines.append(f"- `{hm}` ({hai['total_ast_decls']} decls)")
        lines.extend(["", "## Target Tier-K Cone Modules (Full Signatures, Zero `sigs[:28]` Cap)"])
        for m in target_mods:
            ai = ast_by_mod[m]
            lines.append(f"### `{m}` (loc={ai['loc']}, decls={ai['total_ast_decls']}, code_tok={ai['estimated_code_tokens']})")
            if ai.get("elision_receipts"):
                lines.append(f"- **Numeric Elision Audit:** `{json.dumps(ai['elision_receipts'], separators=(',', ':'))}`")
            lines.append("```lean")
            for sig in ai["signatures"]:
                lines.append(sig)
            lines.append("```")
        text = "\n".join(lines) + "\n"
        est_tok = estimate_tokens(text)
        if est_tok > max_tokens:
            raise RuntimeError(f"Fail-closed: Tier-K cone {cid} packet {est_tok} tokens exceeds {max_tokens}")
        return text, {
            "cone_id": cid,
            "band": cone["band"],
            "estimated_tokens": est_tok,
            "one_hop_count": len(one_hop_sorted),
            "transitive_def_count": 0,
            "hop_2plus_def_count": 0,
            "truncated_defs": 0,
        }

    trans = slice_transitive_defs(target_mods, imports_by_mod, decls_by_mod, include_target_proof_bodies=True)
    if trans["truncated_defs"] != 0:
        raise RuntimeError(f"Fail-closed: cone {cid} truncated {trans['truncated_defs']} 2+-hop defs")

    lines = [
        f"# Cone Packet `{cid}` ({cone['band']} · depths [{cone['depth_min']}..{cone['depth_max']}] · {len(target_mods)} modules)",
        "",
        "## 1-Hop Exported Interface Digest V2",
    ]
    for hm in trans["one_hop_imports"]:
        hai = ast_by_mod[hm]
        lines.append(f"### `{hm}` ({hai['total_ast_decls']} decls)")
        for sig in hai["signatures"]:
            lines.append(f"- `{sig[:260]}`")

    lines.extend(["", f"## 2+-Hop Transitive Project Data Definitions ({trans['hop_2plus_def_count']} defs, 0 truncated)"])
    for d in trans["transitive_data_defs"]:
        if d["hop"] >= 1:
            lines.extend([
                f"### [hop={d['hop']}] `{d['module']}.{d['name']}` ({d['kind']})",
                "```lean",
                d["body"],
                "```",
            ])

    lines.extend(["", "## Target Cone Modules (Signatures, Elided Numeric Audits, Zero `sigs[:28]` Cap)"])
    for m in target_mods:
        ai = ast_by_mod[m]
        lines.append(f"### `{m}` (loc={ai['loc']}, decls={ai['total_ast_decls']}, code_tok={ai['estimated_code_tokens']})")
        if ai.get("elision_receipts"):
            lines.append(f"- **Numeric Elision Audit:** `{json.dumps(ai['elision_receipts'], separators=(',', ':'))}`")
        lines.append("```lean")
        for sig in ai["signatures"]:
            lines.append(sig)
        lines.append("```")

    text = "\n".join(lines) + "\n"
    est_tok = estimate_tokens(text)
    if est_tok > max_tokens:
        # Compact 1-hop interface digests first (NEVER truncate 2+-hop project data defs!)
        compact_lines = [
            f"# Cone Packet `{cid}` ({cone['band']} · depths [{cone['depth_min']}..{cone['depth_max']}] · {len(target_mods)} modules)",
            "",
            "## 1-Hop Exported Interface Digest V2 (Names)",
        ]
        for hm in trans["one_hop_imports"]:
            hai = ast_by_mod[hm]
            compact_lines.append(f"- `{hm}`: {', '.join(hai['decl_names'])}")
        compact_lines.extend(["", f"## 2+-Hop Transitive Project Data Definitions ({trans['hop_2plus_def_count']} defs, 0 truncated)"])
        for d in trans["transitive_data_defs"]:
            if d["hop"] >= 1:
                compact_lines.extend([
                    f"### [hop={d['hop']}] `{d['module']}.{d['name']}` ({d['kind']})",
                    "```lean",
                    d["body"],
                    "```",
                ])
        compact_lines.extend(["", "## Target Cone Modules (Full Signatures)"])
        for m in target_mods:
            ai = ast_by_mod[m]
            compact_lines.append(f"### `{m}` (loc={ai['loc']}, decls={ai['total_ast_decls']}, code_tok={ai['estimated_code_tokens']})")
            if ai.get("elision_receipts"):
                compact_lines.append(f"- **Numeric Elision Audit:** `{json.dumps(ai['elision_receipts'], separators=(',', ':'))}`")
            compact_lines.append("```lean")
            for sig in ai["signatures"]:
                compact_lines.append(sig)
            compact_lines.append("```")
        text = "\n".join(compact_lines) + "\n"
        est_tok = estimate_tokens(text)
    if est_tok > max_tokens:
        raise RuntimeError(f"Fail-closed: cone {cid} packet {est_tok} tokens exceeds {max_tokens}")

    meta = {
        "cone_id": cid,
        "band": cone["band"],
        "estimated_tokens": est_tok,
        "one_hop_count": len(trans["one_hop_imports"]),
        "transitive_def_count": len(trans["transitive_data_defs"]),
        "hop_2plus_def_count": trans["hop_2plus_def_count"],
        "truncated_defs": trans["truncated_defs"],
    }
    return text, meta


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compile 114-cone 7-band order-convex quotient-DAG pre-packets and vendor stub digest."
    )
    ap.add_argument("--physproof-dir", type=Path, required=True)
    ap.add_argument("--live-dir", type=Path, default=None)
    ap.add_argument("--system-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--git-rev", type=str, default=None, help="Read committed corpus strictly from git revision (e.g. 3cf2cffb)")
    ap.add_argument("--emit-tier-k", action="store_true", help="Auto-write and 20-gate verify all Tier-K kernel_only dossiers")
    ap.add_argument("--target-authored-cones", type=int, default=TARGET_AUTHORED_CONES)
    ap.add_argument("--target-tier-k-cones", type=int, default=TARGET_TIER_K_CONES)
    ap.add_argument(
        "--swarm-model",
        default=DEFAULT_PHYSPROOF_MODEL,
        help="Model ID for full-corpus dossier swarm (Neon always allowed; Helium allowed strictly when >= 50 modules)",
    )
    ap.add_argument(
        "--emit-m0-split",
        action="store_true",
        help="Emit deterministic stratified 50/50 M0 vacuity calibration/held-out split manifest",
    )
    args = ap.parse_args()

    physproof_dir = args.physproof_dir.resolve()
    out_dir = args.out_dir.resolve()
    system_dir = args.system_dir.resolve() if args.system_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)

    all_mods, raw_imports_by_mod, imports_by_mod, decls_by_mod, ast_by_mod, _ = _build_all_module_tables(
        physproof_dir,
        git_rev=args.git_rev,
    )

    # Load optional live-dir metadata (pillars / pilots / skeletons)
    pilot_mods: set[str] = set()
    pillar_by_mod: dict[str, str] = {m: infer_canonical_pillar(m) for m in all_mods}
    if args.live_dir:
        live_dir = args.live_dir.resolve()
        data_dir = live_dir / "public" / "data"
        env_doc = json.loads((data_dir / "env-manifest.json").read_text(encoding="utf-8"))
        tags_doc = json.loads((data_dir / "tags.json").read_text(encoding="utf-8"))
        hs_by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for h in list(env_doc.get("headlineScopes") or []) + list(tags_doc.get("scopes") or []):
            if isinstance(h, dict) and h.get("module") and h.get("grade"):
                hs_by_mod[str(h["module"])].append(h)
        for m in all_mods:
            pillar_by_mod[m] = infer_canonical_pillar(m, hs_by_mod.get(m))
        dossiers_root = live_dir / "dossiers"
        if dossiers_root.is_dir():
            for dp in dossiers_root.rglob("*.json"):
                if dp.name.startswith("schema."):
                    continue
                try:
                    ddoc = json.loads(dp.read_text(encoding="utf-8"))
                    if isinstance(ddoc, dict) and ddoc.get("module") and ddoc.get("coverage_tier") != "kernel_only":
                        pilot_mods.add(str(ddoc["module"]))
                except Exception:
                    pass

    sig_tokens_map = {m: estimate_tokens("\n".join(ast_by_mod[m]["signatures"])) for m in all_mods}
    cones, dag_stats = partition_order_convex_quotient_dag(
        all_mods,
        pilot_mods,
        imports_by_mod,
        pillar_by_mod,
        target_authored_cones=args.target_authored_cones,
        target_tier_k_cones=args.target_tier_k_cones,
        sig_tokens_by_mod=sig_tokens_map,
    )

    vendor_digest = build_vendor_boundary_stub_digest(raw_imports_by_mod, physproof_dir, system_dir)
    vendor_path = out_dir / "vendor_boundary_stubs.json"
    vendor_path.write_text(json.dumps(vendor_digest, separators=(",", ":")) + "\n", encoding="utf-8")

    manifest_index: list[dict[str, Any]] = []
    packet_stats: list[dict[str, Any]] = []
    max_tok_seen = 0
    for cone in cones:
        cid = cone["cone_id"]
        cdir = out_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        md_text, pmeta = _render_cone_context_markdown(cone, ast_by_mod, decls_by_mod, imports_by_mod)
        (cdir / "context_packet.md").write_text(md_text, encoding="utf-8")
        packet_stats.append(pmeta)
        max_tok_seen = max(max_tok_seen, pmeta["estimated_tokens"])
        manifest_index.append({
            "cone_id": cid,
            "tier": cone["tier"],
            "coverage_tier": cone["coverage_tier"],
            "band": cone["band"],
            "depth_min": cone["depth_min"],
            "depth_max": cone["depth_max"],
            "primary_pillar": cone["primary_pillar"],
            "label": cone["label"],
            "module_count": len(cone["modules"]),
            "modules": cone["modules"],
        })

    # Verify large cert modules stay under 18K tokens post-elision
    cert_token_checks: dict[str, int] = {}
    for cert_mod in (
        "PhysProof.Targets.NeuralControl.KernelReplay.Toffoli3Q6DCert",
        "PhysProof.Targets.NeuralControl.KernelReplay.Quadrotor6DCert",
    ):
        if cert_mod in ast_by_mod:
            tok = ast_by_mod[cert_mod]["estimated_code_tokens"]
            cert_token_checks[cert_mod] = tok
            if tok >= MAX_CERT_MODULE_TOKENS:
                raise RuntimeError(
                    f"Fail-closed: elided cert module {cert_mod} = {tok} tokens >= {MAX_CERT_MODULE_TOKENS}"
                )

    summary = {
        "schema": "physproof-slicer-report/v2",
        "git_rev": args.git_rev,
        **dag_stats,
        "max_packet_tokens": max_tok_seen,
        "token_cap": MAX_PACKET_TOKENS,
        "total_truncated_defs": sum(p["truncated_defs"] for p in packet_stats),
        "vendor_stub_bytes": vendor_digest["serialized_bytes"],
        "vendor_stub_cap_bytes": MAX_VENDOR_STUB_BYTES,
        "vendor_endpoint_count": vendor_digest["total_endpoints"],
        "vendor_counts_by_package": vendor_digest["counts_by_package"],
        "cert_module_tokens_after_elision": cert_token_checks,
    }
    (out_dir / "cones_index.json").write_text(json.dumps(manifest_index, indent=2) + "\n", encoding="utf-8")
    total_corpus_mods = sum(int(c["module_count"]) for c in manifest_index)
    swarm_spec = validate_corpus_swarm_model(args.swarm_model, max(1, total_corpus_mods))
    (out_dir / "swarm_model_policy.json").write_text(
        json.dumps(swarm_spec.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.emit_m0_split:
        m0_mods = [m for c in manifest_index for m in c["modules"]]
        m0_pillars = {m: str(c["primary_pillar"]) for c in manifest_index for m in c["modules"]}
        m0_split = build_m0_vacuity_split(m0_mods, m0_pillars)
        (out_dir / "m0_vacuity_split.json").write_text(
            json.dumps(m0_split.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    (out_dir / "slicer_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
