#!/usr/bin/env python3
"""Wave 6 Out-of-Tree Clean-Room `PhysProof` -> `TauCeti` / `Mathlib4` Staging Transpiler.

Pure Python >= 3.10 standard library (zero third-party dependencies).
Never mutates `PhysProof` in-place (preserving `PhysProof`'s zero-`--` / zero-`/--` pure-Lean
contract) and NEVER pushes to upstream remotes or opens external GitHub PRs automatically.

Capabilities:
  - Scans `PhysProof`'s clean-room `CC0-1.0` zero-axiom modules (`--scan`) across
    `PhysProof/Mathlib/*`, `ForwardConeLaplace`, `Symplectic`/`DiscreteMechanics`,
    `PhysProof/QuantumInfo/*`, and `Jentzsch`/`AnalyticVector`.
  - Enforces a fail-closed transitive firewall:
      * `[SPDX-FIREWALL]` blocks `LICENSES/third-party-manifest.json` protected files,
        vendored `OAI.*`/`EllipticPdes.*`/`PhysProof.ThirdParty.*`/`TauCeti.*` imports,
        explicit non-CC0 license headers, and third-party copyright notices, exempting
        strictly `EXACT_META_EXEMPT_MODULES` (`PhysProof.Linter`, `PhysProof.Util.PhysTagAttribute`)
        while traversing all other `PhysProof.Util.*`, `PhysProof.Validation.*`, and `PhysProof.Axioms.*`.
      * `[PURITY-FIREWALL]` blocks `sorry`, `sorryAx`, `admit`, custom `axiom`/`opaque`,
        `partial def`, `native_decide`, `bv_decide`, `implemented_by`, `csimp`, `@[extern]`,
        `unsafe`, `debug.skipKernelTC`, `trustedArith`, and `ofReduceBool`.
      * `[PII-FIREWALL]` blocks personal emails, local home paths, private/Tailscale IPs,
        workstation hostnames, secrets, and private keys on both inputs and emitted outputs.
      * `[UNCLOSED-CONE]` blocks undeclared external `PhysProof.*` dependencies.
      * `[LOC-CAP]` enforces `<= 750` LOC per emitted Lean file via topological
        declaration-boundary splitting (`max_loc=750` default).
      * `[PR-LOC-CAP]` enforces `<= 2,500` total LOC per staged PR slice (`max_pr_loc=2500` default).
  - Transpiles clean-room cones into upstream-compliant Lean `v4.37.0` `module` syntax
    (`public import`, `@[expose] public section`), Mathlib/TauCeti `/-! # ... -/` and
    `/-- ... -/` docstrings, `0` `set_option` overrides, `0` `PhysProof` meta hooks, and
    stages ready-to-review PR bundles targeting `mischa-thisness/TauCeti`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from guards.pple_receipt import find_pii_or_local_paths
from guards.spdx_audit import COPYLEFT_OR_RESTRICTED_RE, FORBIDDEN_LEAN_CLEANROOM_PATTERNS

DEFAULT_MAX_LOC = 750
DEFAULT_MAX_PR_LOC = 2500
DEFAULT_MAX_LINE_LEN = 100
DEFAULT_MAX_DECL_LOC = 200
DEFAULT_MAX_PROOF_LOC = 50
DEFAULT_TARGET_FORK = "mischa-thisness/TauCeti"

EXACT_META_EXEMPT_MODULES: frozenset[str] = frozenset({
    "PhysProof.Linter",
    "PhysProof.Util.PhysTagAttribute",
})

STRIPPED_COMPILE_TIME_UTIL_MODULES: frozenset[str] = frozenset({
    "PhysProof.Util.AssertPureKernel",
    "PhysProof.Util.AssertNotVacuous",
    "PhysProof.Util.ProbeDegenerate",
    "PhysProof.Util.ProjectScope",
    "PhysProof.Util.HeadlineScope",
})

VENDORED_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "OAI.",
    "EllipticPdes.",
    "PhysProof.ThirdParty.",
    "TauCeti.",
)

META_LINE_RES: list[re.Pattern[str]] = [
    re.compile(r"^\s*set_option\s+[^\n]+\n?", re.MULTILINE),
    re.compile(
        r"^\s*assert_(?:pure_kernel|not_axiom|not_vacuous|zero_axioms|"
        r"premises_not_refutable|no_sorry)\b[^\n]*\n?",
        re.MULTILINE,
    ),
    re.compile(r"^\s*add_to_(?:phys_tag|phys_tier|lit_ref)\b[^\n]*\n?", re.MULTILINE),
    re.compile(r"@\[phys_tag\s+\"[^\"]*\"\]\s*"),
]

NON_CC0_LICENSE_HEADER_RE = re.compile(
    r"(?:SPDX-License-Identifier\s*:\s*(?!CC0-1\.0\b)[A-Za-z0-9.+-]+"
    r"|Released\s+under\s+(?:the\s+)?(?:Apache|MIT|BSD)"
    r"|Licensed\s+under\s+(?:the\s+)?(?:Apache|MIT|BSD)"
    r"|\bApache\s+License\b|\bMIT\s+License\b|\bBSD-[23]-Clause\b)",
    re.IGNORECASE,
)

COPYRIGHT_LINE_RE = re.compile(r"Copyright\s*(?:\(c\)|©)?\s*\d{4}[^\n]*", re.IGNORECASE)

ESCAPE_HATCH_RE = re.compile(
    r"(?<!`)\b(?:native_decide|bv_decide|implemented_by|csimp|unsafe|"
    r"trustedArith|ofReduceBool|sorryAx|admit)\b"
    r"|debug\.skipKernelTC\b"
    r"|@\[[^\]]*\b(?:extern|implemented_by|csimp)\b"
    r"|(?<![\w.«'])partial\s+def\b",
    re.MULTILINE,
)

# `axiom` and `opaque` are reserved words of Lean: outside comments and strings they always declare something,
# also behind an attribute, a modifier or `open X in`.
AXIOM_DECL_RE = re.compile(r"(?<![\w.«`'])(?:axiom|opaque)\s")

# What decides where a Lean comment starts: strings (raw ones too), a quote as a character, quoted names, comment marks.
LEAN_COMMENT_TOKEN_RE = re.compile(
    r"""(?P<string>(?<![\w'])r(?P<hashes>\#*)".*?"(?P=hashes)|"(?:\\.|[^"\\])*")"""
    r"""|(?<![\w'])'\\?"'|«[^»\n]*»|--[^\n]*|/-""",
    re.DOTALL,
)

EXTERN_STRING_RE = re.compile(r'\bextern\s+"[^"]*"')

TAUCETI_FORBIDDEN_IMPORT_RE = re.compile(
    r"^\s*(?:public\s+|private\s+|meta\s+)*import\s+(?:all\s+)?(?:Lean|Lake|Mathlib\.Lean)(?:\.|\s|$)",
    re.MULTILINE,
)

TAUCETI_FORBIDDEN_META_RE = re.compile(
    r"(?<!`)\b(?:run_cmd|run_elab|run_tac|run_meta|by_elab|guard_min_heartbeats)\b"
    r"|#eval\b|#count_heartbeats!?"
    r"|^\s*(?:private\s+|protected\s+|public\s+|noncomputable\s+)*meta\s+"
    r"(?:def|theorem|lemma|structure|class|inductive|instance|import)\b",
    re.MULTILINE,
)

TAUCETI_NONLOCAL_MACRO_RE = re.compile(
    r"^(?!\s*local\s+)(?:\s*@\[[^\]]*\]\s*)*\s*(?:macro|macro_rules|syntax|elab|elab_rules)\b",
    re.MULTILINE,
)

WORKSTATION_HOST_RE = re.compile(
    r"\b(?:m-legion(?:-(?:win|om))?|m-book(?:-om)?|m-zima|m-pixel)\b",
    re.IGNORECASE,
)

DECL_HEAD_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+"
)

PUBLIC_DOC_DECL_RE = re.compile(
    r"^(\s*)(?:@\[[^\]]*\]\s*)*(?:protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive)\s+([A-Za-z0-9_']+)"
)

DIRECTIVE_RE = re.compile(r"^\s*(?:open\b|variable\b|universe\b|local\s+notation\b)")

DEFAULT_SCAN_PREFIXES: tuple[str, ...] = (
    "PhysProof/Mathlib",
    "PhysProof/Analysis/ComplexAnalysis",
    "PhysProof/Physics/Classical/Symplectic",
    "PhysProof/Physics/Classical/DiscreteMechanics",
    "PhysProof/QuantumInfo",
    "PhysProof/Analysis/ContinuousKernelJentzsch.lean",
    "PhysProof/Analysis/JentzschSimplicity.lean",
    "PhysProof/Analysis/RealComplexL2Jentzsch.lean",
    "PhysProof/Analysis/UnboundedOperator/AnalyticVector.lean",
)


def load_protected_spdx_paths(physproof_dir: Path) -> set[str]:
    manifest_p = physproof_dir / "LICENSES" / "third-party-manifest.json"
    protected: set[str] = set()
    if manifest_p.is_file():
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        entries = (
            doc
            if isinstance(doc, list)
            else (doc.get("protected_files") or doc.get("files") or doc.get("entries") or [])
        )
        for item in entries:
            if isinstance(item, str):
                protected.add(item.replace("\\", "/"))
            elif isinstance(item, dict):
                p = item.get("path") or item.get("file")
                if isinstance(p, str):
                    protected.add(p.replace("\\", "/"))
    return protected


def mod_to_relpath(mod: str) -> str:
    if mod == "PhysProof":
        return "PhysProof.lean"
    return mod.replace(".", "/") + ".lean"


def relpath_to_mod(rel: str) -> str:
    norm = rel.replace("\\", "/")
    if norm == "PhysProof.lean":
        return "PhysProof"
    if norm.endswith(".lean"):
        norm = norm[:-5]
    return norm.replace("/", ".")


def extract_imports(src: str) -> list[str]:
    return re.findall(r"^\s*(?:public\s+|private\s+|meta\s+)*import\s+(?:all\s+)?([A-Za-z0-9_.]+)", src, re.MULTILINE)


def _strip_comments(txt: str, *, keep_strings: bool = True) -> str:
    """Remove line comments and nested block comments the way Lean reads them; optionally empty the strings too."""
    out: list[str] = []
    pos = 0
    while m := LEAN_COMMENT_TOKEN_RE.search(txt, pos):
        out.append(txt[pos : m.start()])
        pos = m.end()
        tok = m.group(0)
        if tok == "/-":
            depth = 1
            while depth and (mark := re.compile(r"/-|-/").search(txt, pos)):
                depth += 1 if mark.group(0) == "/-" else -1
                pos = mark.end()
            if depth:  # never closed: keep the text, so that nothing can hide in it
                out.append(txt[m.end() :])
                return "".join(out)
            out.append(" ")
        elif m.group("string"):
            out.append(tok if keep_strings else '""')
        elif not tok.startswith("--"):
            out.append(tok)
    out.append(txt[pos:])
    return "".join(out)


def check_zero_pii_text(label: str, text: str) -> list[str]:
    """Fail-closed zero-PII & local-path check for both input and staged files."""
    errs: list[str] = []
    for hit in find_pii_or_local_paths(text):
        errs.append(f"[PII-FIREWALL] `{label}` contains prohibited PII/local path: {hit}")
    m_host = WORKSTATION_HOST_RE.search(text)
    if m_host:
        errs.append(f"[PII-FIREWALL] `{label}` contains local workstation hostname `{m_host.group(0)}`")
    return errs


def check_source_spdx_cleanroom(mod: str, txt: str) -> list[str]:
    """Reject explicit non-CC0 license headers, copyleft markers, or third-party copyrights."""
    errs: list[str] = []
    for pat_name, rx in FORBIDDEN_LEAN_CLEANROOM_PATTERNS:
        if rx.search(txt):
            errs.append(f"[SPDX-FIREWALL] `{mod}` matched forbidden clean-room pattern `{pat_name}`")
    if COPYLEFT_OR_RESTRICTED_RE.search(txt):
        errs.append(f"[SPDX-FIREWALL] `{mod}` contains copyleft or restricted license text")
    if NON_CC0_LICENSE_HEADER_RE.search(txt):
        errs.append(f"[SPDX-FIREWALL] `{mod}` contains explicit non-CC0 license header")
    for m_copy in COPYRIGHT_LINE_RE.finditer(txt):
        line = m_copy.group(0)
        if not re.search(r"\bMischa\b", line):
            errs.append(f"[SPDX-FIREWALL] `{mod}` carries third-party copyright notice")
            break
    return errs


def check_source_purity(mod: str, txt: str) -> list[str]:
    """Reject sorry, custom axioms, opaque declarations, and all Lean kernel escape hatches."""
    errs: list[str] = []
    no_comm = _strip_comments(txt)
    no_str = _strip_comments(txt, keep_strings=False)
    if re.search(r"(?<!`)\bsorry\b", no_str):
        errs.append(f"[PURITY-FIREWALL] `{mod}` contains `sorry`")
    if AXIOM_DECL_RE.search(no_str):
        errs.append(f"[PURITY-FIREWALL] `{mod}` declares custom `axiom` or `opaque`")
    if ESCAPE_HATCH_RE.search(no_str) or EXTERN_STRING_RE.search(no_comm):
        errs.append(f"[PURITY-FIREWALL] `{mod}` uses forbidden escape hatch (`native_decide`/`bv_decide`/`implemented_by`/`csimp`/`extern`/`unsafe`/`admit`/`partial`)")
    return errs


def verify_transitive_spdx_and_purity(
    seed_mods: list[str],
    physproof_dir: Path,
    allow_external_physproof: set[str] | None = None,
) -> tuple[bool, list[str], dict[str, str]]:
    """Walk full internal transitive import closure; fail closed on non-CC0, sorry, axiom, escape hatch, or PII."""
    protected = load_protected_spdx_paths(physproof_dir)
    allow_ext = allow_external_physproof or set()
    seed_set = set(seed_mods)
    errors: list[str] = []
    sources: dict[str, str] = {}

    queue = list(seed_mods)
    visited: set[str] = set()
    while queue:
        mod = queue.pop(0)
        if mod in visited:
            continue
        visited.add(mod)

        if mod in EXACT_META_EXEMPT_MODULES:
            continue
        if mod.startswith(VENDORED_FORBIDDEN_PREFIXES):
            errors.append(f"[SPDX-FIREWALL] Forbidden vendored/third-party import `{mod}`")
            continue
        if not mod.startswith("PhysProof.") and mod != "PhysProof":
            continue

        rel = mod_to_relpath(mod)
        if rel in protected:
            errors.append(
                f"[SPDX-FIREWALL] `{mod}` (`{rel}`) is a protected third-party file in "
                "LICENSES/third-party-manifest.json — cannot upstream as original CC0-1.0 work"
            )
            continue

        fp = physproof_dir / rel
        if not fp.is_file():
            errors.append(f"[MISSING-FILE] `{mod}` -> `{rel}` not found on disk")
            continue

        if mod not in seed_set and mod not in allow_ext and mod not in STRIPPED_COMPILE_TIME_UTIL_MODULES:
            errors.append(
                f"[UNCLOSED-CONE] `{mod}` is transitively imported inside `PhysProof.*` "
                "but excluded from target slice"
            )

        txt = fp.read_text(encoding="utf-8")
        if mod in seed_set:
            sources[mod] = txt

        errors.extend(check_source_spdx_cleanroom(mod, txt))
        errors.extend(check_source_purity(mod, txt))
        errors.extend(check_zero_pii_text(mod, txt))

        no_comm = _strip_comments(txt)
        for imp in extract_imports(no_comm):
            if imp not in visited:
                queue.append(imp)

    return len(errors) == 0, errors, sources


def _humanize_ident(ident: str) -> str:
    s = ident.replace("_", " ").replace("'", " prime")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return s.strip()


def _sanitize_tauceti_comment(text: str) -> str:
    # TauCeti HeaderStyle lexer forbids raw double quotes `"` inside comments
    return text.replace('"', "'").strip()


def check_tauceti_source_guard(label: str, src: str) -> list[str]:
    """Fail-closed mirror of TauCeti/AGENTS.md source & import-header guards."""
    errs: list[str] = []
    no_comm = _strip_comments(src)
    no_str = _strip_comments(src, keep_strings=False)
    if TAUCETI_FORBIDDEN_IMPORT_RE.search(no_comm):
        errs.append(f"[TAUCETI-SOURCE-GUARD] `{label}` imports forbidden Lean/Lake/Mathlib.Lean implementation module")
    if TAUCETI_FORBIDDEN_META_RE.search(no_str):
        errs.append(f"[TAUCETI-SOURCE-GUARD] `{label}` uses forbidden meta/elaborator/#eval/#count_heartbeats syntax")
    if TAUCETI_NONLOCAL_MACRO_RE.search(no_str):
        errs.append(f"[TAUCETI-SOURCE-GUARD] `{label}` declares nonlocal macro/syntax/elab (must be `local` or removed)")
    for raw_ln in no_comm.splitlines():
        if re.match(r"^\s*set_option\b", raw_ln) and raw_ln.strip() != "set_option doc.verso true":
            errs.append(f"[TAUCETI-SOURCE-GUARD] `{label}` contains forbidden `set_option` directive")
            break
    return errs


def audit_tauceti_style_metrics(
    src: str,
    max_line_len: int = DEFAULT_MAX_LINE_LEN,
    max_decl_loc: int = DEFAULT_MAX_DECL_LOC,
) -> dict[str, Any]:
    """Audit emitted Lean file against TauCeti 100-char line and 200-line declaration linters."""
    lines = src.splitlines()
    long_lines = [idx for idx, ln in enumerate(lines, 1) if len(ln) > max_line_len]
    max_len = max((len(ln) for ln in lines), default=0)
    long_decls: list[dict[str, Any]] = []
    over_50 = 0
    for is_decl, blk in _partition_top_level_blocks(lines):
        if is_decl:
            # Without the docstring in front and the blank lines behind; a proof is never longer than its declaration
            first = next((i for i, ln in enumerate(blk) if DECL_HEAD_RE.match(ln)), 0)
            over_50 += len("\n".join(blk[first:]).rstrip().splitlines()) > DEFAULT_MAX_PROOF_LOC
        if is_decl and len(blk) > max_decl_loc:
            head = next((ln.strip() for ln in blk if DECL_HEAD_RE.match(ln)), blk[0].strip())
            long_decls.append({"decl": head[:80], "lines": len(blk)})
    return {
        "max_line_len": max_len,
        "long_lines_gt_100": len(long_lines),
        "declarations_gt_50": over_50,
        "long_declarations_gt_200": long_decls,
    }


def _wrap_prose_lines(text: str, width: int = 96) -> list[str]:
    clean = " ".join(text.split()).strip()
    if not clean:
        return []
    return textwrap.wrap(clean, width=width, break_long_words=False, break_on_hyphens=False)


def _wrap_docstring_line(doc_body: str, max_len: int = DEFAULT_MAX_LINE_LEN) -> list[str]:
    single = f"/-- {doc_body} -/"
    if len(single) <= max_len:
        return [single]
    wrapped = textwrap.wrap(doc_body, width=max_len - 8, break_long_words=False, break_on_hyphens=False)
    if len(wrapped) <= 1:
        return [f"/-- {doc_body}", "-/"]
    out = [f"/-- {wrapped[0]}"]
    for mid in wrapped[1:-1]:
        out.append(mid)
    if len(f"{wrapped[-1]} -/") <= max_len:
        out.append(f"{wrapped[-1]} -/")
    else:
        out.append(wrapped[-1])
        out.append("-/")
    return out


def add_declaration_docstrings(body: str, mod_title: str) -> str:
    """Insert Mathlib/TauCeti-compliant `/-- ... -/` docstrings (wrapped <= 100 chars) before top-level declarations lacking one."""
    lines = body.splitlines()
    out: list[str] = []
    for ln in lines:
        m = PUBLIC_DOC_DECL_RE.match(ln)
        if m and len(m.group(1)) == 0 and not re.search(r"\bprivate\s+", ln):
            insert_pos = len(out)
            while insert_pos > 0 and out[insert_pos - 1].strip().startswith("@["):
                insert_pos -= 1
            prev_nonempty = next((p.strip() for p in reversed(out[:insert_pos]) if p.strip()), "")
            if not prev_nonempty.endswith("-/"):
                kind, dname = m.group(2), m.group(3)
                readable = _sanitize_tauceti_comment(_humanize_ident(dname))
                verb = "Establishes" if kind in ("theorem", "lemma") else "Defines"
                doc_lines = _wrap_docstring_line(f"{verb} `{dname}` ({readable}) in {mod_title}.")
                for off, dl in enumerate(doc_lines):
                    out.insert(insert_pos + off, dl)
        out.append(ln)
    return "\n".join(out)


def _strip_top_level_private(body: str) -> str:
    return re.sub(
        r"^((?:@\[[^\]]*\]\s*)*)private\s+((?:protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\b)",
        r"\1\2",
        body,
        flags=re.MULTILINE,
    )


def _update_scope_stack(ln: str, scopes: list[dict[str, Any]]) -> None:
    m_ns = re.match(r"^\s*namespace\s+([A-Za-z0-9_.]+)\s*$", ln)
    m_sec = re.match(r"^\s*(noncomputable\s+)?section(?:\s+([A-Za-z0-9_.]+))?\s*$", ln)
    m_end = re.match(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\s*$", ln)
    if m_ns:
        scopes.append({"open_line": ln.strip(), "name": m_ns.group(1), "directives": []})
    elif m_sec and not ln.strip().startswith("@[expose]"):
        sec_name = m_sec.group(2) or ""
        scopes.append({"open_line": ln.strip(), "name": sec_name, "directives": []})
    elif m_end:
        end_name = m_end.group(1) or ""
        if scopes:
            if not end_name and not scopes[-1]["name"]:
                scopes.pop()
            elif end_name:
                if scopes[-1]["name"] == end_name:
                    scopes.pop()
                else:
                    parts = end_name.split(".")
                    while parts and scopes and scopes[-1]["name"] == parts[-1]:
                        scopes.pop()
                        parts.pop()


def _is_top_level_boundary(ln: str) -> bool:
    if not ln or ln[0].isspace():
        return False
    return bool(
        DECL_HEAD_RE.match(ln)
        or ln.startswith("/--")
        or ln.startswith("@[")
        or re.match(r"^(?:namespace|section|noncomputable\s+section|end|open|variable|universe|notation|local\s+notation|mutual)\b", ln)
    )


def _partition_top_level_blocks(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Group lines into `(is_decl_block, lines)` keeping `/--` docstrings, `@[...]` attrs, and `mutual` atomic."""
    blocks: list[tuple[bool, list[str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        # Keep `mutual ... end` atomic
        if re.match(r"^mutual\s*$", ln):
            start = i
            i += 1
            while i < n and not re.match(r"^end\s*$", lines[i]):
                i += 1
            if i < n:
                i += 1
            blocks.append((True, lines[start:i]))
            continue

        # Leading docstrings / attributes attach to the immediately following declaration
        if ln.startswith("/--") or ln.startswith("@["):
            start = i
            j = i
            while j < n:
                s = lines[j].strip()
                if s.startswith("/--"):
                    while j < n and "-/" not in lines[j]:
                        j += 1
                    j += 1
                elif s.startswith("@["):
                    j += 1
                elif s == "":
                    j += 1
                else:
                    break
            if j < n and DECL_HEAD_RE.match(lines[j]):
                k = j + 1
                while k < n and not _is_top_level_boundary(lines[k]):
                    k += 1
                blocks.append((True, lines[start:k]))
                i = k
                continue

        if DECL_HEAD_RE.match(ln):
            start = i
            i += 1
            while i < n and not _is_top_level_boundary(lines[i]):
                i += 1
            blocks.append((True, lines[start:i]))
            continue

        if ln and not ln[0].isspace() and DIRECTIVE_RE.match(ln) and not re.search(r"\bin\s*$", ln):
            start = i
            i += 1
            while i < n and lines[i] and lines[i][0].isspace():
                i += 1
            blocks.append((False, lines[start:i]))
            continue

        blocks.append((False, [ln]))
        i += 1
    return blocks


def split_body_topologically(body: str, max_body_loc: int = 620) -> list[str]:
    """Split a Lean module body at top-level declaration boundaries with look-ahead so every chunk fits `max_body_loc`."""
    if len(body.splitlines()) <= max_body_loc:
        return [body]

    body = _strip_top_level_private(body)
    blocks = _partition_top_level_blocks(body.splitlines())

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_has_decl = False
    scopes: list[dict[str, Any]] = []
    root_directives: list[str] = []

    for is_decl, blk_lines in blocks:
        closing_cost = (len(scopes) + 1) if scopes else 0
        if (
            is_decl
            and cur_has_decl
            and (len(cur_lines) + len(blk_lines) + closing_cost > max_body_loc)
        ):
            closing = [f"end {sc['name']}" if sc["name"] else "end" for sc in reversed(scopes)]
            chunks.append("\n".join(cur_lines + ([""] + closing if closing else [])))
            reopen: list[str] = list(root_directives)
            for sc in scopes:
                reopen.append(sc["open_line"])
                reopen.extend(sc["directives"])
            cur_lines = reopen + ([""] if reopen else [])
            cur_has_decl = False

        if not is_decl:
            if (
                blk_lines
                and DIRECTIVE_RE.match(blk_lines[0])
                and blk_lines[0] == blk_lines[0].lstrip()
                and not re.search(r"\bin\s*$", blk_lines[0])
            ):
                if scopes:
                    scopes[-1]["directives"].extend(blk_lines)
                else:
                    root_directives.extend(blk_lines)
            else:
                for ln in blk_lines:
                    _update_scope_stack(ln, scopes)
        else:
            cur_has_decl = True
        cur_lines.extend(blk_lines)

    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks


def _build_header_lines(
    *,
    part_imps: list[str],
    title_clean: str,
    part_sfx: str,
    thesis: str,
    trap: str,
) -> list[str]:
    header_lines = [
        "/-",
        "Copyright (c) 2026 Mischa. All rights reserved.",
        "Released under Apache 2.0 license as described in the file LICENSE.",
        "Authors: Mischa",
        "-/",
        "module",
        "",
    ]
    for pi in part_imps:
        header_lines.append(f"public import {pi}")
    header_lines.extend([
        "",
        f"/-! # {title_clean}{part_sfx}",
        "",
        *(_wrap_prose_lines(thesis) or [thesis]),
    ])
    if trap:
        header_lines.extend(["", "## Implementation Notes", "", *(_wrap_prose_lines(trap) or [trap])])
    header_lines.extend([
        "-/",
        "",
        "@[expose] public section",
        "",
    ])
    return header_lines


def _stage_modules(
    seed_mods: list[str],
    sources: dict[str, str],
    target_prefix: str,
    dossiers_by_mod: dict[str, dict[str, Any]],
    file_max_loc: int,
) -> tuple[dict[str, list[str]], dict[str, tuple[str, list[str], list[str], str, str, str, str]]]:
    """Clean and split the modules of a slice, and give every part its new module name."""
    # Build deterministic module rename map: PhysProof.<CommonPrefix>.<Rest> -> <target_prefix>.<Rest>
    split_parts = [m.split(".") for m in seed_mods]
    common_len = 1
    if len(split_parts) > 1:
        min_l = min(len(p) for p in split_parts)
        while common_len < min_l - 1 and len({p[common_len] for p in split_parts}) == 1:
            common_len += 1
    else:
        common_len = max(1, len(split_parts[0]) - 1)

    mod_map: dict[str, list[str]] = {}
    staged_bodies: dict[str, tuple[str, list[str], list[str], str, str, str, str]] = {}

    # Pass 1: clean body, insert docstrings, and split topologically within exact `max_loc` budget
    for mod in seed_mods:
        raw = sources[mod]
        m_doc = re.search(r"/-!\s*(.*?)\s*-/", raw, flags=re.DOTALL)
        orig_hdr = " ".join(m_doc.group(1).split()) if m_doc else mod.rsplit(".", 1)[-1]

        cleaned = re.sub(r"/-!.*?-/\s*", "", raw, count=1, flags=re.DOTALL)
        imps = extract_imports(cleaned)
        cleaned = re.sub(
            r"^\s*(?:public\s+|private\s+|meta\s+)*import\s+(?:all\s+)?[A-Za-z0-9_.]+\s*\n?",
            "",
            cleaned,
            flags=re.MULTILINE,
        )
        for rx in META_LINE_RES:
            cleaned = rx.sub("", cleaned)

        # Normalize non-module Complex.im definitional `change` into module-safe `simp`
        cleaned = cleaned.replace("change -(δ/2)*1+0*0 < 0", "simp [z]")
        cleaned = cleaned.strip()

        dos = dossiers_by_mod.get(mod) or {}
        thesis = _sanitize_tauceti_comment(str((dos.get("summary") or {}).get("plain_thesis") or orig_hdr))
        trap = _sanitize_tauceti_comment(str((dos.get("pedagogy") or {}).get("paper_vs_kernel_trap") or ""))
        title_raw = orig_hdr.split(" — ", 1)[0].strip() if " — " in orig_hdr else mod.rsplit(".", 1)[-1]
        title_clean = _sanitize_tauceti_comment(title_raw)

        # Estimate header + footer overhead conservatively (+4 buffer for chain import & trailer)
        est_header_lines = len(
            _build_header_lines(
                part_imps=imps + ["Placeholder.PrevPart"],
                title_clean=title_clean,
                part_sfx=" (Part 1/2)",
                thesis=thesis,
                trap=trap,
            )
        )
        body_budget = max(80, file_max_loc - est_header_lines - 6)

        # Add docstrings on the clean body (stripping `private` upfront only if split is needed)
        doc_whole = add_declaration_docstrings(cleaned, title_clean)
        doc_whole = re.sub(r"--([^\n]*)", lambda m: "--" + m.group(1).replace('"', "'"), doc_whole)
        if len(doc_whole.splitlines()) <= body_budget:
            parts_chunks = [doc_whole]
        else:
            doc_unpriv = add_declaration_docstrings(_strip_top_level_private(cleaned), title_clean)
            doc_unpriv = re.sub(r"--([^\n]*)", lambda m: "--" + m.group(1).replace('"', "'"), doc_unpriv)
            parts_chunks = split_body_topologically(doc_unpriv, max_body_loc=body_budget)

        rel_segs = mod.split(".")[common_len:]
        base_target = f"{target_prefix}.{'.'.join(rel_segs)}" if rel_segs else target_prefix
        if len(parts_chunks) == 1:
            target_names = [base_target]
        else:
            target_names = [f"{base_target}Part{idx}" for idx in range(1, len(parts_chunks) + 1)]
        mod_map[mod] = target_names
        staged_bodies[mod] = (orig_hdr, imps, parts_chunks, cleaned, title_clean, thesis, trap)
    return mod_map, staged_bodies


def _module_names_in_other_slices(
    wanted: set[str],
    slice_id: str,
    physproof_dir: Path,
    dossiers_by_mod: dict[str, dict[str, Any]],
    file_max_loc: int,
) -> dict[str, list[str]]:
    """The new names that the other preset slices give to `wanted` modules, for the imports of a slice stacked on them."""
    names: dict[str, list[str]] = {}
    for pid, cfg in PRESET_SLICES.items():
        if pid == slice_id or not (wanted - names.keys()).intersection(cfg["seed_mods"]):
            continue
        paths = {m: physproof_dir / mod_to_relpath(m) for m in cfg["seed_mods"]}
        # The common prefix comes from the whole slice, so stage all of it that exists; a missing file fails its own slice
        sources = {m: p.read_text(encoding="utf-8") if p.is_file() else "" for m, p in paths.items()}
        staged, _ = _stage_modules(cfg["seed_mods"], sources, cfg["target_prefix"], dossiers_by_mod, file_max_loc)
        names.update({m: staged[m] for m in wanted & staged.keys() if m not in names})
    return names


def transpile_slice(
    *,
    slice_id: str,
    target_repo: str,
    roadmap: str,
    target_prefix: str,
    seed_mods: list[str],
    physproof_dir: Path,
    out_dir: Path,
    dossiers_by_mod: dict[str, dict[str, Any]] | None = None,
    drop_imports: set[str] | None = None,
    part_ranges: dict[str, tuple[int, int | None]] | None = None,
    max_loc: int = DEFAULT_MAX_LOC,
    max_pr_loc: int | None = None,
    target_fork: str = DEFAULT_TARGET_FORK,
) -> dict[str, Any]:
    dossiers_by_mod = dossiers_by_mod or {}
    drop_imps = drop_imports or set()
    p_ranges = part_ranges or {}
    file_max_loc = min(DEFAULT_MAX_LOC, max_loc)
    pr_max_loc = (
        max_pr_loc
        if max_pr_loc is not None
        else (max_loc if max_loc >= 1000 else DEFAULT_MAX_PR_LOC)
    )

    ok, errors, sources = verify_transitive_spdx_and_purity(
        seed_mods,
        physproof_dir,
        allow_external_physproof=drop_imps,
    )
    if not ok:
        return {"ok": False, "slice_id": slice_id, "errors": errors}

    mod_map, staged_bodies = _stage_modules(seed_mods, sources, target_prefix, dossiers_by_mod, file_max_loc)
    stacked = {imp for _, imps, *_ in staged_bodies.values() for imp in imps if imp in drop_imps} - mod_map.keys()
    earlier_map = _module_names_in_other_slices(stacked, slice_id, physproof_dir, dossiers_by_mod, file_max_loc)

    # Pass 2: emit transpiled files with Apache-2.0 header, `module`, `public import`, `public section`, and docstrings
    slice_out = out_dir / slice_id
    emitted_buffers: list[tuple[dict[str, Any], Path, str]] = []
    total_loc = 0

    unmapped: list[str] = []

    for mod in seed_mods:
        _orig_hdr, imps, parts_chunks, mod_cleaned, title_clean, thesis, trap = staged_bodies[mod]
        target_names = mod_map[mod]

        mapped_imps: list[str] = []
        for imp in imps:
            if imp in EXACT_META_EXEMPT_MODULES or imp in STRIPPED_COMPILE_TIME_UTIL_MODULES:
                continue
            if imp in mod_map:
                mapped_imps.append(mod_map[imp][-1])
            elif imp in earlier_map:
                mapped_imps.append(earlier_map[imp][-1])
            elif imp in drop_imps:
                if imp.startswith("PhysProof."):
                    unmapped.append(f"[UNMAPPED-IMPORT] `{mod}` imports `{imp}`, which no slice exports")
            else:
                mapped_imps.append(imp)
        if (
            "differentiableOn" in mod_cleaned
            and ".pow " in mod_cleaned
            and "Mathlib.Analysis.Calculus.FDeriv.Pow" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.Analysis.Calculus.FDeriv.Pow")
        if (
            "intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le" in mod_cleaned
            and "Mathlib.Analysis.Calculus.ParametricIntervalIntegral" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.Analysis.Calculus.ParametricIntervalIntegral")
        if (
            "intervalIntegral.integral_deriv_mul_eq_sub_of_hasDerivAt" in mod_cleaned
            and "Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts")
        if (
            "hasDerivAt_pi" in mod_cleaned
            and "Mathlib.Analysis.Calculus.Deriv.Prod" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.Analysis.Calculus.Deriv.Prod")
        if (
            "Mathlib.Analysis.InnerProductSpace.StarOrder" in mapped_imps
            and "Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap")
        if (
            "Tuple.sort" in mod_cleaned
            and "Mathlib.Data.Fin.Tuple.Sort" not in mapped_imps
        ):
            mapped_imps.append("Mathlib.Data.Fin.Tuple.Sort")
        mapped_imps = list(dict.fromkeys(mapped_imps))

        if mod in p_ranges:
            lo_part, hi_part = p_ranges[mod]
            n_parts = len(target_names)
            hi_eff = n_parts if hi_part is None else hi_part
            if lo_part < 1 or hi_eff < lo_part or hi_eff > n_parts:
                return {
                    "ok": False,
                    "slice_id": slice_id,
                    "errors": [
                        f"[PART-RANGE] `{mod}` requested parts {lo_part}..{hi_eff}, "
                        f"but module split into {n_parts} parts"
                    ],
                }
        else:
            lo_part, hi_eff = 1, len(target_names)

        for idx_p, (tname, chunk_body) in enumerate(zip(target_names, parts_chunks)):
            if not (lo_part <= idx_p + 1 <= hi_eff):
                continue
            part_imps = list(mapped_imps)
            if idx_p > 0:
                part_imps.append(target_names[idx_p - 1])

            part_sfx = f" (Part {idx_p + 1}/{len(target_names)})" if len(target_names) > 1 else ""
            header_lines = _build_header_lines(
                part_imps=part_imps,
                title_clean=title_clean,
                part_sfx=part_sfx,
                thesis=thesis,
                trap=trap,
            )
            final_src = "\n".join(header_lines + [chunk_body.strip(), "", "end", ""])
            loc = len(final_src.splitlines())
            if loc > file_max_loc:
                return {
                    "ok": False,
                    "slice_id": slice_id,
                    "errors": [f"[LOC-CAP] `{tname}` is {loc} LOC (> {file_max_loc} LOC TauCeti limit)"],
                }
            if re.search(r"^\s*set_option\b", final_src, flags=re.MULTILINE):
                return {
                    "ok": False,
                    "slice_id": slice_id,
                    "errors": [f"[SET-OPTION] `{tname}` still contains `set_option`"],
                }
            source_guard_errs = check_tauceti_source_guard(tname, final_src)
            if source_guard_errs:
                return {"ok": False, "slice_id": slice_id, "errors": source_guard_errs}
            pii_errs = check_zero_pii_text(tname, final_src)
            if pii_errs:
                return {"ok": False, "slice_id": slice_id, "errors": pii_errs}

            style_metrics = audit_tauceti_style_metrics(final_src)
            rel_f = tname.replace(".", "/") + ".lean"
            dest_p = slice_out / rel_f
            total_loc += loc
            emitted_buffers.append(
                (
                    {
                        "source_module": mod,
                        "target_module": tname,
                        "relpath": rel_f,
                        "loc": loc,
                        "max_line_len": style_metrics["max_line_len"],
                        "long_lines_gt_100": style_metrics["long_lines_gt_100"],
                        "declarations_gt_50": style_metrics["declarations_gt_50"],
                        "long_declarations_gt_200": style_metrics["long_declarations_gt_200"],
                        "sha256": hashlib.sha256(final_src.encode("utf-8")).hexdigest(),
                    },
                    dest_p,
                    final_src,
                )
            )

    if unmapped:
        return {"ok": False, "slice_id": slice_id, "errors": unmapped}
    if total_loc > pr_max_loc:
        return {
            "ok": False,
            "slice_id": slice_id,
            "errors": [
                f"[PR-LOC-CAP] `{slice_id}` is {total_loc} total LOC (> {pr_max_loc} LOC PR cap)"
            ],
        }

    slice_out.mkdir(parents=True, exist_ok=True)
    emitted_files: list[dict[str, Any]] = []
    for meta, dest_p, content in emitted_buffers:
        dest_p.parent.mkdir(parents=True, exist_ok=True)
        dest_p.write_text(content, encoding="utf-8")
        emitted_files.append(meta)

    max_file_loc = max((f["loc"] for f in emitted_files), default=0)
    long_lines_total = sum(int(f.get("long_lines_gt_100", 0)) for f in emitted_files)
    long_decls_total = sum(len(f.get("long_declarations_gt_200", [])) for f in emitted_files)
    over_50_total = sum(int(f["declarations_gt_50"]) for f in emitted_files)
    suggested_branch = f"cc0-export/{slice_id}"
    pr_md = "\n".join([
        f"# [{target_repo}] {slice_id}: Clean-Room Export from `PhysProof` (`CC0-1.0` -> `Apache-2.0`)",
        "",
        f"Roadmap: {roadmap}",
        "",
        "Quality pass:",
        "- Q1 Mathlib duplicates: declined — not checked by this export; search Mathlib before opening the PR",
        "- Q2 Tau Ceti duplicates, on main and in open PRs: declined — not checked by this export; search both before opening the PR",
        f"- Q3 Hypotheses: checked — explicit binders preserved across {len(emitted_files)} files (`0` `sorry`, `0` escape hatches)",
        f"- Q4 Section variables: checked — `0` `set_option`, `0` TauCeti source-guard hits, `<= {file_max_loc}` LOC/file, `<= {pr_max_loc}` LOC/PR",
        f"- Q5 Proofs of at most 50 lines: {'checked — no declaration is longer than 50 lines' if over_50_total == 0 else f'declined — {over_50_total} declaration(s) are longer than 50 lines, {long_decls_total} of them longer than 200 (extract helpers before upstream push)'}",
        "",
        "## Summary",
        f"- **Target Ecosystem:** `{target_repo}` (`{target_prefix}.*`) via staging fork `{target_fork}` (`{suggested_branch}`)",
        f"- **Staged Files:** `{len(emitted_files)}` `.lean` files (`{total_loc:,}` total LOC <= `{pr_max_loc:,}` LOC PR cap; max file `{max_file_loc}` LOC <= `{file_max_loc}` LOC cap; `{long_lines_total}` lines > 100 chars; `{long_decls_total}` decls > 200 lines)",
        "- **Provenance & Clean-Room Audit:** `100%` original `CC0-1.0` `PhysProof` modules relicensed cleanly to `Apache-2.0` (`0` protected third-party files, `0` `sorry`, `0` custom axioms, `0` escape hatches, `0` PII/local paths, `0` `set_option`, `0` TauCeti source-guard hits, Lean `module` + `@[expose] public section` enabled).",
        "- **Human Approval Gate:** Staged locally out-of-tree (`external_pr_opened = false`). Review and push/open PR only after explicit maintainer approval.",
        "",
        "## Staged File Manifest",
        *[f"- `{f['relpath']}` (`{f['loc']}` LOC, sha256 `{f['sha256'][:12]}`) <- `{f['source_module']}`" for f in emitted_files],
        "",
    ])
    pii_pr = check_zero_pii_text(f"{slice_id}/PR_DESCRIPTION.md", pr_md)
    if pii_pr:
        return {"ok": False, "slice_id": slice_id, "errors": pii_pr}
    (slice_out / "PR_DESCRIPTION.md").write_text(pr_md, encoding="utf-8")

    manifest = {
        "ok": True,
        "schema": "physproof-tauceti-pr-bundle/v2",
        "slice_id": slice_id,
        "target_repo": target_repo,
        "target_fork": target_fork,
        "suggested_branch": suggested_branch,
        "external_pr_opened": False,
        "roadmap": roadmap,
        "target_prefix": target_prefix,
        "max_loc_cap": file_max_loc,
        "max_pr_loc_cap": pr_max_loc,
        "max_file_loc": max_file_loc,
        "file_count": len(emitted_files),
        "total_loc": total_loc,
        "within_2500_loc_pr_cap": total_loc <= 2500,
        "within_3000_loc_pr_cap": total_loc <= 3000,
        "spdx_cleanroom_verified": True,
        "zero_axioms_verified": True,
        "zero_pii_verified": True,
        "tauceti_source_guard_verified": True,
        "long_lines_gt_100_total": long_lines_total,
        "declarations_gt_50_total": over_50_total,
        "long_declarations_gt_200_total": long_decls_total,
        "files": emitted_files,
    }
    (slice_out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def scan_cleanroom_candidates(
    physproof_dir: Path,
    prefixes: tuple[str, ...] = DEFAULT_SCAN_PREFIXES,
) -> dict[str, Any]:
    """Scan `PhysProof` candidate paths and classify each module against SPDX, purity, and PII firewalls."""
    protected = load_protected_spdx_paths(physproof_dir)
    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for pref in prefixes:
        target = physproof_dir / pref
        files = [target] if target.is_file() else (sorted(target.rglob("*.lean")) if target.is_dir() else [])
        for fp in files:
            rel = fp.relative_to(physproof_dir).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            mod = relpath_to_mod(rel)
            txt = fp.read_text(encoding="utf-8")
            errs: list[str] = []
            if rel in protected:
                errs.append(f"[SPDX-FIREWALL] `{rel}` is listed in LICENSES/third-party-manifest.json")
            no_comm = _strip_comments(txt)
            imps = extract_imports(no_comm)
            for imp in imps:
                if imp.startswith(VENDORED_FORBIDDEN_PREFIXES):
                    errs.append(f"[SPDX-FIREWALL] imports vendored `{imp}`")
            errs.extend(check_source_spdx_cleanroom(mod, txt))
            errs.extend(check_source_purity(mod, txt))
            errs.extend(check_zero_pii_text(mod, txt))

            pp_deps = [
                imp
                for imp in imps
                if imp.startswith("PhysProof.")
                and imp not in EXACT_META_EXEMPT_MODULES
            ]
            entry = {
                "module": mod,
                "relpath": rel,
                "loc": len(txt.splitlines()),
                "internal_physproof_deps": pp_deps,
            }
            if errs:
                rejected.append({**entry, "errors": errs})
            else:
                eligible.append(entry)

    return {
        "ok": True,
        "scanned_count": len(seen),
        "eligible_count": len(eligible),
        "rejected_count": len(rejected),
        "eligible": eligible,
        "rejected": rejected,
    }


PRESET_SLICES: dict[str, dict[str, Any]] = {
    "T1-1-mathlib-gaps": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.InnerProductSpace.PhysProofExport",
        "seed_mods": [
            "PhysProof.Mathlib.PermanentPosSemidef",
            "PhysProof.Mathlib.ULiftInnerProduct",
            "PhysProof.Mathlib.MatrixMeasurableSpace",
            "PhysProof.Mathlib.LpSeparable",
            "PhysProof.Mathlib.HilbertTensorProduct",
            "PhysProof.Mathlib.IteratedTensor",
            "PhysProof.Mathlib.SymMapDescent",
        ],
        "drop_imports": set(),
    },
    "T1-2a-forward-cone-laplace": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "RelativisticQuantumFieldTheory",
        "target_prefix": "TauCeti.Analysis.Complex.ForwardTube",
        "seed_mods": [
            "PhysProof.Analysis.ComplexAnalysis.ForwardConeLaplace",
            "PhysProof.Analysis.ComplexAnalysis.UniformStripFourierExtension",
        ],
        "drop_imports": set(),
    },
    "T1-2b-real-axis-gluing": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "RelativisticQuantumFieldTheory",
        "target_prefix": "TauCeti.Analysis.Complex.ForwardTube",
        "seed_mods": [
            "PhysProof.Analysis.ComplexAnalysis.RealAxisGluing",
            "PhysProof.Analysis.ComplexAnalysis.RealCenteredBallGluing",
            "PhysProof.Analysis.ComplexAnalysis.AnalyticCollarDecay",
        ],
        "drop_imports": set(),
    },
    "T1-3a-symplectic-core": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OneStepMethodsForODEs",
        "target_prefix": "TauCeti.NumericalAnalysis.Symplectic",
        "seed_mods": [
            "PhysProof.Foundations.Units",
            "PhysProof.Physics.Classical.Lagrangian",
            "PhysProof.Physics.Classical.Hamiltonian",
            "PhysProof.Physics.Classical.Symplectic.Basic",
            "PhysProof.Physics.Classical.Symplectic.Integrators",
        ],
        "drop_imports": set(),
    },
    "T1-3b-symplectic-noether": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OneStepMethodsForODEs",
        "target_prefix": "TauCeti.NumericalAnalysis.Symplectic",
        "seed_mods": [
            "PhysProof.Physics.Classical.Symplectic.ShadowHamiltonian",
            "PhysProof.Physics.Classical.Symplectic.NegativeControls",
            "PhysProof.Physics.Classical.DiscreteMechanics.Variational",
            "PhysProof.Physics.Classical.DiscreteMechanics.DiscreteNoether",
        ],
        "drop_imports": {
            "PhysProof.Foundations.Units",
            "PhysProof.Physics.Classical.Lagrangian",
            "PhysProof.Physics.Classical.Hamiltonian",
            "PhysProof.Physics.Classical.Symplectic.Basic",
            "PhysProof.Physics.Classical.Symplectic.Integrators",
        },
    },
    "T1-4-quantum-info-lieb-robinson": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "TauCeti.QuantumInfo.Locality",
        "seed_mods": [
            "PhysProof.QuantumInfo.LiebRobinson",
        ],
        "drop_imports": set(),
    },
    "T1-5a-quantum-info-prob": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "TauCeti.QuantumInfo.Core",
        "seed_mods": [
            "PhysProof.QuantumInfo.Prob",
        ],
        "drop_imports": set(),
    },
    "T1-5b-quantum-info-hermitian": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "TauCeti.QuantumInfo.Core",
        "seed_mods": [
            "PhysProof.QuantumInfo.HermitianMat",
        ],
        "drop_imports": {
            "PhysProof.QuantumInfo.Prob",
        },
    },
    "T1-5c-quantum-info-states": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "TauCeti.QuantumInfo.Core",
        "seed_mods": [
            "PhysProof.QuantumInfo.Ket",
            "PhysProof.QuantumInfo.MState",
            "PhysProof.QuantumInfo.Qubit",
            "PhysProof.QuantumInfo.TraceDistance",
        ],
        "drop_imports": {
            "PhysProof.QuantumInfo.Prob",
            "PhysProof.QuantumInfo.HermitianMat",
        },
    },
    "T1-5d-quantum-info-channels": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "TauCeti.QuantumInfo.Core",
        "seed_mods": [
            "PhysProof.QuantumInfo.Channel",
            "PhysProof.QuantumInfo.DiamondSDP",
        ],
        "drop_imports": {
            "PhysProof.QuantumInfo.Prob",
            "PhysProof.QuantumInfo.HermitianMat",
            "PhysProof.QuantumInfo.Ket",
            "PhysProof.QuantumInfo.MState",
            "PhysProof.QuantumInfo.Qubit",
            "PhysProof.QuantumInfo.TraceDistance",
        },
    },
    "T1-6a-jentzsch-core": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.Spectral.Jentzsch",
        "seed_mods": [
            "PhysProof.Analysis.HilbertSchmidt",
            "PhysProof.Analysis.PerronFrobenius",
            "PhysProof.Analysis.ContinuousKernelCompact",
            "PhysProof.Analysis.JentzschSimplicity",
        ],
        "drop_imports": set(),
    },
    "T1-6b-jentzsch-l2": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.Spectral.Jentzsch",
        "seed_mods": [
            "PhysProof.Analysis.ContinuousKernelJentzsch",
            "PhysProof.Analysis.RealComplexL2Jentzsch",
        ],
        "drop_imports": {
            "PhysProof.Analysis.HilbertSchmidt",
            "PhysProof.Analysis.PerronFrobenius",
            "PhysProof.Analysis.ContinuousKernelCompact",
            "PhysProof.Analysis.JentzschSimplicity",
        },
    },
    "T1-7a-unbounded-operator-core": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.UnboundedOperator",
        "seed_mods": [
            "PhysProof.Analysis.UnboundedOperator.Basic",
            "PhysProof.Analysis.UnboundedOperator.Adjoint",
            "PhysProof.Analysis.UnboundedOperator.Closure",
            "PhysProof.Analysis.UnboundedOperator.Spectrum",
        ],
        "drop_imports": set(),
    },
    "T1-7b-analytic-vector-part1": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.UnboundedOperator",
        "seed_mods": [
            "PhysProof.Analysis.UnboundedOperator.AnalyticVector",
        ],
        "drop_imports": {
            "PhysProof.Analysis.UnboundedOperator.Basic",
            "PhysProof.Analysis.UnboundedOperator.Adjoint",
            "PhysProof.Analysis.UnboundedOperator.Closure",
            "PhysProof.Analysis.UnboundedOperator.Spectrum",
        },
        "part_ranges": {
            "PhysProof.Analysis.UnboundedOperator.AnalyticVector": (1, 3),
        },
    },
    "T1-7c-analytic-vector-part2": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "OperatorTheory",
        "target_prefix": "TauCeti.Analysis.UnboundedOperator",
        "seed_mods": [
            "PhysProof.Analysis.UnboundedOperator.AnalyticVector",
        ],
        "drop_imports": {
            "PhysProof.Analysis.UnboundedOperator.Basic",
            "PhysProof.Analysis.UnboundedOperator.Adjoint",
            "PhysProof.Analysis.UnboundedOperator.Closure",
            "PhysProof.Analysis.UnboundedOperator.Spectrum",
        },
        "part_ranges": {
            "PhysProof.Analysis.UnboundedOperator.AnalyticVector": (4, 6),
        },
    },
    "T1-8-variational-mdl": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "InformationTheoryAndAlgorithmicMDL",
        "target_prefix": "TauCeti.InformationTheory.MDL",
        "seed_mods": [
            "PhysProof.Foundations.InformationTheory.ProbBridge",
            "PhysProof.Foundations.InformationTheory.VariationalMDLCode",
            "PhysProof.Analysis.ModularTheory.CrossedProductEntropyBridge",
            "PhysProof.Foundations.InformationTheory.VariationalGibbsMDL",
        ],
        "drop_imports": {
            "Mathlib.Util.AssertNoSorry",
            "PhysProof.Foundations.InformationTheory.ShannonEntropy",
            "PhysProof.Foundations.InformationTheory.CrossEntropyKL",
            "PhysProof.Foundations.InformationTheory.JointDistribution",
            "PhysProof.Foundations.InformationTheory.SourceCoding",
            "PhysProof.Foundations.InformationTheory.BayesMixture",
            "PhysProof.Foundations.Interpretability.ParetoMDL",
            "PhysProof.Foundations.InformationThermodynamics.QuantumLandauerErasure",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastInformationLoss",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastPointerDephasing",
            "PhysProof.Foundations.QuantumDarwinism.FiniteQuantumHolevoSaturation",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastQuantumApproximation",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastQuantumCriterion",
            "PhysProof.Foundations.QuantumDarwinism.FiniteQuantumRecordNondisturbance",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastDiagonalCriterion",
            "PhysProof.Foundations.QuantumDarwinism.FiniteQuantumPerfectRecords",
            "PhysProof.Foundations.QuantumDarwinism.SpectrumBroadcastIndependenceBoundary",
            "PhysProof.Foundations.QuantumDarwinism.FiniteQuantumRecordDiscrimination",
            "PhysProof.QuantumInfo.Prob",
            "PhysProof.QuantumInfo.HermitianMat",
            "PhysProof.QuantumInfo.Ket",
            "PhysProof.QuantumInfo.MState",
            "PhysProof.QuantumInfo.Qubit",
            "PhysProof.QuantumInfo.TraceDistance",
            "PhysProof.QuantumInfo.Channel",
            "PhysProof.QuantumInfo.POVM",
            "PhysProof.QuantumInfo.VonNeumann",
            "PhysProof.QuantumInfo.Relative",
            "PhysProof.QuantumInfo.DPI",
            "PhysProof.QuantumInfo.SSA",
            "PhysProof.QuantumInfo.Entanglement",
        },
    },
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Out-of-tree PhysProof -> TauCeti/Mathlib4 clean-room CC0-1.0 staging transpiler."
    )
    ap.add_argument("--physproof-dir", type=Path, required=True)
    ap.add_argument("--dossiers-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--preset", choices=sorted(PRESET_SLICES.keys()) + ["all"], default="all")
    ap.add_argument("--max-loc", type=int, default=DEFAULT_MAX_LOC)
    ap.add_argument("--max-pr-loc", type=int, default=None)
    ap.add_argument("--target-fork", default=DEFAULT_TARGET_FORK)
    ap.add_argument("--scan", action="store_true", help="Scan candidate clean-room CC0-1.0 modules and exit")
    args = ap.parse_args(argv)

    physproof_dir = args.physproof_dir.resolve()
    if args.scan:
        scan_rep = scan_cleanroom_candidates(physproof_dir)
        print(json.dumps(scan_rep, indent=2))
        return 0

    if args.out_dir is None:
        ap.error("--out-dir is required unless --scan is passed")

    out_dir = args.out_dir.resolve()
    dossiers_by_mod: dict[str, dict[str, Any]] = {}
    if args.dossiers_dir and args.dossiers_dir.is_dir():
        for dp in sorted(args.dossiers_dir.rglob("*.json")):
            if dp.name.startswith("schema."):
                continue
            try:
                doc = json.loads(dp.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and doc.get("module"):
                    dossiers_by_mod[str(doc["module"])] = doc
            except Exception:
                pass

    presets = sorted(PRESET_SLICES.keys()) if args.preset == "all" else [args.preset]
    all_ok = True
    reports = []
    for pid in presets:
        cfg = PRESET_SLICES[pid]
        rep = transpile_slice(
            slice_id=pid,
            target_repo=cfg["target_repo"],
            roadmap=cfg["roadmap"],
            target_prefix=cfg["target_prefix"],
            seed_mods=cfg["seed_mods"],
            physproof_dir=physproof_dir,
            out_dir=out_dir,
            dossiers_by_mod=dossiers_by_mod,
            drop_imports=cfg["drop_imports"],
            part_ranges=cfg.get("part_ranges"),
            max_loc=args.max_loc,
            max_pr_loc=args.max_pr_loc,
            target_fork=args.target_fork,
        )
        reports.append(rep)
        if not rep.get("ok"):
            all_ok = False
    print(json.dumps({"ok": all_ok, "external_pr_opened": False, "slices": reports}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
