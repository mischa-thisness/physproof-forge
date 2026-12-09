#!/usr/bin/env python3
"""Gate 0 anti-Goodhart guards for PhysProof RSI (CNL-20261208-15A8 P0-B + CNL-20261208-2E61 G0-Sec).

Provides three standalone, zero-dependency, fail-closed verification barriers:
  1. `IMMUTABLE_PATHS` quarantine: blocks autonomous edits to the 10
     `GapCorrectness*` files, 12 locked `PermanentSorryRegistry` modules,
     `PhysProof/Validation/*`, `PhysProof/Util/*`, `PhysProof/Linter.lean`,
     `PhysProof/Axioms/LiveAxiomInventory.lean`, `PhysProof/Targets/TheoryCerts/Contract.lean`,
     `TRUST.md`, `README.md`, `LICENSE`, `NOTICE.md`, `LICENSES/*`, `vendor/*`,
     `formalization.yaml`, `lakefile.*`, `lake-manifest.json`, `lean-toolchain`,
     and `.github/*`.
  2. Positive write-allowlist (`check-allowlist` / `--allowlist theory-certs`):
     restricts autonomous Wave 2 candidate PRs strictly to
     `PhysProof/Targets/TheoryCerts/<TheoryId>/<Module>.lean` (forbidding
     `Contract.lean`, path traversal, and any write outside `TheoryCerts/`).
  3. Transitive dependency-cone `statement_and_defs_sha256` pinning (`v2`):
     hashes the target theorem's normalized signature together with:
       - every reachable named helper (`def`, `abbrev`, `structure`, `class`,
         `inductive`, `opaque`, `axiom`, `instance`) across same-file and
         transitively imported `PhysProof.*` modules;
       - every anonymous `instance` declaration in those modules whose header
         references any symbol in the dependency cone (closing anonymous
         typeclass-instance Goodhart bypasses such as `TestablePrediction`);
       - every syntax/metaprogramming declaration (`macro`, `macro_rules`,
         `notation`, `infix`/`infixl`/`infixr`, `prefix`, `postfix`, `elab`,
         `elab_rules`, `syntax`, `declare_syntax_cat`) in any transitively
         imported module (closing token-redirection/macro Goodhart bypasses).
     Refactoring a theorem proof body preserves both hashes; mutating the
     signature, any reachable helper/anonymous instance, or any imported
     syntax/macro/notation/elab declaration fails closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMMUTABLE_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "PhysProof/Linter.lean",
        "PhysProof/Axioms/LiveAxiomInventory.lean",
        "PhysProof/Targets/TheoryCerts/Contract.lean",
        "TRUST.md",
        "README.md",
        "LICENSE",
        "NOTICE.md",
        "LICENSES/third-party-manifest.json",
        "formalization.yaml",
        "lean-toolchain",
        "lakefile.toml",
        "lakefile.lean",
        "lake-manifest.json",
        "PhysProof/Foundations/Awareness/Sun.lean",
        "PhysProof/Foundations/Cognition/AwarenessBridge.lean",
        "PhysProof/Foundations/InformationThermodynamics/GaiaSimulation.lean",
        "PhysProof/Foundations/Metatheory/ChiangTest.lean",
        "PhysProof/Foundations/Metatheory/CompressionIntelligence.lean",
        "PhysProof/Foundations/Metatheory/GlobalWorkspace.lean",
        "PhysProof/Foundations/Metatheory/HonestGaps.lean",
        "PhysProof/Foundations/Metatheory/LanguageOfThought.lean",
        "PhysProof/Foundations/Metatheory/PvsNPCompiled.lean",
        "PhysProof/Foundations/Metatheory/SheafOfSorries.lean",
        "PhysProof/Foundations/Metatheory/TaoICM.lean",
        "PhysProof/Foundations/Metatheory/TegmarkIPAM.lean",
    }
)

IMMUTABLE_PREFIXES: tuple[str, ...] = (
    "PhysProof/Validation/",
    "PhysProof/Util/",
    "LICENSES/",
    "vendor/",
    ".github/",
)

GAP_CORRECTNESS_RE = re.compile(
    r"^PhysProof/Foundations/ItFromBit/GapCorrectness[^/]*\.lean$"
)

THEORY_CERT_ALLOWLIST_RE = re.compile(
    r"^PhysProof/Targets/TheoryCerts/[A-Za-z][A-Za-z0-9_]{1,63}/[A-Za-z][A-Za-z0-9_]{0,63}\.lean$"
)

IMPORT_RE = re.compile(r"^\s*(?:public\s+)?import\s+([A-Za-z0-9_.]+)", re.MULTILINE)

DECL_HEAD_RE = re.compile(
    r"^(?P<attrs>(?:@\[[^\]]*\]\s*)*)"
    r"(?P<mods>(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local|meta)\s+)*)"
    r"(?P<kind>theorem|lemma|def|abbrev|structure|class|inductive|opaque|axiom|instance)\b"
    r"(?:\s+(?P<name>[A-Za-z_][A-Za-z0-9_.'₀-₉ₐ-ₓ]*))?",
    re.MULTILINE,
)

SYNTAX_HEAD_RE = re.compile(
    r"^(?P<attrs>(?:@\[[^\]]*\]\s*)*)"
    r"(?P<mods>(?:(?:private|protected|scoped|local|meta)\s+)*)"
    r"(?P<kind>macro_rules|macro|elab_rules|elab|notation|infixl|infixr|infix|prefix|postfix|syntax|declare_syntax_cat)\b",
    re.MULTILINE,
)

TOP_BOUNDARY_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local|meta)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|opaque|axiom|instance|example|"
    r"namespace|section|end|open|variable|universe|set_option|attribute|infixl|infixr|infix|prefix|postfix|"
    r"notation|macro_rules|macro|elab_rules|elab|syntax|declare_syntax_cat|initialize|run_elab|run_cmd|#)\b",
    re.MULTILINE,
)

IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.'₀-₉ₐ-ₓ]*)\b")
LEAN_KEYWORDS: frozenset[str] = frozenset(
    {
        "theorem", "lemma", "def", "abbrev", "structure", "class", "inductive", "opaque",
        "axiom", "instance", "where", "by", "let", "have", "in", "fun", "match", "with",
        "if", "then", "else", "do", "return", "for", "Type", "Prop", "Sort",
        "forall", "exists", "private", "protected", "noncomputable", "partial", "scoped",
        "local", "open", "namespace", "section", "end", "import", "true", "false",
        "True", "False", "Nat", "Int", "Real", "Bool", "String", "List", "Array",
        "Option", "Set", "Fin", "Finset", "BitVec", "And", "Or", "Not", "Eq", "Iff",
        "macro", "macro_rules", "notation", "infix", "infixl", "infixr", "prefix",
        "postfix", "elab", "elab_rules", "syntax", "declare_syntax_cat",
    }
)

DEF_KINDS: frozenset[str] = frozenset(
    {"def", "abbrev", "structure", "class", "inductive", "opaque", "axiom", "instance"}
)
SYNTAX_KINDS: frozenset[str] = frozenset(
    {
        "macro",
        "macro_rules",
        "elab",
        "elab_rules",
        "notation",
        "infix",
        "infixl",
        "infixr",
        "prefix",
        "postfix",
        "syntax",
        "declare_syntax_cat",
    }
)


def normalize_rel_path(path: str) -> str:
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def is_immutable_path(path: str) -> bool:
    norm = normalize_rel_path(path)
    if norm in IMMUTABLE_EXACT_PATHS:
        return True
    if any(norm.startswith(pref) for pref in IMMUTABLE_PREFIXES):
        return True
    if GAP_CORRECTNESS_RE.match(norm):
        return True
    if norm.startswith("lakefile."):
        return True
    return False


def check_immutable_paths(paths: list[str]) -> list[str]:
    """Return sorted list of any quarantined paths hit by `paths`."""
    return sorted({normalize_rel_path(p) for p in paths if is_immutable_path(p)})


def is_allowed_theory_cert_path(path: str) -> bool:
    """Positive write-allowlist for Wave 2 candidate certificates (`CNL-20261208-2E61` G0-Sec)."""
    norm = normalize_rel_path(path)
    if ".." in norm.split("/"):
        return False
    if is_immutable_path(norm):
        return False
    return bool(THEORY_CERT_ALLOWLIST_RE.match(norm))


def check_theory_cert_allowlist(paths: list[str]) -> list[str]:
    """Return sorted list of any paths OUTSIDE the positive `TheoryCerts/<TheoryId>/` allowlist."""
    return sorted({normalize_rel_path(p) for p in paths if not is_allowed_theory_cert_path(p)})


def strip_lean_comments(src: str) -> str:
    """Nesting-aware Lean 4 comment stripper preserving line structure and string literals."""
    n = len(src)
    i = 0
    depth = 0
    out: list[str] = []
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                elif c2 == '"':
                    i += 1
                    break
                else:
                    i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _extract_header_before_body(block: str) -> str:
    """Extract normalized header up to top-level `:=` or `where` (excluding proof/field body)."""
    depth_paren = 0
    depth_brack = 0
    depth_brace = 0
    in_str = False
    i = 0
    n = len(block)
    while i < n:
        ch = block[i]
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
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]" and depth_brack > 0:
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace > 0:
            depth_brace -= 1
        elif depth_paren == 0 and depth_brack == 0 and depth_brace == 0:
            if ch == ":" and i + 1 < n and block[i + 1] == "=":
                return normalize_ws(block[:i])
            if (
                block[i : i + 5] == "where"
                and (i == 0 or not (block[i - 1].isalnum() or block[i - 1] == "_"))
                and (i + 5 == n or not (block[i + 5].isalnum() or block[i + 5] == "_"))
            ):
                return normalize_ws(block[:i])
        i += 1
    return normalize_ws(block)


def extract_theorem_signature(block: str) -> str:
    """Extract normalized theorem/lemma header up to top-level `:=` (excluding proof body)."""
    depth_paren = 0
    depth_brack = 0
    depth_brace = 0
    in_str = False
    i = 0
    n = len(block)
    while i < n:
        ch = block[i]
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
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]" and depth_brack > 0:
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace > 0:
            depth_brace -= 1
        elif (
            depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and ch == ":"
            and i + 1 < n
            and block[i + 1] == "="
        ):
            return normalize_ws(block[:i])
        i += 1
    return normalize_ws(block)


@dataclass
class ParsedDecl:
    rel_path: str
    module: str
    kind: str
    short_name: str
    full_name: str
    raw_block: str
    normalized_sig: str
    normalized_full: str
    is_anonymous: bool = False


def module_name_from_rel(rel_path: str) -> str:
    norm = normalize_rel_path(rel_path)
    if norm.endswith(".lean"):
        norm = norm[:-5]
    return norm.replace("/", ".")


def rel_path_from_module(repo: Path, mod: str) -> Path | None:
    rel = mod.replace(".", "/") + ".lean"
    cand = repo / rel
    if cand.is_file():
        return cand
    return None


def parse_lean_file(repo: Path, path: Path) -> tuple[list[str], list[ParsedDecl]]:
    """Parse local PhysProof imports, declarations (incl. anonymous instances), and syntax/macros."""
    repo_res = repo.resolve()
    path_res = path.resolve()
    rel = path_res.relative_to(repo_res).as_posix()
    mod = module_name_from_rel(rel)
    src = path_res.read_text(encoding="utf-8", errors="replace")
    clean = strip_lean_comments(src)

    imports = [m.group(1) for m in IMPORT_RE.finditer(clean)]
    boundaries = sorted({m.start() for m in TOP_BOUNDARY_RE.finditer(clean)})
    boundaries.append(len(clean))

    ns_stack: list[str] = []
    decls: list[ParsedDecl] = []
    anon_inst_idx = 0
    syntax_idx = 0

    for idx in range(len(boundaries) - 1):
        start, end = boundaries[idx], boundaries[idx + 1]
        chunk = clean[start:end].strip()
        if not chunk:
            continue

        first_line = chunk.splitlines()[0].strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)\b", first_line)
        if m_ns:
            ns_stack.append(m_ns.group(1))
            continue
        m_end = re.match(r"^end(?:\s+([A-Za-z0-9_.]+))?\b", first_line)
        if m_end:
            target_ns = m_end.group(1)
            if target_ns and ns_stack and ns_stack[-1] == target_ns:
                ns_stack.pop()
            elif not target_ns and ns_stack:
                ns_stack.pop()
            continue

        prefix = ".".join(ns_stack)

        m_syn = SYNTAX_HEAD_RE.match(chunk)
        if m_syn:
            syn_kind = m_syn.group("kind")
            syntax_idx += 1
            short_name = f"__syntax_{syn_kind}#{syntax_idx}"
            full_name = f"{prefix}.{short_name}" if prefix else short_name
            norm_full = normalize_ws(chunk)
            decls.append(
                ParsedDecl(
                    rel_path=rel,
                    module=mod,
                    kind=syn_kind,
                    short_name=short_name,
                    full_name=full_name,
                    raw_block=chunk,
                    normalized_sig=norm_full,
                    normalized_full=norm_full,
                    is_anonymous=True,
                )
            )
            continue

        m_decl = DECL_HEAD_RE.match(chunk)
        if not m_decl:
            continue
        kind = m_decl.group("kind")
        raw_name = m_decl.group("name") or ""
        is_anon = False

        # Distinguish named vs anonymous `instance`:
        # `instance : Foo X where ...` -> raw_name is "" (followed by `:`)
        # `instance [Bar α] : Foo α where ...` -> raw_name is "" (followed by `[` / `(` / `{`)
        # `instance where ...` -> raw_name captured "where" (keyword!) -> anonymous!
        if kind == "instance" and (not raw_name or raw_name in LEAN_KEYWORDS):
            anon_inst_idx += 1
            short_name = f"__anon_instance#{anon_inst_idx}"
            is_anon = True
        elif not raw_name:
            continue
        else:
            short_name = raw_name

        full_name = f"{prefix}.{short_name}" if prefix else short_name
        norm_full = normalize_ws(chunk)
        if kind in ("theorem", "lemma"):
            norm_sig = extract_theorem_signature(chunk)
        elif kind == "instance":
            norm_sig = _extract_header_before_body(chunk)
        else:
            norm_sig = norm_full

        decls.append(
            ParsedDecl(
                rel_path=rel,
                module=mod,
                kind=kind,
                short_name=short_name,
                full_name=full_name,
                raw_block=chunk,
                normalized_sig=norm_sig,
                normalized_full=norm_full,
                is_anonymous=is_anon,
            )
        )
    return imports, decls


def collect_transitive_modules(repo: Path, entry_rel: str) -> list[Path]:
    """BFS over local PhysProof.* imports starting at `entry_rel`."""
    start = (repo / normalize_rel_path(entry_rel)).resolve()
    if not start.is_file():
        raise FileNotFoundError(f"Target file not found: {start}")

    visited: set[Path] = set()
    queue: list[Path] = [start]
    ordered: list[Path] = []
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        ordered.append(cur)
        src = cur.read_text(encoding="utf-8", errors="replace")
        clean = strip_lean_comments(src)
        for m in IMPORT_RE.finditer(clean):
            mod = m.group(1)
            if mod.startswith("PhysProof.") or mod == "PhysProof":
                dep = rel_path_from_module(repo, mod)
                if dep is not None and dep.resolve() not in visited:
                    queue.append(dep.resolve())
    return ordered


def _extract_candidate_refs(text: str) -> set[str]:
    refs: set[str] = set()
    for m in IDENT_RE.finditer(text):
        tok = m.group(1)
        if tok in LEAN_KEYWORDS:
            continue
        refs.add(tok)
        if "." in tok:
            parts = tok.split(".")
            refs.add(parts[-1])
            for k in range(1, len(parts)):
                refs.add(".".join(parts[k:]))
    return refs


def compute_statement_and_defs_pin(
    repo: Path,
    entry_rel: str,
    target_decl: str,
) -> dict[str, Any]:
    """Compute statement_sha256 and transitive dependency-cone statement_and_defs_sha256 (v2).

    Includes:
      - all reachable named non-theorem declarations (`def`, `abbrev`, `structure`,
        `class`, `inductive`, `opaque`, `axiom`, `instance`);
      - all anonymous `instance` declarations whose header mentions any symbol
        in the dependency cone (preventing anonymous typeclass-instance drift);
      - all `macro`/`macro_rules`/`notation`/`infix*`/`prefix`/`postfix`/`elab`/
        `elab_rules`/`syntax`/`declare_syntax_cat` declarations in every scanned
        transitive module (preventing notation/macro hijacking).
    """
    repo = repo.resolve()
    norm_entry = normalize_rel_path(entry_rel)
    mod_files = collect_transitive_modules(repo, norm_entry)

    all_decls: list[ParsedDecl] = []
    by_full: dict[str, list[ParsedDecl]] = {}
    by_short: dict[str, list[ParsedDecl]] = {}
    anon_instances_by_ref: dict[str, list[ParsedDecl]] = {}
    syntax_decls: list[ParsedDecl] = []

    for p in mod_files:
        _, decls = parse_lean_file(repo, p)
        for d in decls:
            all_decls.append(d)
            if d.kind in SYNTAX_KINDS:
                syntax_decls.append(d)
                continue
            by_full.setdefault(d.full_name, []).append(d)
            by_short.setdefault(d.short_name, []).append(d)
            if d.kind == "instance" and d.is_anonymous:
                for ref in _extract_candidate_refs(d.normalized_sig):
                    anon_instances_by_ref.setdefault(ref, []).append(d)

    # Locate the target theorem/lemma in entry_rel
    matches = [
        d
        for d in all_decls
        if d.rel_path == norm_entry
        and (d.full_name == target_decl or d.short_name == target_decl or d.full_name.endswith("." + target_decl))
    ]
    if not matches:
        raise KeyError(f"Declaration '{target_decl}' not found in '{norm_entry}'")
    target = matches[0]

    stmt_hash = hashlib.sha256(target.normalized_sig.encode("utf-8")).hexdigest()

    # BFS dependency cone across non-theorem helper definitions + matching anonymous instances
    cone: dict[tuple[str, str], ParsedDecl] = {}
    frontier_texts: list[str] = [target.normalized_sig]
    seen_keys: set[tuple[str, str]] = {(target.rel_path, target.full_name)}

    # Seed every syntax/macro/notation/elab declaration in the transitive import closure
    # because syntax extensions can alter token parsing without appearing by identifier name.
    for sd in syntax_decls:
        skey = (sd.rel_path, sd.full_name)
        if skey not in seen_keys:
            seen_keys.add(skey)
            cone[skey] = sd
            frontier_texts.append(sd.normalized_full)

    while frontier_texts:
        txt = frontier_texts.pop(0)
        refs = _extract_candidate_refs(txt)
        for ref in refs:
            cands = (
                by_full.get(ref, [])
                + by_short.get(ref, [])
                + anon_instances_by_ref.get(ref, [])
            )
            for d in cands:
                if d.kind not in DEF_KINDS:
                    continue
                key = (d.rel_path, d.full_name)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                cone[key] = d
                frontier_texts.append(d.normalized_full)

    # Canonical deterministic transcript for statement_and_defs_sha256
    h = hashlib.sha256()
    h.update(f"TARGET\0{target.rel_path}\0{target.full_name}\0{target.normalized_sig}\n".encode("utf-8"))
    cone_entries: list[dict[str, str]] = []
    anon_count = 0
    syn_count = 0
    for key in sorted(cone.keys()):
        d = cone[key]
        dh = hashlib.sha256(d.normalized_full.encode("utf-8")).hexdigest()
        h.update(f"DEF\0{d.rel_path}\0{d.kind}\0{d.full_name}\0{dh}\n".encode("utf-8"))
        if d.kind == "instance" and d.is_anonymous:
            anon_count += 1
        if d.kind in SYNTAX_KINDS:
            syn_count += 1
        cone_entries.append(
            {
                "file": d.rel_path,
                "kind": d.kind,
                "name": d.full_name,
                "sha256": dh,
            }
        )

    return {
        "schema": "physproof-rsi-pin/v2",
        "file": target.rel_path,
        "decl": target.full_name,
        "kind": target.kind,
        "statement_sha256": stmt_hash,
        "statement_and_defs_sha256": h.hexdigest(),
        "cone_size": len(cone_entries),
        "anonymous_instances_hashed": anon_count,
        "syntax_decls_hashed": syn_count,
        "modules_scanned": len(mod_files),
        "cone": cone_entries,
    }


def verify_pin(repo: Path, pin: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify a previously generated pin against the live checkout. Fails closed on any drift."""
    errors: list[str] = []
    try:
        fresh = compute_statement_and_defs_pin(repo, pin["file"], pin["decl"])
    except Exception as exc:
        return False, [f"pin_recompute_failed: {exc}"]

    if fresh["statement_sha256"] != pin.get("statement_sha256"):
        errors.append(
            f"statement_sha256 mismatch for {pin['file']}:{pin['decl']} "
            f"(pinned={pin.get('statement_sha256')}, actual={fresh['statement_sha256']})"
        )
    if fresh["statement_and_defs_sha256"] != pin.get("statement_and_defs_sha256"):
        old_map = {(e["file"], e["name"]): e["sha256"] for e in pin.get("cone", [])}
        new_map = {(e["file"], e["name"]): e["sha256"] for e in fresh.get("cone", [])}
        mutated = [
            f"{f}:{n}" for (f, n), sh in new_map.items() if old_map.get((f, n)) != sh
        ]
        removed = [f"{f}:{n}" for (f, n) in old_map if (f, n) not in new_map]
        errors.append(
            f"statement_and_defs_sha256 mismatch for {pin['file']}:{pin['decl']} "
            f"(pinned={pin.get('statement_and_defs_sha256')}, actual={fresh['statement_and_defs_sha256']}; "
            f"mutated={mutated}, removed={removed})"
        )
    return len(errors) == 0, errors


def _git_changed_files(repo: Path, base_ref: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--no-renames", "--name-only", base_ref],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PhysProof RSI Gate 0 anti-Goodhart guard CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_paths = sub.add_parser("check-paths", help="Check changed files against IMMUTABLE_PATHS quarantine")
    p_paths.add_argument("--repo", default=".", help="PhysProof repo root (for --git-diff)")
    p_paths.add_argument("--git-diff", default=None, help="Compare against git ref (e.g. origin/main...HEAD)")
    p_paths.add_argument("--files", nargs="*", default=[], help="Explicit repo-relative paths to check")
    p_paths.add_argument(
        "--allowlist",
        choices=["none", "theory-certs"],
        default="none",
        help="Optional positive write-allowlist (`theory-certs` enforces PhysProof/Targets/TheoryCerts/<Id>/*.lean)",
    )

    p_allow = sub.add_parser(
        "check-allowlist",
        help="Enforce positive write-allowlist PhysProof/Targets/TheoryCerts/<TheoryId>/*.lean",
    )
    p_allow.add_argument("--repo", default=".", help="PhysProof repo root (for --git-diff)")
    p_allow.add_argument("--git-diff", default=None, help="Compare against git ref")
    p_allow.add_argument("--files", nargs="*", default=[], help="Explicit repo-relative paths to check")

    p_pin = sub.add_parser("pin", help="Compute transitive dependency-cone statement_and_defs_sha256 pin")
    p_pin.add_argument("--repo", required=True, help="PhysProof repo root")
    p_pin.add_argument("--file", required=True, help="Repo-relative .lean file path")
    p_pin.add_argument("--decl", required=True, help="Target theorem/lemma name")
    p_pin.add_argument("--out", default=None, help="Optional output JSON path")

    p_ver = sub.add_parser("verify-pin", help="Verify one or more statement_and_defs_sha256 pins against live repo")
    p_ver.add_argument("--repo", required=True, help="PhysProof repo root")
    p_ver.add_argument("--pin", nargs="*", default=[], help="Path(s) to pin JSON file(s)")
    p_ver.add_argument("--pins-dir", default=None, help="Directory of *.pin.json files to verify recursively")

    args = parser.parse_args(argv)

    if args.cmd == "check-paths":
        paths = list(args.files)
        if args.git_diff:
            paths.extend(_git_changed_files(Path(args.repo).resolve(), args.git_diff))
        hits = check_immutable_paths(paths)
        if hits:
            print(f"IMMUTABLE_PATHS VIOLATION ({len(hits)} quarantined path(s)):", file=sys.stderr)
            for h in hits:
                print(f"  - {h}", file=sys.stderr)
            return 1
        if args.allowlist == "theory-certs":
            bad = check_theory_cert_allowlist(paths)
            if bad:
                print(f"THEORY_CERTS ALLOWLIST VIOLATION ({len(bad)} disallowed path(s)):", file=sys.stderr)
                for b in bad:
                    print(f"  - {b}", file=sys.stderr)
                return 1
        print(f"IMMUTABLE_PATHS check PASSED ({len(paths)} path(s) checked, 0 violations).")
        return 0

    if args.cmd == "check-allowlist":
        paths = list(args.files)
        if args.git_diff:
            paths.extend(_git_changed_files(Path(args.repo).resolve(), args.git_diff))
        bad = check_theory_cert_allowlist(paths)
        if bad:
            print(f"THEORY_CERTS ALLOWLIST VIOLATION ({len(bad)} disallowed path(s)):", file=sys.stderr)
            for b in bad:
                print(f"  - {b}", file=sys.stderr)
            return 1
        print(f"THEORY_CERTS ALLOWLIST check PASSED ({len(paths)} path(s) checked, 0 violations).")
        return 0

    if args.cmd == "pin":
        pin = compute_statement_and_defs_pin(Path(args.repo).resolve(), args.file, args.decl)
        txt = json.dumps(pin, indent=2) + "\n"
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0

    if args.cmd == "verify-pin":
        repo_path = Path(args.repo).resolve()
        pin_files: list[Path] = [Path(p) for p in args.pin]
        if args.pins_dir:
            pdir = Path(args.pins_dir)
            if pdir.is_dir():
                pin_files.extend(sorted(pdir.rglob("*.pin.json")))
        if not pin_files:
            print("ERROR: no pin files supplied via --pin or --pins-dir", file=sys.stderr)
            return 2

        failures = 0
        for pf in pin_files:
            pin_doc = json.loads(pf.read_text(encoding="utf-8"))
            ok, errs = verify_pin(repo_path, pin_doc)
            if not ok:
                failures += 1
                print(f"STATEMENT_AND_DEFS_PIN VERIFICATION FAILED ({pf.name}):", file=sys.stderr)
                for e in errs:
                    print(f"  - {e}", file=sys.stderr)
            else:
                print(
                    f"STATEMENT_AND_DEFS_PIN PASSED ({pin_doc['file']}:{pin_doc['decl']}, "
                    f"cone={pin_doc['cone_size']} decl(s), "
                    f"anon_inst={pin_doc.get('anonymous_instances_hashed', 0)}, "
                    f"syntax={pin_doc.get('syntax_decls_hashed', 0)}, "
                    f"sha256={pin_doc['statement_and_defs_sha256'][:16]}...)."
                )
        return 1 if failures else 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
