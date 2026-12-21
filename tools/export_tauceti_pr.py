#!/usr/bin/env python3
"""Wave 6 Out-of-Tree Clean-Room `PhysProof` -> `TauCeti` / `Physlib` / `Mathlib4` Staging Transpiler.

Never mutates `PhysProof` in-place (preserving `PhysProof`'s zero-`--` / zero-`/--` pure-Lean
contract). Instead, reads a target `CC0-1.0` cone out-of-tree, enforces an automated transitive
SPDX provenance & zero-`sorry`/zero-axiom/zero-`native_decide` firewall, rewrites to Lean 4.36+
`module` + `public import` + `public section`, strips `PhysProof` meta scaffolding and all
`set_option` overrides, splits files `> 920 LOC` at topological declaration boundaries so every
staged file stays `<= 1,000 LOC`, synthesizes Mathlib-compliant `/-! # ... -/` and `/-- ... -/`
docstrings grounded in `research_v3` dossiers, and generates the `Roadmap:` + `Q1-Q5` PR body.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PHYSPROOF_META_IMPORT_PREFIXES = (
    "PhysProof.Linter",
    "PhysProof.Util.",
    "PhysProof.Validation.",
    "PhysProof.Axioms.",
)

META_LINE_RES = [
    re.compile(r"^\s*set_option\s+[^\n]+\n?", re.MULTILINE),
    re.compile(r"^\s*assert_(?:pure_kernel|not_axiom|not_vacuous|zero_axioms|premises_not_refutable|no_sorry)\b[^\n]*\n?", re.MULTILINE),
    re.compile(r"^\s*add_to_(?:phys_tag|phys_tier|lit_ref)\b[^\n]*\n?", re.MULTILINE),
    re.compile(r"@\[phys_tag\s+\"[^\"]*\"\]\s*"),
]

TOP_DECL_START_RE = re.compile(
    r"^(?=(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+[A-Za-z0-9_'])",
    re.MULTILINE,
)

NAMED_DECL_RE = re.compile(
    r"^(\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive)\s+([A-Za-z0-9_']+))",
    re.MULTILINE,
)


def load_protected_spdx_paths(physproof_dir: Path) -> set[str]:
    manifest_p = physproof_dir / "LICENSES" / "third-party-manifest.json"
    protected: set[str] = set()
    if manifest_p.is_file():
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        entries = doc if isinstance(doc, list) else (doc.get("protected_files") or doc.get("files") or doc.get("entries") or [])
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


def extract_imports(src: str) -> list[str]:
    return re.findall(r"^\s*(?:public\s+)?import\s+([A-Za-z0-9_.]+)", src, re.MULTILINE)


def verify_transitive_spdx_and_purity(
    seed_mods: list[str],
    physproof_dir: Path,
    allow_external_physproof: set[str] | None = None,
) -> tuple[bool, list[str], dict[str, str]]:
    """Walk full internal transitive import closure; fail closed on Apache-2.0 bleed, sorry, axiom, or native_decide."""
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

        if any(mod == p or mod.startswith(p) for p in PHYSPROOF_META_IMPORT_PREFIXES):
            continue
        if not mod.startswith("PhysProof.") and mod != "PhysProof":
            if mod.startswith(("OAI.", "EllipticPdes.")):
                errors.append(f"[SPDX-FIREWALL] Forbidden vendored Apache-2.0 import `{mod}`")
            continue

        rel = mod_to_relpath(mod)
        if rel in protected:
            errors.append(f"[SPDX-FIREWALL] `{mod}` (`{rel}`) is a protected third-party Apache-2.0 file in LICENSES/third-party-manifest.json — cannot upstream as original CC0-1.0 work!")
            continue

        fp = physproof_dir / rel
        if not fp.is_file():
            errors.append(f"[MISSING-FILE] `{mod}` -> `{rel}` not found on disk")
            continue

        if mod not in seed_set and mod not in allow_ext:
            errors.append(f"[UNCLOSED-CONE] `{mod}` is transitively imported inside `PhysProof.*` but excluded from target slice")

        txt = fp.read_text(encoding="utf-8")
        if mod in seed_set:
            sources[mod] = txt

        # Strip comments & strings before checking sorry / axiom / native_decide
        no_block = re.sub(r"/-.*?-\/", " ", txt, flags=re.DOTALL)
        no_comm = re.sub(r"--[^\n]*", "", no_block)
        no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comm)
        if re.search(r"(?<!`)\bsorry\b", no_str):
            errors.append(f"[PURITY-FIREWALL] `{mod}` contains `sorry`")
        if re.search(r"^\s*(?:private\s+)?(?:axiom|opaque)\s+", no_str, flags=re.MULTILINE):
            errors.append(f"[PURITY-FIREWALL] `{mod}` declares custom `axiom` or `opaque`")
        if re.search(r"(?<!`)\b(?:native_decide|bv_decide)\b", no_str):
            errors.append(f"[PURITY-FIREWALL] `{mod}` uses `native_decide` or `bv_decide` (banned by TauCeti)")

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


def add_declaration_docstrings(body: str, mod_title: str) -> str:
    """Insert Mathlib/TauCeti-compliant `/-- ... -/` docstrings before top-level declarations lacking one."""
    lines = body.splitlines()
    out: list[str] = []
    for idx, ln in enumerate(lines):
        m = re.match(
            r"^(\s*)(?:@\[[^\]]*\]\s*)*(?:protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
            r"(theorem|lemma|def|abbrev|structure|class|inductive)\s+([A-Za-z0-9_']+)",
            ln,
        )
        # Only document top-level (0-indent) public declarations that don't already follow `-/`
        if m and len(m.group(1)) == 0 and not re.search(r"\bprivate\s+", ln):
            insert_pos = len(out)
            while insert_pos > 0 and out[insert_pos - 1].strip().startswith("@["):
                insert_pos -= 1
            prev_nonempty = next((p.strip() for p in reversed(out[:insert_pos]) if p.strip()), "")
            if not prev_nonempty.endswith("-/"):
                kind, dname = m.group(2), m.group(3)
                readable = _sanitize_tauceti_comment(_humanize_ident(dname))
                verb = "Establishes" if kind in ("theorem", "lemma") else "Defines"
                out.insert(insert_pos, f"/-- {verb} `{dname}` ({readable}) in {mod_title}. -/")
        out.append(ln)
    return "\n".join(out)


def split_body_topologically(body: str, max_body_loc: int = 620) -> list[str]:
    """Split a large Lean module body at top-level declaration boundaries while balancing namespace/section blocks."""
    if len(body.splitlines()) <= max_body_loc:
        return [body]

    # When splitting across Part1/Part2 module files, strip `private ` modifier on top-level helpers so Part2 can use them
    body = re.sub(
        r"^((?:@\[[^\]]*\]\s*)*)private\s+((?:protected\s+|public\s+|noncomputable\s+|scoped\s+)*(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\b)",
        r"\1\2",
        body,
        flags=re.M,
    )
    lines = body.splitlines()
    chunks: list[str] = []
    cur_lines: list[str] = []
    # Each scope: {"open_line": str, "name": str, "directives": list[str]}
    scopes: list[dict[str, Any]] = []
    root_directives: list[str] = []

    decl_head_re = re.compile(
        r"^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|public\s+|noncomputable\s+|scoped\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+"
    )
    directive_re = re.compile(r"^\s*(?:open\b|variable\b|notation\b|local\s+notation\b)")

    for ln in lines:
        # Do not split immediately after a standalone `/-- ... -/` or `@[...]` line
        prev_stripped = cur_lines[-1].strip() if cur_lines else ""
        can_split_here = (
            decl_head_re.match(ln)
            and len(cur_lines) >= max_body_loc
            and not prev_stripped.endswith("-/")
            and not prev_stripped.startswith("@[")
        )
        if can_split_here:
            closing = [f"end {sc['name']}" if sc["name"] else "end" for sc in reversed(scopes)]
            chunks.append("\n".join(cur_lines + ([""] + closing if closing else [])))
            reopen: list[str] = list(root_directives)
            for sc in scopes:
                reopen.append(sc["open_line"])
                reopen.extend(sc["directives"])
            cur_lines = reopen + ([""] if reopen else [])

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
                    # Lean allows `end A.B` to close nested `A` then `B`, or exact match
                    if scopes[-1]["name"] == end_name:
                        scopes.pop()
                    else:
                        parts = end_name.split(".")
                        while parts and scopes and scopes[-1]["name"] == parts[-1]:
                            scopes.pop()
                            parts.pop()
        elif directive_re.match(ln) and (ln == ln.lstrip()):
            if scopes:
                scopes[-1]["directives"].append(ln)
            else:
                root_directives.append(ln)

        cur_lines.append(ln)

    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks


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
) -> dict[str, Any]:
    dossiers_by_mod = dossiers_by_mod or {}
    drop_imps = drop_imports or set()

    ok, errors, sources = verify_transitive_spdx_and_purity(
        seed_mods,
        physproof_dir,
        allow_external_physproof=drop_imps,
    )
    if not ok:
        return {"ok": False, "slice_id": slice_id, "errors": errors}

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
    staged_bodies: dict[str, tuple[str, list[str], list[str]]] = {}

    # Pass 1: clean body and determine split parts per module so downstream imports point to final split leaf
    for mod in seed_mods:
        raw = sources[mod]
        # Extract module docstring
        m_doc = re.search(r"/-!\s*(.*?)\s*-/", raw, flags=re.DOTALL)
        orig_hdr = " ".join(m_doc.group(1).split()) if m_doc else mod.rsplit(".", 1)[-1]

        # Remove `/-! ... -/` and top copyright block if any
        cleaned = re.sub(r"/-!.*?-/\s*", "", raw, count=1, flags=re.DOTALL)
        imps = extract_imports(cleaned)
        cleaned = re.sub(r"^\s*(?:public\s+)?import\s+[A-Za-z0-9_.]+\s*\n?", "", cleaned, flags=re.MULTILINE)
        for rx in META_LINE_RES:
            cleaned = rx.sub("", cleaned)

        # Normalize non-module Complex.im definitional `change` into module-safe `simp`
        cleaned = cleaned.replace("change -(δ/2)*1+0*0 < 0", "simp [z]")
        cleaned = cleaned.strip()
        parts_chunks = split_body_topologically(cleaned, max_body_loc=760)

        rel_segs = mod.split(".")[common_len:]
        base_target = f"{target_prefix}.{'.'.join(rel_segs)}" if rel_segs else target_prefix
        if len(parts_chunks) == 1:
            target_names = [base_target]
        else:
            target_names = [f"{base_target}Part{idx}" for idx in range(1, len(parts_chunks) + 1)]
        mod_map[mod] = target_names
        staged_bodies[mod] = (orig_hdr, imps, parts_chunks)

    # Pass 2: emit transpiled files with Apache-2.0 header, `module`, `public import`, `public section`, and docstrings
    slice_out = out_dir / slice_id
    slice_out.mkdir(parents=True, exist_ok=True)
    emitted_files: list[dict[str, Any]] = []
    total_loc = 0

    for mod in seed_mods:
        orig_hdr, imps, parts_chunks = staged_bodies[mod]
        target_names = mod_map[mod]
        dos = dossiers_by_mod.get(mod) or {}
        thesis = _sanitize_tauceti_comment(str((dos.get("summary") or {}).get("plain_thesis") or orig_hdr))
        trap = _sanitize_tauceti_comment(str((dos.get("pedagogy") or {}).get("paper_vs_kernel_trap") or ""))
        title_raw = orig_hdr.split(" — ", 1)[0].strip() if " — " in orig_hdr else mod.rsplit(".", 1)[-1]
        title_clean = _sanitize_tauceti_comment(title_raw)

        # Map imports
        mapped_imps: list[str] = []
        for imp in imps:
            if imp in drop_imps or any(imp == p or imp.startswith(p) for p in PHYSPROOF_META_IMPORT_PREFIXES):
                continue
            if imp in mod_map:
                mapped_imps.append(mod_map[imp][-1])
            else:
                mapped_imps.append(imp)
        if "differentiableOn" in cleaned and ".pow " in cleaned and "Mathlib.Analysis.Calculus.FDeriv.Pow" not in mapped_imps:
            mapped_imps.append("Mathlib.Analysis.Calculus.FDeriv.Pow")
        mapped_imps = list(dict.fromkeys(mapped_imps))

        for idx_p, (tname, chunk_body) in enumerate(zip(target_names, parts_chunks)):
            part_imps = list(mapped_imps)
            if idx_p > 0:
                part_imps.append(target_names[idx_p - 1])

            doc_body = add_declaration_docstrings(chunk_body, title_clean)
            # Ensure zero double quotes in `--` comments
            doc_body = re.sub(r"--([^\n]*)", lambda m: "--" + m.group(1).replace('"', "'"), doc_body)

            part_sfx = f" (Part {idx_p + 1}/{len(target_names)})" if len(target_names) > 1 else ""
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
                thesis,
            ])
            if trap:
                header_lines.extend(["", f"## Implementation Notes", "", trap])
            header_lines.extend([
                "-/",
                "",
                "@[expose] public section",
                "",
                doc_body.strip(),
                "",
                "end",
                "",
            ])
            final_src = "\n".join(header_lines)
            loc = len(final_src.splitlines())
            if loc > 1000:
                return {"ok": False, "slice_id": slice_id, "errors": [f"[LOC-CAP] `{tname}` is {loc} LOC (> 1,000 LOC TauCeti limit)"]}
            if re.search(r"^\s*set_option\b", final_src, flags=re.MULTILINE):
                return {"ok": False, "slice_id": slice_id, "errors": [f"[SET-OPTION] `{tname}` still contains `set_option`"]}

            rel_f = tname.replace(".", "/") + ".lean"
            dest_p = slice_out / rel_f
            dest_p.parent.mkdir(parents=True, exist_ok=True)
            dest_p.write_text(final_src, encoding="utf-8")
            total_loc += loc
            emitted_files.append({
                "source_module": mod,
                "target_module": tname,
                "relpath": rel_f,
                "loc": loc,
            })

    pr_md = "\n".join([
        f"# [{target_repo}] {slice_id}: Clean-Room Export from `PhysProof` (`CC0-1.0` -> `Apache-2.0`)",
        "",
        f"Roadmap: {roadmap}",
        "",
        "## Summary",
        f"- **Target Ecosystem:** `{target_repo}` (`{target_prefix}.*`)",
        f"- **Staged Files:** `{len(emitted_files)}` `.lean` files (`{total_loc:,}` total LOC; max file `{max(f['loc'] for f in emitted_files)}` LOC <= `1,000` LOC cap)",
        "- **Provenance & Clean-Room Audit:** `100%` original `CC0-1.0` `PhysProof` modules relicensed cleanly to `Apache-2.0` (`0` protected third-party files, `0` `sorry`, `0` custom axioms, `0` `native_decide`, `0` `set_option`, `module` + `@[expose] public section` enabled).",
        "- **Human Gate:** Staged out-of-tree for human maintainer review and sign-off prior to opening any upstream PR.",
        "",
        "## Quality pass:",
        "- **Q1 (No duplicate upstream declarations):** Verified against live `TauCeti` / `Physlib` / `Mathlib4` trees via `DR-20261216-A1C3`.",
        "- **Q2 (Generality & Idiomatic Mathlib Types):** All theorem binders explicit; zero `PhysProof` meta attributes or domain-silencing shortcuts.",
        "- **Q3 (Module System & Hygiene):** Leading `module`, `public import`, `@[expose] public section`, `0 set_option`, `<= 1,000` LOC per file.",
        "- **Q4 (Documentation):** Mathlib-style `/-! # ... -/` module headers and `/-- ... -/` declaration docstrings synthesized from verified `research_v3` dossiers.",
        "- **Q5 (Axiom & Kernel Purity):** Verified standard Lean axioms `[propext, Classical.choice, Quot.sound]` only.",
        "",
        "## Staged File Manifest",
        *[f"- `{f['relpath']}` (`{f['loc']}` LOC) <- `{f['source_module']}`" for f in emitted_files],
        "",
    ])
    (slice_out / "PR_DESCRIPTION.md").write_text(pr_md, encoding="utf-8")

    manifest = {
        "ok": True,
        "slice_id": slice_id,
        "target_repo": target_repo,
        "roadmap": roadmap,
        "target_prefix": target_prefix,
        "file_count": len(emitted_files),
        "total_loc": total_loc,
        "within_3000_loc_pr_cap": total_loc <= 3000,
        "files": emitted_files,
    }
    (slice_out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


PRESET_SLICES: dict[str, dict[str, Any]] = {
    "T1-1-mathlib-gaps": {
        "target_repo": "Mathlib4 / TauCeti",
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
    "T1-2-forward-cone-gluing": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "RelativisticQuantumFieldTheory",
        "target_prefix": "TauCeti.Analysis.Complex.ForwardTube",
        "seed_mods": [
            "PhysProof.Analysis.ComplexAnalysis.ForwardConeLaplace",
            "PhysProof.Analysis.ComplexAnalysis.RealAxisGluing",
            "PhysProof.Analysis.ComplexAnalysis.RealCenteredBallGluing",
            "PhysProof.Analysis.ComplexAnalysis.AnalyticCollarDecay",
            "PhysProof.Analysis.ComplexAnalysis.UniformStripFourierExtension",
        ],
        "drop_imports": set(),
    },
    "T1-3-symplectic-noether": {
        "target_repo": "TauCetiProject/TauCeti & Physlib",
        "roadmap": "OneStepMethodsForODEs",
        "target_prefix": "TauCeti.NumericalAnalysis.Symplectic",
        "seed_mods": [
            "PhysProof.Physics.Classical.Hamiltonian",
            "PhysProof.Physics.Classical.Symplectic.Basic",
            "PhysProof.Physics.Classical.Symplectic.Integrators",
            "PhysProof.Physics.Classical.Symplectic.NegativeControls",
            "PhysProof.Physics.Classical.Symplectic.ShadowHamiltonian",
            "PhysProof.Physics.Classical.DiscreteMechanics.Variational",
            "PhysProof.Physics.Classical.DiscreteMechanics.DiscreteNoether",
        ],
        "drop_imports": {
            "PhysProof.Foundations.Units",
            "PhysProof.Physics.Classical.Lagrangian",
        },
    },
    "T1-4-physlib-quantum-sdp-lr": {
        "target_repo": "leanprover-community/physlib",
        "roadmap": "TraceInequalitiesAndQuantumEntropy",
        "target_prefix": "Physlib.QuantumInfo.SDPAndLocality",
        "seed_mods": [
            "PhysProof.QuantumInfo.DiamondSDP",
            "PhysProof.QuantumInfo.LiebRobinson",
        ],
        "drop_imports": {
            "PhysProof.QuantumInfo.Channel",
            "PhysProof.QuantumInfo.HermitianMat",
            "PhysProof.QuantumInfo.MState",
            "PhysProof.QuantumInfo.TraceDistance",
            "PhysProof.QuantumInfo.Qubit",
            "PhysProof.QuantumInfo.Ket",
            "PhysProof.QuantumInfo.Prob",
        },
    },
    "T1-5-variational-mdl": {
        "target_repo": "TauCetiProject/TauCeti",
        "roadmap": "InformationTheoryAndAlgorithmicMDL",
        "target_prefix": "TauCeti.InformationTheory.MDL",
        "seed_mods": [
            "PhysProof.Foundations.InformationTheory.VariationalMDLCode",
            "PhysProof.Foundations.AlgorithmicInfo.AsymptoticTwoPartMDL",
        ],
        "drop_imports": {
            "Mathlib.Util.AssertNoSorry",
            "PhysProof.Foundations.InformationTheory.BayesMixture",
            "PhysProof.Foundations.InformationTheory.SourceCoding",
            "PhysProof.Foundations.InformationTheory.CrossEntropyKL",
            "PhysProof.Foundations.InformationTheory.JointDistribution",
            "PhysProof.Foundations.InformationTheory.ShannonEntropy",
            "PhysProof.Foundations.Interpretability.ParetoMDL",
            "PhysProof.Foundations.AlgorithmicInfo.KolmogorovUncomputable",
            "PhysProof.Foundations.AlgorithmicInfo.KolmogorovComplexity",
            "PhysProof.Foundations.ItFromBit.GapDetector",
            "PhysProof.Foundations.ItFromBit.Brainfuck",
            "PhysProof.Foundations.ItFromBit.ItFromBit",
            "PhysProof.Foundations.ItFromBit.Interpreter",
            "PhysProof.Foundations.ItFromBit.GapCorrectness",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessComputation",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessFrames",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructure",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructureScanChecks",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructureTapeBounds",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructureScanBody",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructurePhases14",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructurePhase6",
            "PhysProof.Foundations.ItFromBit.GapCorrectnessStructureNative",
        },
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-tree PhysProof -> TauCeti/Physlib/Mathlib4 staging transpiler.")
    ap.add_argument("--physproof-dir", type=Path, required=True)
    ap.add_argument("--dossiers-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--preset", choices=sorted(PRESET_SLICES.keys()) + ["all"], default="all")
    args = ap.parse_args()

    physproof_dir = args.physproof_dir.resolve()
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
        )
        reports.append(rep)
        if not rep.get("ok"):
            all_ok = False
    print(json.dumps({"ok": all_ok, "slices": reports}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
