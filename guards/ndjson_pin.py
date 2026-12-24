#!/usr/bin/env python3
"""Kernel-Level `lean4export 3.1.0` NDJSON Statement/Type-Cone Pinning & Origin Auditor.

Pure Python >=3.10 standard library (zero third-party dependencies). Complements
the zero-Lean source-text Gate-0 scanner (`guards/rsi_guard.py`) by operating
directly on the kernel-elaborated `lean4export 3.1.0` NDJSON proof closure that
`nanoda_lib 0.4.33` typechecks.

Closes source-parser / elaboration-surface loopholes (`open scoped`, `mutual`,
`attribute [instance]`, `variable` binders, namespace shadowing, escaped names)
via three fail-closed guarantees:
  1. **ID-Invariant Merkle-DAG Hashing (`physproof-ndjson-pin/v1`):**
     Canonicalizes every kernel `Name`, `Level`, and `Expr` structurally by
     content (completely invariant to `in`/`il`/`ie` table renumbering and
     alpha-renaming of cosmetic binder names, while preserving de Bruijn `bvar`
     indices and `binderInfo`). Refactoring a theorem's proof body preserves
     both `kernel_statement_sha256` and `kernel_statement_and_type_cone_sha256`.
  2. **Transitive Kernel Type-Cone Pinning (`type_cone`):**
     Hashes the target theorem's `type` plus every reachable `def` (type + value
     + safety + hints), `inductive` block (types + ctors + full recursor rules,
     closing recursor-rule forgery), `axiom`, `opaque`, `quot`, and referenced
     `thm` type in the theorem's statement cone.
  3. **Full Proof-Trust Audit & Statement-Origin Separation (`proof_cone`):**
     Traverses both `type` and `value` of the target theorem in linear `O(|V|)`
     time to audit reached axioms (`<= {propext, Classical.choice, Quot.sound}`
     by default), unsafe declarations, partial definitions, and non-allowlisted
     opaque constants, and enforces statement-origin boundaries via:
       - `forbidden_statement_prefixes` (denylist on `type_cone`),
       - `origin_project_roots` + `allowed_statement_prefixes` (project-scoped
         origin separation: every project constant in `type_cone` must originate
         from an approved spec/contract prefix), or
       - strict global `allowed_statement_prefixes` (+ optional `foundation_constants`
         lockfile set).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "physproof-ndjson-pin/v1"
SUPPORTED_EXPORT_FORMAT_VERSIONS: frozenset[str] = frozenset({"3.1.0"})
SUPPORTED_TIERS: frozenset[str] = frozenset({"kernel_pure", "zero_axiom"})
DEFAULT_TIER = "kernel_pure"

NDJSON_RECORD_KIND_KEYS: frozenset[str] = frozenset(
    {"meta", "in", "il", "ie", "thm", "def", "axiom", "opaque", "quot", "inductive"}
)
NDJSON_IN_PAYLOAD_KEYS: frozenset[str] = frozenset({"str", "num"})
NDJSON_IL_PAYLOAD_KEYS: frozenset[str] = frozenset({"succ", "max", "imax", "param"})
NDJSON_IE_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {"bvar", "sort", "const", "app", "lam", "forallE", "letE", "proj", "natVal", "strVal", "mdata"}
)

DEFAULT_ALLOWED_AXIOMS: frozenset[str] = frozenset(
    {
        "propext",
        "Classical.choice",
        "Quot.sound",
    }
)

# Lean v4.37.0 `Init` core non-unsafe opaques present in pure zero-Mathlib closures
# (e.g. `String.Internal.append` referenced by `Init` core string helpers).
DEFAULT_ALLOWED_OPAQUES: frozenset[str] = frozenset(
    {
        "String.Internal.append",
    }
)


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _len_prefixed(tag: bytes, parts: Sequence[bytes]) -> bytes:
    buf = bytearray()
    buf.extend(tag)
    buf.extend(b"|")
    for p in parts:
        buf.extend(str(len(p)).encode("ascii"))
        buf.extend(b":")
        buf.extend(p)
        buf.extend(b";")
    return bytes(buf)


def _format_name_segment(seg: str) -> str:
    """Escape a Lean `Name.str` segment containing `.`, `«`, `»`, or empty string."""
    if not seg or "." in seg or "«" in seg or "»" in seg:
        return f"«{seg}»"
    return seg


def _name_matches_prefix(name: str, prefix: str) -> bool:
    """Match exact constant name or hierarchical namespace prefix (`Foo` or `Foo.`)."""
    clean = prefix.rstrip(".")
    return name == clean or name.startswith(clean + ".")


@dataclass(frozen=True)
class NdjsonClosure:
    """Parsed, structurally validated `lean4export 3.1.0` NDJSON environment."""

    meta: dict[str, Any]
    names: dict[int, str]
    name_segments: dict[int, tuple[tuple[str, Any], ...]]
    name_tokens: dict[int, bytes]
    levels: dict[int, dict[str, Any]]
    exprs: dict[int, dict[str, Any]]
    decls: dict[str, tuple[str, dict[str, Any]]]
    inductive_blocks: dict[str, dict[str, Any]]


def _open_ndjson_lines(path: Path) -> Iterable[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from fh
    else:
        with path.open("r", encoding="utf-8") as fh:
            yield from fh


def _unwrap_raw_mdata(exprs: dict[int, dict[str, Any]], eid: int) -> int:
    seen: set[int] = set()
    while eid in exprs and "mdata" in exprs[eid]:
        if eid in seen:
            raise ValueError(f"Cyclic mdata expr id {eid}")
        seen.add(eid)
        eid = exprs[eid]["mdata"]["expr"]
    if eid not in exprs:
        raise ValueError(f"Dangling expr id {eid}")
    return eid


def _raw_expr_contains_any_const(
    exprs: dict[int, dict[str, Any]], root_eid: int, targets: set[int]
) -> bool:
    seen: set[int] = set()
    stack: list[int] = [root_eid]
    while stack:
        eid = stack.pop()
        if eid in seen:
            continue
        seen.add(eid)
        rec = exprs.get(eid)
        if rec is None:
            raise ValueError(f"Dangling expr id {eid}")
        if "const" in rec:
            if rec["const"]["name"] in targets:
                return True
        elif "app" in rec:
            stack.append(rec["app"]["fn"])
            stack.append(rec["app"]["arg"])
        elif "lam" in rec:
            stack.append(rec["lam"]["type"])
            stack.append(rec["lam"]["body"])
        elif "forallE" in rec:
            stack.append(rec["forallE"]["type"])
            stack.append(rec["forallE"]["body"])
        elif "letE" in rec:
            stack.append(rec["letE"]["type"])
            stack.append(rec["letE"]["value"])
            stack.append(rec["letE"]["body"])
        elif "proj" in rec:
            if rec["proj"]["typeName"] in targets:
                return True
            stack.append(rec["proj"]["struct"])
        elif "mdata" in rec:
            stack.append(rec["mdata"]["expr"])
    return False


def _raw_level_matches_param(
    levels: dict[int, dict[str, Any]],
    name_segments: dict[int, tuple[tuple[str, Any], ...]],
    lid: int,
    expected_lp_nid: int,
) -> bool:
    rec = levels.get(lid)
    if rec is None or "param" not in rec:
        return False
    return name_segments.get(rec["param"]) == name_segments.get(expected_lp_nid)


def _validate_single_kind_record(obj: dict[str, Any], lineno: int) -> str:
    matched_kinds = NDJSON_RECORD_KIND_KEYS.intersection(obj.keys())
    if len(matched_kinds) != 1:
        raise ValueError(
            f"NDJSON line {lineno} must have exactly 1 record kind (found {sorted(matched_kinds)}, nanoda_lib#96 guard)"
        )
    rec_kind = next(iter(matched_kinds))
    if rec_kind in ("meta", "thm", "def", "axiom", "opaque", "quot", "inductive") and len(obj) != 1:
        raise ValueError(
            f"NDJSON line {lineno} has unexpected extra keys on {rec_kind!r}: {sorted(obj.keys())} (nanoda_lib#96 guard)"
        )
    return rec_kind


def _check_inductive_inductive_block(
    exprs: dict[int, dict[str, Any]],
    names: dict[int, str],
    block_types: Sequence[dict[str, Any]],
    block_ctors: Sequence[dict[str, Any]],
    block_all_ids: set[int],
    block_ctor_rec_ids: set[int],
    lineno: int,
) -> None:
    for t in block_types:
        tnid = t["name"]
        if _raw_expr_contains_any_const(exprs, t["type"], block_all_ids):
            raise ValueError(
                f"Line {lineno}: inductive-inductive reference in type {names[tnid]!r} (nanoda_lib#100 guard)"
            )
    for c in block_ctors:
        if _raw_expr_contains_any_const(exprs, c["type"], block_ctor_rec_ids):
            raise ValueError(
                f"Line {lineno}: inductive-inductive ctor references block ctor/rec (nanoda_lib#100 guard)"
            )


def _check_ctor_self_nested(
    exprs: dict[int, dict[str, Any]],
    levels: dict[int, dict[str, Any]],
    name_segments: dict[int, tuple[tuple[str, Any], ...]],
    root_eid: int,
    block_type_ids: set[int],
    ctor_lps: Sequence[int],
    num_params: int,
    lineno: int,
) -> None:
    # Walk binder domains of the constructor telescope (the return type head is checked by #95)
    stack: list[tuple[int, int]] = []
    cur_t = _unwrap_raw_mdata(exprs, root_eid)
    t_depth = 0
    while "forallE" in exprs[cur_t] or "letE" in exprs[cur_t]:
        rec_t = exprs[cur_t]
        if "forallE" in rec_t:
            stack.append((rec_t["forallE"]["type"], t_depth))
            cur_t = _unwrap_raw_mdata(exprs, rec_t["forallE"]["body"])
        else:
            stack.append((rec_t["letE"]["type"], t_depth))
            stack.append((rec_t["letE"]["value"], t_depth))
            cur_t = _unwrap_raw_mdata(exprs, rec_t["letE"]["body"])
        t_depth += 1
    visited: set[tuple[int, int]] = set()
    while stack:
        raw_e, depth = stack.pop()
        eid = _unwrap_raw_mdata(exprs, raw_e)
        if (eid, depth) in visited:
            continue
        visited.add((eid, depth))
        rec = exprs[eid]
        if "app" in rec or "const" in rec:
            args: list[int] = []
            cur = eid
            while "app" in exprs[cur]:
                args.append(exprs[cur]["app"]["arg"])
                cur = _unwrap_raw_mdata(exprs, exprs[cur]["app"]["fn"])
            args.reverse()
            hrec = exprs[cur]
            if "const" in hrec and hrec["const"]["name"] in block_type_ids:
                for a in args:
                    if _raw_expr_contains_any_const(exprs, a, block_type_ids):
                        raise ValueError(
                            f"Line {lineno}: self-nested inductive occurrence inside argument (nanoda_lib#101 guard)"
                        )
                us = hrec["const"].get("us") or []
                if len(us) != len(ctor_lps) or any(
                    not _raw_level_matches_param(levels, name_segments, u_lid, lp_nid)
                    for u_lid, lp_nid in zip(us, ctor_lps)
                ):
                    raise ValueError(
                        f"Line {lineno}: recursive inductive occurrence uses non-parameter universe level (nanoda_lib#95/#101 guard)"
                    )
                if len(args) < num_params or depth < num_params:
                    raise ValueError(
                        f"Line {lineno}: recursive inductive occurrence under-applied to parameters (nanoda_lib#101 guard)"
                    )
                for j in range(num_params):
                    aj = _unwrap_raw_mdata(exprs, args[j])
                    arec = exprs[aj]
                    if "bvar" not in arec or arec["bvar"] != depth - 1 - j:
                        raise ValueError(
                            f"Line {lineno}: non-uniform/self-nested inductive parameter arg (nanoda_lib#101 guard)"
                        )
                for a in args[num_params:]:
                    stack.append((a, depth))
            else:
                if "const" not in hrec:
                    stack.append((cur, depth))
                for a in args:
                    stack.append((a, depth))
        elif "lam" in rec:
            stack.append((rec["lam"]["type"], depth))
            stack.append((rec["lam"]["body"], depth + 1))
        elif "forallE" in rec:
            stack.append((rec["forallE"]["type"], depth))
            stack.append((rec["forallE"]["body"], depth + 1))
        elif "letE" in rec:
            stack.append((rec["letE"]["type"], depth))
            stack.append((rec["letE"]["value"], depth))
            stack.append((rec["letE"]["body"], depth + 1))
        elif "proj" in rec:
            stack.append((rec["proj"]["struct"], depth))


def parse_ndjson_lines(lines: Iterable[str]) -> NdjsonClosure:
    """Parse and structurally validate a `lean4export 3.1.0` NDJSON stream.

    Fails closed on:
      - missing or unsupported `meta.format.version`;
      - multi-kind or extra-key JSON records (`nanoda_lib#96`);
      - duplicate `in`, `il`, or `ie` IDs or duplicate declaration names across kinds;
      - forward/dangling `in` parent references;
      - universe-polymorphic `Bool`/`Bool.true` (`lean4#17202`), constructor return
        non-parameter levels (`nanoda_lib#95`), inductive-inductive blocks (`#100`),
        self-nested inductives (`#101`), and indexed 1-ctor / invalid `proj` (`#102`).
    """
    meta: dict[str, Any] | None = None
    names: dict[int, str] = {0: ""}
    name_segments: dict[int, tuple[tuple[str, Any], ...]] = {0: ()}
    name_tokens: dict[int, bytes] = {0: b"N0"}
    levels: dict[int, dict[str, Any]] = {0: {"zero": True}}
    exprs: dict[int, dict[str, Any]] = {}
    decls: dict[str, tuple[str, dict[str, Any]]] = {}
    inductive_blocks: dict[str, dict[str, Any]] = {}
    seen_decl_paths: set[tuple[tuple[str, Any], ...]] = set()
    ind_proj_meta: dict[int, tuple[int, int, bool, int]] = {}
    proj_sites: list[tuple[int, int, int]] = []

    def resolve_decl_name(nid: Any, kind: str, lineno: int) -> str:
        if not isinstance(nid, int) or nid not in names:
            raise ValueError(f"Dangling or invalid name id {nid!r} for {kind!r} at line {lineno}")
        return names[nid]

    def register_decl(
        nid: int, decl_name: str, kind: str, payload: dict[str, Any], lineno: int
    ) -> None:
        if not decl_name:
            raise ValueError(f"Empty declaration name for kind={kind!r}")
        segs = name_segments[nid]
        if decl_name in decls or segs in seen_decl_paths:
            raise ValueError(f"Duplicate declaration in NDJSON stream: {decl_name!r}")
        # lean4#17202: reject universe-polymorphic Bool / Bool.true / Bool.false or inductive Bool.true
        is_bool_root = segs == (("str", "Bool"),)
        is_bool_ctor = segs in ((("str", "Bool"), ("str", "true")), (("str", "Bool"), ("str", "false")))
        lps = payload.get("levelParams") or []
        bool_17202_bad = ((is_bool_root or is_bool_ctor) and bool(lps)) or (kind == "inductive" and is_bool_ctor)
        if bool_17202_bad:
            raise ValueError(f"Line {lineno}: universe-polymorphic or inductive Bool.true forbidden (lean4#17202 guard)")
        seen_decl_paths.add(segs)
        decls[decl_name] = (kind, payload)

    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at NDJSON line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"NDJSON line {lineno} must be a JSON object")

        rec_kind = _validate_single_kind_record(obj, lineno)

        if rec_kind == "meta":
            if meta is not None:
                raise ValueError(f"Duplicate meta record at line {lineno}")
            meta = obj["meta"]
            fmt_ver = (meta.get("format") or {}).get("version")
            if fmt_ver not in SUPPORTED_EXPORT_FORMAT_VERSIONS:
                raise ValueError(
                    f"Unsupported lean4export format.version={fmt_ver!r} "
                    f"(supported={sorted(SUPPORTED_EXPORT_FORMAT_VERSIONS)})"
                )
            continue

        if rec_kind == "in":
            other_keys = set(obj.keys()) - {"in"}
            if len(other_keys) != 1 or not other_keys.issubset(NDJSON_IN_PAYLOAD_KEYS):
                raise ValueError(f"Invalid keys on 'in' record at line {lineno}: {sorted(obj.keys())}")
            nid = obj["in"]
            if not isinstance(nid, int) or nid <= 0:
                raise ValueError(f"Invalid name id {nid!r} at line {lineno}")
            if nid in names:
                raise ValueError(f"Duplicate name id {nid} at line {lineno}")
            if "str" in obj:
                pre = obj["str"]["pre"]
                seg = obj["str"]["str"]
                if pre not in names or not isinstance(seg, str):
                    raise ValueError(f"Invalid str name record {nid} at line {lineno}")
                parent = names[pre]
                fseg = _format_name_segment(seg)
                names[nid] = f"{parent}.{fseg}" if parent else fseg
                name_segments[nid] = name_segments[pre] + (("str", seg),)
                name_tokens[nid] = _len_prefixed(
                    b"NS", [name_tokens[pre], seg.encode("utf-8")]
                )
            elif "num" in obj:
                pre = obj["num"]["pre"]
                num = obj["num"]["i"]
                if pre not in names or not isinstance(num, int):
                    raise ValueError(f"Invalid num name record {nid} at line {lineno}")
                parent = names[pre]
                names[nid] = f"{parent}.{num}" if parent else str(num)
                name_segments[nid] = name_segments[pre] + (("num", num),)
                name_tokens[nid] = _len_prefixed(
                    b"NN", [name_tokens[pre], str(num).encode("ascii")]
                )
            continue

        if rec_kind == "il":
            other_keys = set(obj.keys()) - {"il"}
            if len(other_keys) != 1 or not other_keys.issubset(NDJSON_IL_PAYLOAD_KEYS):
                raise ValueError(f"Invalid keys on 'il' record at line {lineno}: {sorted(obj.keys())}")
            lid = obj["il"]
            if not isinstance(lid, int) or lid <= 0:
                raise ValueError(f"Invalid level id {lid!r} at line {lineno}")
            if lid in levels:
                raise ValueError(f"Duplicate level id {lid} at line {lineno}")
            levels[lid] = obj
            continue

        if rec_kind == "ie":
            other_keys = set(obj.keys()) - {"ie"}
            if len(other_keys) != 1 or not other_keys.issubset(NDJSON_IE_PAYLOAD_KEYS):
                raise ValueError(f"Invalid keys on 'ie' record at line {lineno}: {sorted(obj.keys())}")
            eid = obj["ie"]
            if not isinstance(eid, int) or eid < 0:
                raise ValueError(f"Invalid expr id {eid!r} at line {lineno}")
            if eid in exprs:
                raise ValueError(f"Duplicate expr id {eid} at line {lineno}")
            if "proj" in obj:
                pobj = obj["proj"]
                proj_sites.append((eid, pobj["typeName"], pobj["idx"]))
            exprs[eid] = obj
            continue

        if rec_kind in ("thm", "def", "axiom", "opaque", "quot"):
            payload = obj[rec_kind]
            nid = payload.get("name")
            register_decl(nid, resolve_decl_name(nid, rec_kind, lineno), rec_kind, payload, lineno)
            continue

        if rec_kind == "inductive":
            block = obj["inductive"]
            block_types = block.get("types") or []
            block_ctors = block.get("ctors") or []
            block_recs = block.get("recs") or []
            if not block_types:
                raise ValueError(f"Inductive block with empty types at line {lineno}")
            block_type_ids: set[int] = set()
            block_ctor_rec_ids: set[int] = set()
            type_lps: dict[int, list[int]] = {}
            for t in block_types:
                tnid = t.get("name")
                tname = resolve_decl_name(tnid, "inductive", lineno)
                register_decl(tnid, tname, "inductive", t, lineno)
                inductive_blocks[tname] = block
                block_type_ids.add(tnid)
                type_lps[tnid] = list(t.get("levelParams") or [])
            for c in block_ctors:
                cnid = c.get("name")
                cname = resolve_decl_name(cnid, "ctor", lineno)
                register_decl(cnid, cname, "ctor", c, lineno)
                inductive_blocks[cname] = block
                block_ctor_rec_ids.add(cnid)
            for r in block_recs:
                rnid = r.get("name")
                rname = resolve_decl_name(rnid, "rec", lineno)
                register_decl(rnid, rname, "rec", r, lineno)
                inductive_blocks[rname] = block
                block_ctor_rec_ids.add(rnid)
            block_all_ids = block_type_ids | block_ctor_rec_ids

            # #100 inductive-inductive guard + #102 metadata capture
            _check_inductive_inductive_block(
                exprs, names, block_types, block_ctors, block_all_ids, block_ctor_rec_ids, lineno
            )
            for t in block_types:
                tnid = t["name"]
                ctors_for_t = [c for c in block_ctors if c.get("induct") == tnid]
                ind_proj_meta[tnid] = (
                    int(t.get("numIndices", 0)),
                    len(ctors_for_t),
                    len(block_types) > 1,
                    int(ctors_for_t[0].get("numFields", 0)) if len(ctors_for_t) == 1 else 0,
                )

            # #95 imax 0 u return level guard, #101 self-nested guard
            for c in block_ctors:
                ind_nid = c.get("induct")
                if ind_nid not in type_lps:
                    raise ValueError(f"Line {lineno}: ctor references unknown inductive {ind_nid!r}")
                ctor_lps = list(c.get("levelParams") or [])
                if len(ctor_lps) != len(type_lps[ind_nid]):
                    raise ValueError(f"Line {lineno}: ctor levelParams arity mismatch (nanoda_lib#95 guard)")
                cur = _unwrap_raw_mdata(exprs, c["type"])
                while "forallE" in exprs[cur] or "letE" in exprs[cur]:
                    cur = _unwrap_raw_mdata(
                        exprs,
                        exprs[cur]["forallE"]["body"] if "forallE" in exprs[cur] else exprs[cur]["letE"]["body"],
                    )
                while "app" in exprs[cur]:
                    cur = _unwrap_raw_mdata(exprs, exprs[cur]["app"]["fn"])
                hrec = exprs[cur]
                if "const" not in hrec or hrec["const"]["name"] != ind_nid:
                    raise ValueError(f"Line {lineno}: ctor return head does not match inductive (nanoda_lib#95 guard)")
                ret_us = hrec["const"].get("us") or []
                ret_level_bad = len(ret_us) != len(ctor_lps) or any(
                    not _raw_level_matches_param(levels, name_segments, u_lid, lp_nid)
                    for u_lid, lp_nid in zip(ret_us, ctor_lps)
                )
                if ret_level_bad:
                    raise ValueError(
                        f"Line {lineno}: ctor return type uses non-parameter level e.g. imax 0 u (nanoda_lib#95 guard)"
                    )
                _check_ctor_self_nested(
                    exprs,
                    levels,
                    name_segments,
                    c["type"],
                    block_type_ids,
                    ctor_lps,
                    int(c.get("numParams", 0)),
                    lineno,
                )
            continue

    if meta is None:
        raise ValueError("Missing mandatory `meta` record in NDJSON stream")

    # #102: reject Expr::Proj on indexed 1-ctor / non-structure / out-of-bounds inductives
    for eid, tn, idx in proj_sites:
        pmeta = ind_proj_meta.get(tn)
        if pmeta is None:
            raise ValueError(f"Expr::Proj ie:{eid} targets unknown inductive id {tn} (nanoda_lib#102 guard)")
        num_idx, ctors_len, is_mut, n_fields = pmeta
        if num_idx != 0 or ctors_len != 1 or is_mut or not isinstance(idx, int) or idx < 0 or idx >= n_fields:
            raise ValueError(
                f"Expr::Proj ie:{eid} invalid on inductive {names.get(tn)!r} "
                f"(numIndices={num_idx}, ctors={ctors_len}, mutual={is_mut}, idx={idx}, fields={n_fields}; nanoda_lib#102 guard)"
            )

    return NdjsonClosure(
        meta=meta,
        names=names,
        name_segments=name_segments,
        name_tokens=name_tokens,
        levels=levels,
        exprs=exprs,
        decls=decls,
        inductive_blocks=inductive_blocks,
    )


def parse_ndjson_file(path: Path) -> NdjsonClosure:
    """Load and parse a `.ndjson` or `.ndjson.gz` `lean4export 3.1.0` closure."""
    return parse_ndjson_lines(_open_ndjson_lines(path))


class _KernelHasher:
    """Linear `O(|V|)`, cycle-safe, ID-invariant Merkle-DAG hasher for Lean kernel terms."""

    def __init__(self, closure: NdjsonClosure) -> None:
        self.c = closure
        self._level_hash_cache: dict[int, bytes] = {0: _sha256_bytes(b"LZ")}
        self._expr_hash_cache: dict[int, bytes] = {}
        self._name_digest_cache: dict[int, bytes] = {}

    def name_digest(self, nid: int) -> bytes:
        cached = self._name_digest_cache.get(nid)
        if cached is not None:
            return cached
        if nid not in self.c.name_tokens:
            raise ValueError(f"Dangling name id: {nid}")
        d = _sha256_bytes(self.c.name_tokens[nid])
        self._name_digest_cache[nid] = d
        return d

    def level_hash(self, lid: int) -> bytes:
        cached = self._level_hash_cache.get(lid)
        if cached is not None:
            return cached
        stack: list[tuple[int, bool]] = [(lid, False)]
        visiting: set[int] = set()
        while stack:
            cur, expanded = stack.pop()
            if cur in self._level_hash_cache:
                continue
            if cur not in self.c.levels:
                raise ValueError(f"Dangling level id: {cur}")
            rec = self.c.levels[cur]
            if not expanded:
                if cur in visiting:
                    raise ValueError(f"Cyclic level DAG at id {cur}")
                visiting.add(cur)
                stack.append((cur, True))
                if "succ" in rec:
                    stack.append((rec["succ"], False))
                elif "max" in rec:
                    a, b = rec["max"]
                    stack.append((b, False))
                    stack.append((a, False))
                elif "imax" in rec:
                    a, b = rec["imax"]
                    stack.append((b, False))
                    stack.append((a, False))
                elif "param" in rec:
                    pass
                else:
                    raise ValueError(f"Unknown level record at id {cur}: {rec!r}")
            else:
                visiting.discard(cur)
                if "succ" in rec:
                    h = _sha256_bytes(_len_prefixed(b"LS", [self._level_hash_cache[rec["succ"]]]))
                elif "max" in rec:
                    a, b = rec["max"]
                    h = _sha256_bytes(
                        _len_prefixed(b"LM", [self._level_hash_cache[a], self._level_hash_cache[b]])
                    )
                elif "imax" in rec:
                    a, b = rec["imax"]
                    h = _sha256_bytes(
                        _len_prefixed(b"LI", [self._level_hash_cache[a], self._level_hash_cache[b]])
                    )
                elif "param" in rec:
                    h = _sha256_bytes(_len_prefixed(b"LP", [self.name_digest(rec["param"])]))
                else:
                    raise ValueError(f"Unknown level record at id {cur}")
                self._level_hash_cache[cur] = h
        return self._level_hash_cache[lid]

    def expr_hash(self, root_eid: int) -> bytes:
        cached = self._expr_hash_cache.get(root_eid)
        if cached is not None:
            return cached
        stack: list[tuple[int, bool]] = [(root_eid, False)]
        visiting: set[int] = set()
        exprs = self.c.exprs
        cache = self._expr_hash_cache
        while stack:
            eid, expanded = stack.pop()
            if eid in cache:
                continue
            if eid not in exprs:
                raise ValueError(f"Dangling expr id: {eid}")
            rec = exprs[eid]
            if not expanded:
                if eid in visiting:
                    raise ValueError(f"Cyclic expr DAG at id {eid}")
                visiting.add(eid)
                stack.append((eid, True))
                if "app" in rec:
                    app = rec["app"]
                    if app["arg"] not in cache:
                        stack.append((app["arg"], False))
                    if app["fn"] not in cache:
                        stack.append((app["fn"], False))
                elif "lam" in rec:
                    lam = rec["lam"]
                    if lam["body"] not in cache:
                        stack.append((lam["body"], False))
                    if lam["type"] not in cache:
                        stack.append((lam["type"], False))
                elif "forallE" in rec:
                    fe = rec["forallE"]
                    if fe["body"] not in cache:
                        stack.append((fe["body"], False))
                    if fe["type"] not in cache:
                        stack.append((fe["type"], False))
                elif "letE" in rec:
                    le = rec["letE"]
                    if le["body"] not in cache:
                        stack.append((le["body"], False))
                    if le["value"] not in cache:
                        stack.append((le["value"], False))
                    if le["type"] not in cache:
                        stack.append((le["type"], False))
                elif "proj" in rec:
                    st = rec["proj"]["struct"]
                    if st not in cache:
                        stack.append((st, False))
                elif "mdata" in rec:
                    inner = rec["mdata"]["expr"]
                    if inner not in cache:
                        stack.append((inner, False))
                elif any(k in rec for k in ("bvar", "sort", "const", "natVal", "strVal")):
                    pass
                else:
                    raise ValueError(f"Unknown expr record at id {eid}: {sorted(rec.keys())}")
            else:
                visiting.discard(eid)
                if "bvar" in rec:
                    h = _sha256_bytes(_len_prefixed(b"BV", [str(rec["bvar"]).encode("ascii")]))
                elif "sort" in rec:
                    h = _sha256_bytes(_len_prefixed(b"SO", [self.level_hash(rec["sort"])]))
                elif "const" in rec:
                    cobj = rec["const"]
                    nid = cobj["name"]
                    if nid not in self.c.names:
                        raise ValueError(f"Dangling const name id: {nid}")
                    us_digests = [self.level_hash(u) for u in cobj["us"]]
                    h = _sha256_bytes(_len_prefixed(b"CO", [self.name_digest(nid), *us_digests]))
                elif "app" in rec:
                    app = rec["app"]
                    h = _sha256_bytes(_len_prefixed(b"AP", [cache[app["fn"]], cache[app["arg"]]]))
                elif "lam" in rec:
                    lobj = rec["lam"]
                    bi = str(lobj.get("binderInfo", "default")).encode("ascii")
                    h = _sha256_bytes(_len_prefixed(b"LA", [bi, cache[lobj["type"]], cache[lobj["body"]]]))
                elif "forallE" in rec:
                    fobj = rec["forallE"]
                    bi = str(fobj.get("binderInfo", "default")).encode("ascii")
                    h = _sha256_bytes(_len_prefixed(b"FA", [bi, cache[fobj["type"]], cache[fobj["body"]]]))
                elif "letE" in rec:
                    eobj = rec["letE"]
                    nondep = b"1" if eobj.get("nondep") else b"0"
                    h = _sha256_bytes(
                        _len_prefixed(
                            b"LE",
                            [nondep, cache[eobj["type"]], cache[eobj["value"]], cache[eobj["body"]]],
                        )
                    )
                elif "proj" in rec:
                    pobj = rec["proj"]
                    tnid = pobj["typeName"]
                    if tnid not in self.c.names:
                        raise ValueError(f"Dangling proj typeName id: {tnid}")
                    h = _sha256_bytes(
                        _len_prefixed(
                            b"PR",
                            [
                                self.name_digest(tnid),
                                str(pobj["idx"]).encode("ascii"),
                                cache[pobj["struct"]],
                            ],
                        )
                    )
                elif "mdata" in rec:
                    h = cache[rec["mdata"]["expr"]]
                elif "natVal" in rec:
                    h = _sha256_bytes(_len_prefixed(b"NV", [str(rec["natVal"]).encode("ascii")]))
                elif "strVal" in rec:
                    h = _sha256_bytes(_len_prefixed(b"SV", [str(rec["strVal"]).encode("utf-8")]))
                else:
                    raise ValueError(f"Unknown expr record at id {eid}")
                cache[eid] = h
        return cache[root_eid]

    def collect_expr_consts(self, root_eid: int, seen_exprs: set[int]) -> set[str]:
        """Collect all constant names reachable from `root_eid`, skipping `seen_exprs` (O(|V|))."""
        found: set[str] = set()
        if root_eid in seen_exprs:
            return found
        stack: list[int] = [root_eid]
        exprs = self.c.exprs
        names = self.c.names
        while stack:
            eid = stack.pop()
            if eid in seen_exprs:
                continue
            seen_exprs.add(eid)
            if eid not in exprs:
                raise ValueError(f"Dangling expr id: {eid}")
            rec = exprs[eid]
            if "const" in rec:
                nid = rec["const"]["name"]
                if nid not in names:
                    raise ValueError(f"Dangling const name id: {nid}")
                found.add(names[nid])
            elif "app" in rec:
                app = rec["app"]
                stack.append(app["fn"])
                stack.append(app["arg"])
            elif "lam" in rec:
                lam = rec["lam"]
                stack.append(lam["type"])
                stack.append(lam["body"])
            elif "forallE" in rec:
                fe = rec["forallE"]
                stack.append(fe["type"])
                stack.append(fe["body"])
            elif "letE" in rec:
                le = rec["letE"]
                stack.append(le["type"])
                stack.append(le["value"])
                stack.append(le["body"])
            elif "proj" in rec:
                pobj = rec["proj"]
                tnid = pobj["typeName"]
                if tnid not in names:
                    raise ValueError(f"Dangling proj typeName id: {tnid}")
                found.add(names[tnid])
                stack.append(pobj["struct"])
            elif "mdata" in rec:
                stack.append(rec["mdata"]["expr"])
            elif any(k in rec for k in ("bvar", "sort", "natVal", "strVal")):
                pass
            else:
                raise ValueError(f"Unknown expr record at id {eid}: {sorted(rec.keys())}")
        return found

    def level_params_bytes(self, lps: Sequence[int]) -> bytes:
        return _len_prefixed(b"LPS", [self.name_digest(lp) for lp in lps])

    def hash_inductive_block(
        self, block: dict[str, Any], seen_exprs: set[int]
    ) -> tuple[bytes, set[str], list[str]]:
        """Hash an entire mutual inductive block including types, ctors, and recursor rules."""
        refs: set[str] = set()
        member_names: list[str] = []
        type_parts: list[bytes] = []
        for t in sorted(block.get("types") or [], key=lambda x: self.c.names[x["name"]]):
            tname = self.c.names[t["name"]]
            member_names.append(tname)
            refs.update(self.collect_expr_consts(t["type"], seen_exprs))
            type_parts.append(
                _len_prefixed(
                    b"IT",
                    [
                        self.name_digest(t["name"]),
                        self.level_params_bytes(t.get("levelParams") or []),
                        self.expr_hash(t["type"]),
                        str(t.get("numParams", 0)).encode("ascii"),
                        str(t.get("numIndices", 0)).encode("ascii"),
                        b"1" if t.get("isUnsafe") else b"0",
                        b"1" if t.get("isRec") else b"0",
                        b"1" if t.get("isReflexive") else b"0",
                        _len_prefixed(
                            b"CT", [self.name_digest(c) for c in (t.get("ctors") or [])]
                        ),
                    ],
                )
            )
        ctor_parts: list[bytes] = []
        for c in sorted(block.get("ctors") or [], key=lambda x: self.c.names[x["name"]]):
            cname = self.c.names[c["name"]]
            member_names.append(cname)
            refs.update(self.collect_expr_consts(c["type"], seen_exprs))
            ctor_parts.append(
                _len_prefixed(
                    b"IC",
                    [
                        self.name_digest(c["name"]),
                        self.name_digest(c["induct"]),
                        self.level_params_bytes(c.get("levelParams") or []),
                        self.expr_hash(c["type"]),
                        str(c.get("cidx", 0)).encode("ascii"),
                        str(c.get("numParams", 0)).encode("ascii"),
                        str(c.get("numFields", 0)).encode("ascii"),
                        b"1" if c.get("isUnsafe") else b"0",
                    ],
                )
            )
        rec_parts: list[bytes] = []
        for r in sorted(block.get("recs") or [], key=lambda x: self.c.names[x["name"]]):
            rname = self.c.names[r["name"]]
            member_names.append(rname)
            refs.update(self.collect_expr_consts(r["type"], seen_exprs))
            rule_parts: list[bytes] = []
            for rule in sorted(r.get("rules") or [], key=lambda x: self.c.names[x["ctor"]]):
                refs.update(self.collect_expr_consts(rule["rhs"], seen_exprs))
                rule_parts.append(
                    _len_prefixed(
                        b"RR",
                        [
                            self.name_digest(rule["ctor"]),
                            str(rule.get("nfields", 0)).encode("ascii"),
                            self.expr_hash(rule["rhs"]),
                        ],
                    )
                )
            rec_parts.append(
                _len_prefixed(
                    b"IR",
                    [
                        self.name_digest(r["name"]),
                        self.level_params_bytes(r.get("levelParams") or []),
                        self.expr_hash(r["type"]),
                        str(r.get("numParams", 0)).encode("ascii"),
                        str(r.get("numIndices", 0)).encode("ascii"),
                        str(r.get("numMotives", 0)).encode("ascii"),
                        str(r.get("numMinors", 0)).encode("ascii"),
                        b"1" if r.get("k") else b"0",
                        b"1" if r.get("isUnsafe") else b"0",
                        _len_prefixed(b"RS", rule_parts),
                    ],
                )
            )
        digest = _sha256_bytes(
            _len_prefixed(
                b"IND",
                [
                    _len_prefixed(b"TS", type_parts),
                    _len_prefixed(b"CS", ctor_parts),
                    _len_prefixed(b"RECS", rec_parts),
                ],
            )
        )
        return digest, refs, sorted(set(member_names))


def _canonical_hints(hints: Any) -> bytes:
    return json.dumps(hints, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _audit_block_safety(
    closure: NdjsonClosure, block: dict[str, Any], unsafe_out: set[str]
) -> None:
    for group in ("types", "ctors", "recs"):
        for item in block.get(group) or []:
            if item.get("isUnsafe"):
                unsafe_out.add(closure.names[item["name"]])


def _name_matches_str_path(closure: NdjsonClosure, nid: int, expected: tuple[str, ...]) -> bool:
    segs = closure.name_segments.get(nid)
    if segs is None or len(segs) != len(expected):
        return False
    return all(kind == "str" and val == exp for (kind, val), exp in zip(segs, expected))


def _unwrap_mdata(closure: NdjsonClosure, eid: int) -> int:
    seen: set[int] = set()
    while eid in closure.exprs and "mdata" in closure.exprs[eid]:
        if eid in seen:
            break
        seen.add(eid)
        eid = closure.exprs[eid]["mdata"]["expr"]
    return eid


def _is_level_zero(closure: NdjsonClosure, lid: int) -> bool:
    return lid == 0 or bool(closure.levels.get(lid, {}).get("zero"))


def _is_level_one(closure: NdjsonClosure, lid: int) -> bool:
    rec = closure.levels.get(lid, {})
    return "succ" in rec and _is_level_zero(closure, rec["succ"])


def _is_level_param_name(closure: NdjsonClosure, lid: int, expected_name_id: int) -> bool:
    rec = closure.levels.get(lid, {})
    if "param" not in rec:
        return False
    return closure.name_segments.get(rec["param"]) == closure.name_segments.get(expected_name_id)


def _is_sort_zero(closure: NdjsonClosure, eid: int) -> bool:
    rec = closure.exprs.get(_unwrap_mdata(closure, eid), {})
    return "sort" in rec and _is_level_zero(closure, rec["sort"])


def _is_sort_param(closure: NdjsonClosure, eid: int, param_nid: int) -> bool:
    rec = closure.exprs.get(_unwrap_mdata(closure, eid), {})
    return "sort" in rec and _is_level_param_name(closure, rec["sort"], param_nid)


def _is_bvar(closure: NdjsonClosure, eid: int, idx: int) -> bool:
    rec = closure.exprs.get(_unwrap_mdata(closure, eid), {})
    return "bvar" in rec and rec["bvar"] == idx


def _as_pi(closure: NdjsonClosure, eid: int) -> tuple[int, int] | None:
    rec = closure.exprs.get(_unwrap_mdata(closure, eid), {})
    fe = rec.get("forallE")
    if fe is None:
        return None
    return fe["type"], fe["body"]


def _as_app(closure: NdjsonClosure, eid: int) -> tuple[int, int] | None:
    rec = closure.exprs.get(_unwrap_mdata(closure, eid), {})
    ap = rec.get("app")
    if ap is None:
        return None
    return ap["fn"], ap["arg"]


def _as_const_apps(closure: NdjsonClosure, eid: int) -> tuple[int, list[int], list[int]] | None:
    args: list[int] = []
    cur = _unwrap_mdata(closure, eid)
    while True:
        ap = _as_app(closure, cur)
        if ap is None:
            break
        cur, arg = ap
        args.append(arg)
    args.reverse()
    rec = closure.exprs.get(_unwrap_mdata(closure, cur), {})
    cobj = rec.get("const")
    if cobj is None:
        return None
    return cobj["name"], list(cobj.get("us") or []), args


def _is_rel_type(closure: NdjsonClosure, eid: int, left_var: int, right_var: int) -> bool:
    p1 = _as_pi(closure, eid)
    if p1 is None:
        return False
    p2 = _as_pi(closure, p1[1])
    if p2 is None:
        return False
    return _is_bvar(closure, p1[0], left_var) and _is_bvar(closure, p2[0], right_var) and _is_sort_zero(closure, p2[1])


def _is_const_eq_app(closure: NdjsonClosure, eid: int, lvl_ok: Any) -> tuple[int, int, int] | None:
    ca = _as_const_apps(closure, eid)
    if ca is None:
        return None
    nid, us, args = ca
    if not _name_matches_str_path(closure, nid, ("Eq",)) or len(us) != 1 or len(args) != 3:
        return None
    if not lvl_ok(us[0]):
        return None
    return args[0], args[1], args[2]


def _is_const_iff_app(closure: NdjsonClosure, eid: int) -> tuple[int, int] | None:
    ca = _as_const_apps(closure, eid)
    if ca is None:
        return None
    nid, us, args = ca
    if not _name_matches_str_path(closure, nid, ("Iff",)) or len(us) != 0 or len(args) != 2:
        return None
    return args[0], args[1]


def _is_const_nonempty_app(closure: NdjsonClosure, eid: int, u_nid: int) -> int | None:
    ca = _as_const_apps(closure, eid)
    if ca is None:
        return None
    nid, us, args = ca
    if not _name_matches_str_path(closure, nid, ("Nonempty",)) or len(us) != 1 or len(args) != 1:
        return None
    if not _is_level_param_name(closure, us[0], u_nid):
        return None
    return args[0]


def _is_const_quot_app(closure: NdjsonClosure, eid: int, u_nid: int) -> tuple[int, int] | None:
    ca = _as_const_apps(closure, eid)
    if ca is None:
        return None
    nid, us, args = ca
    if not _name_matches_str_path(closure, nid, ("Quot",)) or len(us) != 1 or len(args) != 2:
        return None
    if not _is_level_param_name(closure, us[0], u_nid):
        return None
    return args[0], args[1]


def _is_const_quot_mk_app(closure: NdjsonClosure, eid: int, u_nid: int) -> tuple[int, int, int] | None:
    ca = _as_const_apps(closure, eid)
    if ca is None:
        return None
    nid, us, args = ca
    if not _name_matches_str_path(closure, nid, ("Quot", "mk")) or len(us) != 1 or len(args) != 3:
        return None
    if not _is_level_param_name(closure, us[0], u_nid):
        return None
    return args[0], args[1], args[2]


def _verify_canonical_eq_inductive(closure: NdjsonClosure) -> bool:
    entry = closure.decls.get("Eq")
    if entry is None or entry[0] != "inductive":
        return False
    ind = entry[1]
    if not _name_matches_str_path(closure, ind["name"], ("Eq",)) or ind.get("isUnsafe"):
        return False
    ups = ind.get("levelParams") or []
    if len(ups) != 1:
        return False
    u = ups[0]
    p0 = _as_pi(closure, ind["type"])
    if p0 is None or not _is_sort_param(closure, p0[0], u) or not _is_rel_type(closure, p0[1], 0, 1):
        return False
    block = closure.inductive_blocks.get("Eq") or {}
    ctors = [c for c in (block.get("ctors") or []) if c.get("induct") == ind["name"]]
    if len(ctors) != 1:
        return False
    c = ctors[0]
    if (
        not _name_matches_str_path(closure, c["name"], ("Eq", "refl"))
        or c.get("numParams") != 2
        or c.get("numFields") != 0
        or c.get("isUnsafe")
    ):
        return False
    c_ups = c.get("levelParams") or []
    if len(c_ups) != 1:
        return False
    cu = c_ups[0]
    cp0 = _as_pi(closure, c["type"])
    if cp0 is None:
        return False
    cp1 = _as_pi(closure, cp0[1])
    if cp1 is None or not _is_sort_param(closure, cp0[0], cu) or not _is_bvar(closure, cp1[0], 0):
        return False
    eq_app = _is_const_eq_app(closure, cp1[1], lambda l: _is_level_param_name(closure, l, cu))
    if eq_app is None:
        return False
    return _is_bvar(closure, eq_app[0], 1) and _is_bvar(closure, eq_app[1], 0) and _is_bvar(closure, eq_app[2], 0)


def _verify_canonical_iff_inductive(closure: NdjsonClosure) -> bool:
    entry = closure.decls.get("Iff")
    if entry is None or entry[0] != "inductive":
        return False
    ind = entry[1]
    if not _name_matches_str_path(closure, ind["name"], ("Iff",)) or ind.get("isUnsafe"):
        return False
    if ind.get("levelParams"):
        return False
    p0 = _as_pi(closure, ind["type"])
    if p0 is None:
        return False
    p1 = _as_pi(closure, p0[1])
    if p1 is None or not _is_sort_zero(closure, p0[0]) or not _is_sort_zero(closure, p1[0]) or not _is_sort_zero(closure, p1[1]):
        return False
    block = closure.inductive_blocks.get("Iff") or {}
    ctors = [c for c in (block.get("ctors") or []) if c.get("induct") == ind["name"]]
    if len(ctors) != 1:
        return False
    c = ctors[0]
    if (
        not _name_matches_str_path(closure, c["name"], ("Iff", "intro"))
        or c.get("numParams") != 2
        or c.get("numFields") != 2
        or c.get("levelParams")
        or c.get("isUnsafe")
    ):
        return False
    cp0 = _as_pi(closure, c["type"])
    if cp0 is None:
        return False
    cp1 = _as_pi(closure, cp0[1])
    if cp1 is None:
        return False
    cp2 = _as_pi(closure, cp1[1])
    if cp2 is None:
        return False
    cp3 = _as_pi(closure, cp2[1])
    if cp3 is None or not _is_sort_zero(closure, cp0[0]) or not _is_sort_zero(closure, cp1[0]):
        return False
    mp = _as_pi(closure, cp2[0])
    mpr = _as_pi(closure, cp3[0])
    if mp is None or mpr is None:
        return False
    if not (_is_bvar(closure, mp[0], 1) and _is_bvar(closure, mp[1], 1) and _is_bvar(closure, mpr[0], 1) and _is_bvar(closure, mpr[1], 3)):
        return False
    iff_app = _is_const_iff_app(closure, cp3[1])
    if iff_app is None:
        return False
    return _is_bvar(closure, iff_app[0], 3) and _is_bvar(closure, iff_app[1], 2)


def _verify_canonical_nonempty_inductive(closure: NdjsonClosure) -> bool:
    entry = closure.decls.get("Nonempty")
    if entry is None or entry[0] != "inductive":
        return False
    ind = entry[1]
    if not _name_matches_str_path(closure, ind["name"], ("Nonempty",)) or ind.get("isUnsafe"):
        return False
    ups = ind.get("levelParams") or []
    if len(ups) != 1:
        return False
    u = ups[0]
    p0 = _as_pi(closure, ind["type"])
    if p0 is None or not _is_sort_param(closure, p0[0], u) or not _is_sort_zero(closure, p0[1]):
        return False
    block = closure.inductive_blocks.get("Nonempty") or {}
    ctors = [c for c in (block.get("ctors") or []) if c.get("induct") == ind["name"]]
    if len(ctors) != 1:
        return False
    c = ctors[0]
    if (
        not _name_matches_str_path(closure, c["name"], ("Nonempty", "intro"))
        or c.get("numParams") != 1
        or c.get("numFields") != 1
        or c.get("isUnsafe")
    ):
        return False
    c_ups = c.get("levelParams") or []
    if len(c_ups) != 1:
        return False
    cu = c_ups[0]
    cp0 = _as_pi(closure, c["type"])
    if cp0 is None:
        return False
    cp1 = _as_pi(closure, cp0[1])
    if cp1 is None or not _is_sort_param(closure, cp0[0], cu) or not _is_bvar(closure, cp1[0], 0):
        return False
    ne_arg = _is_const_nonempty_app(closure, cp1[1], cu)
    return ne_arg is not None and _is_bvar(closure, ne_arg, 1)


def _verify_canonical_quot_decls(closure: NdjsonClosure) -> bool:
    q_entry = closure.decls.get("Quot")
    if q_entry is None or q_entry[0] != "quot":
        return False
    q = q_entry[1]
    if not _name_matches_str_path(closure, q["name"], ("Quot",)):
        return False
    q_ups = q.get("levelParams") or []
    if len(q_ups) != 1:
        return False
    qu = q_ups[0]
    qp0 = _as_pi(closure, q["type"])
    if qp0 is None:
        return False
    qp1 = _as_pi(closure, qp0[1])
    if qp1 is None or not _is_sort_param(closure, qp0[0], qu) or not _is_rel_type(closure, qp1[0], 0, 1) or not _is_sort_param(closure, qp1[1], qu):
        return False

    mk_entry = closure.decls.get("Quot.mk")
    if mk_entry is None or mk_entry[0] != "quot":
        return False
    mk = mk_entry[1]
    if not _name_matches_str_path(closure, mk["name"], ("Quot", "mk")):
        return False
    mk_ups = mk.get("levelParams") or []
    if len(mk_ups) != 1:
        return False
    mu = mk_ups[0]
    mp0 = _as_pi(closure, mk["type"])
    if mp0 is None:
        return False
    mp1 = _as_pi(closure, mp0[1])
    if mp1 is None:
        return False
    mp2 = _as_pi(closure, mp1[1])
    if mp2 is None or not _is_sort_param(closure, mp0[0], mu) or not _is_rel_type(closure, mp1[0], 0, 1) or not _is_bvar(closure, mp2[0], 1):
        return False
    qapp = _is_const_quot_app(closure, mp2[1], mu)
    return qapp is not None and _is_bvar(closure, qapp[0], 2) and _is_bvar(closure, qapp[1], 1)


def is_canonical_standard_axiom(closure: NdjsonClosure, ax_payload: dict[str, Any]) -> bool:
    """Verify an axiom matches both structural Name segments AND canonical Lean 4 kernel type."""
    if ax_payload.get("isUnsafe"):
        return False
    nid = ax_payload["name"]
    ty = ax_payload["type"]
    ups = ax_payload.get("levelParams") or []

    if _name_matches_str_path(closure, nid, ("propext",)):
        if ups:
            return False
        p0 = _as_pi(closure, ty)
        if p0 is None:
            return False
        p1 = _as_pi(closure, p0[1])
        if p1 is None:
            return False
        p2 = _as_pi(closure, p1[1])
        if p2 is None or not _is_sort_zero(closure, p0[0]) or not _is_sort_zero(closure, p1[0]):
            return False
        iff_app = _is_const_iff_app(closure, p2[0])
        if iff_app is None or not _is_bvar(closure, iff_app[0], 1) or not _is_bvar(closure, iff_app[1], 0):
            return False
        eq_app = _is_const_eq_app(closure, p2[1], lambda l: _is_level_one(closure, l))
        if eq_app is None:
            return False
        if not (_is_sort_zero(closure, eq_app[0]) and _is_bvar(closure, eq_app[1], 2) and _is_bvar(closure, eq_app[2], 1)):
            return False
        return _verify_canonical_iff_inductive(closure) and _verify_canonical_eq_inductive(closure)

    if _name_matches_str_path(closure, nid, ("Classical", "choice")):
        if len(ups) != 1:
            return False
        u = ups[0]
        p0 = _as_pi(closure, ty)
        if p0 is None:
            return False
        p1 = _as_pi(closure, p0[1])
        if p1 is None or not _is_sort_param(closure, p0[0], u) or not _is_bvar(closure, p1[1], 1):
            return False
        ne_arg = _is_const_nonempty_app(closure, p1[0], u)
        if ne_arg is None or not _is_bvar(closure, ne_arg, 0):
            return False
        return _verify_canonical_nonempty_inductive(closure)

    if _name_matches_str_path(closure, nid, ("Quot", "sound")):
        if len(ups) != 1:
            return False
        u = ups[0]
        p0 = _as_pi(closure, ty)
        if p0 is None:
            return False
        p1 = _as_pi(closure, p0[1])
        if p1 is None:
            return False
        p2 = _as_pi(closure, p1[1])
        if p2 is None:
            return False
        p3 = _as_pi(closure, p2[1])
        if p3 is None:
            return False
        p4 = _as_pi(closure, p3[1])
        if (
            p4 is None
            or not _is_sort_param(closure, p0[0], u)
            or not _is_rel_type(closure, p1[0], 0, 1)
            or not _is_bvar(closure, p2[0], 1)
            or not _is_bvar(closure, p3[0], 2)
        ):
            return False
        rab1 = _as_app(closure, p4[0])
        if rab1 is None:
            return False
        rab0 = _as_app(closure, rab1[0])
        if rab0 is None:
            return False
        if not (_is_bvar(closure, rab0[0], 2) and _is_bvar(closure, rab0[1], 1) and _is_bvar(closure, rab1[1], 0)):
            return False
        eq_app = _is_const_eq_app(closure, p4[1], lambda l: _is_level_param_name(closure, l, u))
        if eq_app is None:
            return False
        qapp = _is_const_quot_app(closure, eq_app[0], u)
        lapp = _is_const_quot_mk_app(closure, eq_app[1], u)
        rapp = _is_const_quot_mk_app(closure, eq_app[2], u)
        if qapp is None or lapp is None or rapp is None:
            return False
        if not (
            _is_bvar(closure, qapp[0], 4)
            and _is_bvar(closure, qapp[1], 3)
            and _is_bvar(closure, lapp[0], 4)
            and _is_bvar(closure, lapp[1], 3)
            and _is_bvar(closure, lapp[2], 2)
            and _is_bvar(closure, rapp[0], 4)
            and _is_bvar(closure, rapp[1], 3)
            and _is_bvar(closure, rapp[2], 1)
        ):
            return False
        return _verify_canonical_eq_inductive(closure) and _verify_canonical_quot_decls(closure)

    return False


def _resolve_tier_policy(
    *,
    tier: str,
    allowed_axioms: frozenset[str] | None,
    allowed_opaques: frozenset[str] | None,
    max_quots: int | None,
    max_opaques: int | None,
    require_target_is_proof: bool | None,
) -> tuple[frozenset[str], frozenset[str], int | None, int | None, bool]:
    """Resolve fail-closed policy parameters for a verification tier."""
    if tier not in SUPPORTED_TIERS:
        raise ValueError(
            f"Unsupported tier {tier!r} (supported={sorted(SUPPORTED_TIERS)})"
        )
    if tier == "zero_axiom":
        if allowed_axioms:
            raise ValueError("tier='zero_axiom' forbids non-empty allowed_axioms")
        if allowed_opaques:
            raise ValueError("tier='zero_axiom' forbids non-empty allowed_opaques")
        if max_quots is not None and max_quots != 0:
            raise ValueError("tier='zero_axiom' requires max_quots == 0")
        if max_opaques is not None and max_opaques != 0:
            raise ValueError("tier='zero_axiom' requires max_opaques == 0")
        if require_target_is_proof is False:
            raise ValueError("tier='zero_axiom' requires require_target_is_proof == True")
        return frozenset(), frozenset(), 0, 0, True
    return (
        DEFAULT_ALLOWED_AXIOMS if allowed_axioms is None else frozenset(allowed_axioms),
        DEFAULT_ALLOWED_OPAQUES if allowed_opaques is None else frozenset(allowed_opaques),
        max_quots,
        max_opaques,
        bool(require_target_is_proof) if require_target_is_proof is not None else False,
    )


def _audit_ndjson_policy(
    *,
    axioms_used: Sequence[str],
    non_canonical_standard_axioms: Sequence[str] = (),
    unsafe_decls: Sequence[str],
    partial_decls: Sequence[str],
    opaques_used: Sequence[str],
    quots_used: Sequence[str] = (),
    target_kind: str = "thm",
    type_cone_names: Sequence[str],
    allowed_axioms: frozenset[str],
    allowed_opaques: frozenset[str],
    max_quots: int | None = None,
    max_opaques: int | None = None,
    require_target_is_proof: bool = False,
    origin_project_roots: Sequence[str],
    allowed_statement_prefixes: Sequence[str],
    foundation_constants: frozenset[str],
    forbidden_statement_prefixes: Sequence[str],
) -> list[str]:
    """Fail-closed policy check over extracted kernel proof-trust and origin facts."""
    violations: list[str] = []

    if require_target_is_proof and target_kind != "thm":
        violations.append(f"target_not_proof: kind={target_kind!r} (expected 'thm')")

    bad_axioms = sorted(a for a in axioms_used if a not in allowed_axioms)
    if bad_axioms:
        violations.append(f"unauthorized_axioms: {bad_axioms}")

    if non_canonical_standard_axioms:
        violations.append(
            f"non_canonical_standard_axioms: {sorted(non_canonical_standard_axioms)}"
        )

    if unsafe_decls:
        violations.append(f"unsafe_declarations_reached: {sorted(unsafe_decls)}")

    if partial_decls:
        violations.append(f"partial_definitions_reached: {sorted(partial_decls)}")

    bad_opaques = sorted(o for o in opaques_used if o not in allowed_opaques)
    if bad_opaques:
        violations.append(f"unauthorized_opaque_declarations: {bad_opaques}")

    if max_quots is not None and len(quots_used) > max_quots:
        violations.append(f"quot_declarations_reached: {sorted(quots_used)}")

    if max_opaques is not None and len(opaques_used) > max_opaques:
        violations.append(
            f"opaque_count_exceeds_limit: {sorted(opaques_used)} (max_opaques={max_opaques})"
        )

    if forbidden_statement_prefixes:
        bad_forb = sorted(
            n
            for n in type_cone_names
            if any(_name_matches_prefix(n, pref) for pref in forbidden_statement_prefixes)
        )
        if bad_forb:
            violations.append(
                f"statement_origin_forbidden_prefix: {bad_forb[:12]}"
                + (f" (+{len(bad_forb) - 12} more)" if len(bad_forb) > 12 else "")
            )

    if allowed_statement_prefixes:
        if origin_project_roots:
            # Project-scoped origin separation: every project-rooted constant in type_cone
            # MUST reside under an approved spec/contract prefix.
            candidates = [
                n
                for n in type_cone_names
                if any(_name_matches_prefix(n, root) for root in origin_project_roots)
            ]
        else:
            # Global strict mode: every constant outside foundation_constants must match.
            candidates = [n for n in type_cone_names if n not in foundation_constants]
        bad_orig = sorted(
            n
            for n in candidates
            if not any(_name_matches_prefix(n, pref) for pref in allowed_statement_prefixes)
        )
        if bad_orig:
            violations.append(
                f"statement_origin_outside_allowlist: {bad_orig[:12]}"
                + (f" (+{len(bad_orig) - 12} more)" if len(bad_orig) > 12 else "")
            )

    return violations


def compute_ndjson_kernel_pin(
    closure: NdjsonClosure,
    target_decl: str,
    *,
    tier: str = DEFAULT_TIER,
    allowed_axioms: frozenset[str] | None = None,
    allowed_opaques: frozenset[str] | None = None,
    max_quots: int | None = None,
    max_opaques: int | None = None,
    require_target_is_proof: bool | None = None,
    origin_project_roots: Sequence[str] = (),
    allowed_statement_prefixes: Sequence[str] = (),
    foundation_constants: frozenset[str] = frozenset(),
    forbidden_statement_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute a kernel-level Merkle-DAG statement & type-cone pin plus trust audit."""
    (
        eff_allowed_axioms,
        eff_allowed_opaques,
        eff_max_quots,
        eff_max_opaques,
        eff_require_target_is_proof,
    ) = _resolve_tier_policy(
        tier=tier,
        allowed_axioms=allowed_axioms,
        allowed_opaques=allowed_opaques,
        max_quots=max_quots,
        max_opaques=max_opaques,
        require_target_is_proof=require_target_is_proof,
    )
    if target_decl not in closure.decls:
        raise KeyError(f"Declaration {target_decl!r} not found in NDJSON closure")
    kind, target = closure.decls[target_decl]
    if kind not in ("thm", "def"):
        raise ValueError(
            f"Target {target_decl!r} has kind={kind!r}; expected 'thm' or 'def'"
        )

    hasher = _KernelHasher(closure)
    if kind == "def":
        target_val_hash = hasher.expr_hash(target["value"])
        stmt_digest = _sha256_bytes(
            _len_prefixed(
                b"DEF_STMT",
                [
                    hasher.name_digest(target["name"]),
                    hasher.level_params_bytes(target.get("levelParams") or []),
                    str(target.get("safety", "safe")).encode("ascii"),
                    _canonical_hints(target.get("hints")),
                    hasher.expr_hash(target["type"]),
                    target_val_hash,
                ],
            )
        )
    else:
        stmt_digest = _sha256_bytes(
            _len_prefixed(
                b"STMT",
                [
                    hasher.name_digest(target["name"]),
                    hasher.level_params_bytes(target.get("levelParams") or []),
                    hasher.expr_hash(target["type"]),
                ],
            )
        )
    kernel_statement_sha256 = stmt_digest.hex()

    # 1. Linear BFS across the target statement's transitive type/definition cone
    #    (excludes target.value for proof-irrelevant `thm`, includes target.value for `def`!)
    type_cone_entries: dict[str, tuple[str, str]] = {}
    type_cone_names: set[str] = set()
    seen_ind_blocks: set[int] = set()
    seen_type_exprs: set[int] = set()
    seed_consts = set(hasher.collect_expr_consts(target["type"], seen_type_exprs))
    if kind == "def":
        seed_consts |= hasher.collect_expr_consts(target["value"], seen_type_exprs)
    queue: list[str] = sorted(seed_consts)
    visited_type: set[str] = {target_decl}

    while queue:
        cname = queue.pop(0)
        if cname in visited_type:
            continue
        visited_type.add(cname)
        if cname not in closure.decls:
            raise ValueError(f"Dangling constant {cname!r} referenced in type cone of {target_decl!r}")
        type_cone_names.add(cname)
        ckind, cpayload = closure.decls[cname]

        if ckind in ("inductive", "ctor", "rec"):
            block = closure.inductive_blocks[cname]
            bid = id(block)
            if bid not in seen_ind_blocks:
                seen_ind_blocks.add(bid)
                bdigest, brefs, members = hasher.hash_inductive_block(block, seen_type_exprs)
                canonical_key = members[0]
                type_cone_entries[canonical_key] = ("inductive", bdigest.hex())
                for m in members:
                    type_cone_names.add(m)
                    visited_type.add(m)
                for r in sorted(brefs):
                    if r not in visited_type:
                        queue.append(r)
        elif ckind == "def":
            th = hasher.expr_hash(cpayload["type"])
            vh = hasher.expr_hash(cpayload["value"])
            ddigest = _sha256_bytes(
                _len_prefixed(
                    b"DEF",
                    [
                        hasher.name_digest(cpayload["name"]),
                        hasher.level_params_bytes(cpayload.get("levelParams") or []),
                        str(cpayload.get("safety", "safe")).encode("ascii"),
                        _canonical_hints(cpayload.get("hints")),
                        th,
                        vh,
                    ],
                )
            )
            type_cone_entries[cname] = ("def", ddigest.hex())
            refs = hasher.collect_expr_consts(cpayload["type"], seen_type_exprs)
            refs |= hasher.collect_expr_consts(cpayload["value"], seen_type_exprs)
            for r in sorted(refs):
                if r not in visited_type:
                    queue.append(r)
        elif ckind == "opaque":
            th = hasher.expr_hash(cpayload["type"])
            vh = hasher.expr_hash(cpayload["value"])
            odigest = _sha256_bytes(
                _len_prefixed(
                    b"OPQ",
                    [
                        hasher.name_digest(cpayload["name"]),
                        hasher.level_params_bytes(cpayload.get("levelParams") or []),
                        b"1" if cpayload.get("isUnsafe") else b"0",
                        th,
                        vh,
                    ],
                )
            )
            type_cone_entries[cname] = ("opaque", odigest.hex())
            refs = hasher.collect_expr_consts(cpayload["type"], seen_type_exprs)
            refs |= hasher.collect_expr_consts(cpayload["value"], seen_type_exprs)
            for r in sorted(refs):
                if r not in visited_type:
                    queue.append(r)
        elif ckind == "axiom":
            th = hasher.expr_hash(cpayload["type"])
            adigest = _sha256_bytes(
                _len_prefixed(
                    b"AX",
                    [
                        hasher.name_digest(cpayload["name"]),
                        hasher.level_params_bytes(cpayload.get("levelParams") or []),
                        b"1" if cpayload.get("isUnsafe") else b"0",
                        th,
                    ],
                )
            )
            type_cone_entries[cname] = ("axiom", adigest.hex())
            for r in sorted(hasher.collect_expr_consts(cpayload["type"], seen_type_exprs)):
                if r not in visited_type:
                    queue.append(r)
        elif ckind == "quot":
            th = hasher.expr_hash(cpayload["type"])
            qdigest = _sha256_bytes(
                _len_prefixed(
                    b"QT",
                    [
                        hasher.name_digest(cpayload["name"]),
                        hasher.level_params_bytes(cpayload.get("levelParams") or []),
                        str(cpayload.get("kind", "")).encode("ascii"),
                        th,
                    ],
                )
            )
            type_cone_entries[cname] = ("quot", qdigest.hex())
            for r in sorted(hasher.collect_expr_consts(cpayload["type"], seen_type_exprs)):
                if r not in visited_type:
                    queue.append(r)
        elif ckind == "thm":
            th = hasher.expr_hash(cpayload["type"])
            tdigest = _sha256_bytes(
                _len_prefixed(
                    b"THM_TYPE",
                    [
                        hasher.name_digest(cpayload["name"]),
                        hasher.level_params_bytes(cpayload.get("levelParams") or []),
                        th,
                    ],
                )
            )
            type_cone_entries[cname] = ("thm", tdigest.hex())
            for r in sorted(hasher.collect_expr_consts(cpayload["type"], seen_type_exprs)):
                if r not in visited_type:
                    queue.append(r)
        else:
            raise ValueError(f"Unsupported declaration kind {ckind!r} for {cname!r}")

    cone_hasher = hashlib.sha256()
    cone_hasher.update(f"TARGET\0{target_decl}\0{kernel_statement_sha256}\n".encode("utf-8"))
    cone_list: list[dict[str, str]] = []
    for cname in sorted(type_cone_entries.keys()):
        ckind, csha = type_cone_entries[cname]
        cone_hasher.update(f"NODE\0{ckind}\0{cname}\0{csha}\n".encode("utf-8"))
        cone_list.append({"name": cname, "kind": ckind, "sha256": csha})
    kernel_statement_and_type_cone_sha256 = cone_hasher.hexdigest()

    # 2. Linear full proof-trust BFS across BOTH target.type and target.value
    axioms_used: set[str] = set()
    non_canonical_standard_axioms: set[str] = set()
    unsafe_decls: set[str] = set()
    partial_decls: set[str] = set()
    opaques_used: set[str] = set()
    quots_used: set[str] = set()
    proof_visited: set[str] = set()
    seen_proof_exprs: set[int] = set()
    proof_queue: list[str] = [target_decl]

    while proof_queue:
        cname = proof_queue.pop(0)
        if cname in proof_visited:
            continue
        proof_visited.add(cname)
        if cname not in closure.decls:
            raise ValueError(f"Dangling constant {cname!r} referenced in proof closure of {target_decl!r}")
        ckind, cpayload = closure.decls[cname]

        if ckind == "axiom":
            axioms_used.add(cname)
            if cname in DEFAULT_ALLOWED_AXIOMS and not is_canonical_standard_axiom(closure, cpayload):
                non_canonical_standard_axioms.add(cname)
            if cpayload.get("isUnsafe"):
                unsafe_decls.add(cname)
            for r in hasher.collect_expr_consts(cpayload["type"], seen_proof_exprs):
                if r not in proof_visited:
                    proof_queue.append(r)
        elif ckind == "def":
            safety = cpayload.get("safety", "safe")
            if safety == "unsafe":
                unsafe_decls.add(cname)
            elif safety == "partial":
                partial_decls.add(cname)
            refs = hasher.collect_expr_consts(cpayload["type"], seen_proof_exprs)
            refs |= hasher.collect_expr_consts(cpayload["value"], seen_proof_exprs)
            for r in refs:
                if r not in proof_visited:
                    proof_queue.append(r)
        elif ckind == "thm":
            refs = hasher.collect_expr_consts(cpayload["type"], seen_proof_exprs)
            refs |= hasher.collect_expr_consts(cpayload["value"], seen_proof_exprs)
            for r in refs:
                if r not in proof_visited:
                    proof_queue.append(r)
        elif ckind == "opaque":
            opaques_used.add(cname)
            if cpayload.get("isUnsafe"):
                unsafe_decls.add(cname)
            refs = hasher.collect_expr_consts(cpayload["type"], seen_proof_exprs)
            refs |= hasher.collect_expr_consts(cpayload["value"], seen_proof_exprs)
            for r in refs:
                if r not in proof_visited:
                    proof_queue.append(r)
        elif ckind == "quot":
            quots_used.add(cname)
            for r in hasher.collect_expr_consts(cpayload["type"], seen_proof_exprs):
                if r not in proof_visited:
                    proof_queue.append(r)
        elif ckind in ("inductive", "ctor", "rec"):
            block = closure.inductive_blocks[cname]
            _audit_block_safety(closure, block, unsafe_decls)
            for grp in ("types", "ctors", "recs"):
                for item in block.get(grp) or []:
                    proof_visited.add(closure.names[item["name"]])
                    for r in hasher.collect_expr_consts(item["type"], seen_proof_exprs):
                        if r not in proof_visited:
                            proof_queue.append(r)
            for rec in block.get("recs") or []:
                for rule in rec.get("rules") or []:
                    for r in hasher.collect_expr_consts(rule["rhs"], seen_proof_exprs):
                        if r not in proof_visited:
                            proof_queue.append(r)

    sorted_axioms = sorted(axioms_used)
    sorted_non_canonical = sorted(non_canonical_standard_axioms)
    sorted_unsafe = sorted(unsafe_decls)
    sorted_partial = sorted(partial_decls)
    sorted_opaques = sorted(opaques_used)
    sorted_quots = sorted(quots_used)

    violations = _audit_ndjson_policy(
        axioms_used=sorted_axioms,
        non_canonical_standard_axioms=sorted_non_canonical,
        unsafe_decls=sorted_unsafe,
        partial_decls=sorted_partial,
        opaques_used=sorted_opaques,
        quots_used=sorted_quots,
        target_kind=kind,
        type_cone_names=sorted(type_cone_names),
        allowed_axioms=eff_allowed_axioms,
        allowed_opaques=eff_allowed_opaques,
        max_quots=eff_max_quots,
        max_opaques=eff_max_opaques,
        require_target_is_proof=eff_require_target_is_proof,
        origin_project_roots=origin_project_roots,
        allowed_statement_prefixes=allowed_statement_prefixes,
        foundation_constants=foundation_constants,
        forbidden_statement_prefixes=forbidden_statement_prefixes,
    )

    return {
        "schema": SCHEMA_VERSION,
        "decl": target_decl,
        "kind": kind,
        "tier": tier,
        "target_is_proof": kind == "thm",
        "export_format_version": (closure.meta.get("format") or {}).get("version"),
        "lean_version": (closure.meta.get("lean") or {}).get("version"),
        "kernel_statement_sha256": kernel_statement_sha256,
        "kernel_statement_and_type_cone_sha256": kernel_statement_and_type_cone_sha256,
        "type_cone_size": len(cone_list),
        "proof_closure_size": len(proof_visited),
        "axioms_used": sorted_axioms,
        "non_canonical_standard_axioms": sorted_non_canonical,
        "quots_used": sorted_quots,
        "unsafe_decls": sorted_unsafe,
        "partial_decls": sorted_partial,
        "opaques_used": sorted_opaques,
        "policy": {
            "tier": tier,
            "allowed_axioms": sorted(eff_allowed_axioms),
            "allowed_opaques": sorted(eff_allowed_opaques),
            "max_quots": eff_max_quots,
            "max_opaques": eff_max_opaques,
            "require_target_is_proof": eff_require_target_is_proof,
            "origin_project_roots": list(origin_project_roots),
            "allowed_statement_prefixes": list(allowed_statement_prefixes),
            "foundation_constants": sorted(foundation_constants),
            "forbidden_statement_prefixes": list(forbidden_statement_prefixes),
        },
        "policy_ok": len(violations) == 0,
        "policy_violations": violations,
        "type_cone": cone_list,
    }


def audit_closure(
    closure: NdjsonClosure | Path | str | Iterable[str],
    target_decl: str,
    *,
    tier: str = DEFAULT_TIER,
    allowed_axioms: frozenset[str] | None = None,
    allowed_opaques: frozenset[str] | None = None,
    max_quots: int | None = None,
    max_opaques: int | None = None,
    require_target_is_proof: bool | None = None,
    origin_project_roots: Sequence[str] = (),
    allowed_statement_prefixes: Sequence[str] = (),
    foundation_constants: frozenset[str] = frozenset(),
    forbidden_statement_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit an NDJSON closure (parsed object, path, or line stream) under a verification tier."""
    if isinstance(closure, NdjsonClosure):
        parsed = closure
    elif isinstance(closure, (Path, str)):
        parsed = parse_ndjson_file(Path(closure))
    else:
        parsed = parse_ndjson_lines(closure)
    return compute_ndjson_kernel_pin(
        parsed,
        target_decl,
        tier=tier,
        allowed_axioms=allowed_axioms,
        allowed_opaques=allowed_opaques,
        max_quots=max_quots,
        max_opaques=max_opaques,
        require_target_is_proof=require_target_is_proof,
        origin_project_roots=origin_project_roots,
        allowed_statement_prefixes=allowed_statement_prefixes,
        foundation_constants=foundation_constants,
        forbidden_statement_prefixes=forbidden_statement_prefixes,
    )


def verify_ndjson_kernel_pin(
    closure: NdjsonClosure,
    pin: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify a live NDJSON closure against a saved `physproof-ndjson-pin/v1` pin.

    Fails closed on any statement hash drift, transitive type-cone drift,
    or proof-trust / statement-origin policy violation.
    """
    if pin.get("schema") != SCHEMA_VERSION:
        return False, [f"unsupported_pin_schema: {pin.get('schema')!r}"]

    policy = pin.get("policy") or {}
    tier = policy.get("tier", DEFAULT_TIER)
    try:
        fresh = compute_ndjson_kernel_pin(
            closure,
            pin["decl"],
            tier=tier,
            allowed_axioms=(
                frozenset(policy["allowed_axioms"])
                if "allowed_axioms" in policy
                else None
            ),
            allowed_opaques=(
                frozenset(policy["allowed_opaques"])
                if "allowed_opaques" in policy
                else None
            ),
            max_quots=policy.get("max_quots"),
            max_opaques=policy.get("max_opaques"),
            require_target_is_proof=policy.get("require_target_is_proof"),
            origin_project_roots=tuple(policy.get("origin_project_roots", ())),
            allowed_statement_prefixes=tuple(policy.get("allowed_statement_prefixes", ())),
            foundation_constants=frozenset(policy.get("foundation_constants", ())),
            forbidden_statement_prefixes=tuple(policy.get("forbidden_statement_prefixes", ())),
        )
    except Exception as exc:
        return False, [f"ndjson_pin_recompute_failed: {exc}"]

    errors: list[str] = []
    if fresh["kernel_statement_sha256"] != pin.get("kernel_statement_sha256"):
        errors.append(
            f"kernel_statement_sha256 mismatch for {pin['decl']} "
            f"(pinned={pin.get('kernel_statement_sha256')}, actual={fresh['kernel_statement_sha256']})"
        )
    if fresh["kernel_statement_and_type_cone_sha256"] != pin.get(
        "kernel_statement_and_type_cone_sha256"
    ):
        old_map = {e["name"]: e["sha256"] for e in pin.get("type_cone", [])}
        new_map = {e["name"]: e["sha256"] for e in fresh.get("type_cone", [])}
        mutated = sorted(n for n, sh in new_map.items() if old_map.get(n) != sh)
        removed = sorted(n for n in old_map if n not in new_map)
        errors.append(
            f"kernel_statement_and_type_cone_sha256 mismatch for {pin['decl']} "
            f"(mutated={mutated[:10]}, removed={removed[:10]})"
        )
    if not fresh["policy_ok"]:
        errors.extend(fresh["policy_violations"])
    return len(errors) == 0, errors


def _compute_challenge_type_cone_pin(
    closure: NdjsonClosure, target_decl: str
) -> dict[str, Any]:
    """Compute statement & transitive type-cone hashes for a challenge `axiom` or `thm`."""
    if target_decl not in closure.decls:
        raise KeyError(f"Challenge declaration {target_decl!r} not found in NDJSON closure")
    kind, target = closure.decls[target_decl]
    if kind not in ("thm", "axiom"):
        raise ValueError(
            f"Challenge target {target_decl!r} has kind={kind!r}; expected 'thm' or 'axiom'"
        )
    if kind == "thm":
        pin = compute_ndjson_kernel_pin(closure, target_decl, allowed_axioms=frozenset())
        return {
            "decl": target_decl,
            "kind": kind,
            "kernel_statement_sha256": pin["kernel_statement_sha256"],
            "kernel_statement_and_type_cone_sha256": pin["kernel_statement_and_type_cone_sha256"],
            "type_cone_size": pin["type_cone_size"],
            "type_cone": pin["type_cone"],
        }
    # Synthesize a temporary closure view treating the challenge `axiom` as a `thm` stub so
    # the exact same STMT + type_cone Merkle-DAG hash is computed without duplicating logic.
    synth_decls = dict(closure.decls)
    synth_decls[target_decl] = (
        "thm",
        {
            "name": target["name"],
            "levelParams": target.get("levelParams") or [],
            "type": target["type"],
            "value": target["type"],
        },
    )
    synth_closure = NdjsonClosure(
        meta=closure.meta,
        names=closure.names,
        name_segments=closure.name_segments,
        name_tokens=closure.name_tokens,
        levels=closure.levels,
        exprs=closure.exprs,
        decls=synth_decls,
        inductive_blocks=closure.inductive_blocks,
    )
    pin = compute_ndjson_kernel_pin(synth_closure, target_decl, allowed_axioms=frozenset())
    return {
        "decl": target_decl,
        "kind": "axiom",
        "kernel_statement_sha256": pin["kernel_statement_sha256"],
        "kernel_statement_and_type_cone_sha256": pin["kernel_statement_and_type_cone_sha256"],
        "type_cone_size": pin["type_cone_size"],
        "type_cone": pin["type_cone"],
    }


def compare_challenge_closures(
    challenge_closure: NdjsonClosure,
    solution_closure: NdjsonClosure,
    target_decl: str,
    *,
    tier: str = DEFAULT_TIER,
    allowed_axioms: frozenset[str] | None = None,
    allowed_opaques: frozenset[str] | None = None,
    origin_project_roots: Sequence[str] = (),
    allowed_statement_prefixes: Sequence[str] = (),
    foundation_constants: frozenset[str] = frozenset(),
    forbidden_statement_prefixes: Sequence[str] = (),
) -> tuple[bool, dict[str, Any]]:
    """Cross-check an external challenge NDJSON closure against a solution NDJSON closure.

    Verifies exact kernel statement & transitive type-cone Merkle-DAG identity (alpha-invariant,
    ID-invariant, closing definition tampering) AND full proof-trust + canonical standard-axiom
    soundness on the solution closure.
    """
    errors: list[str] = []
    try:
        chal = _compute_challenge_type_cone_pin(challenge_closure, target_decl)
    except Exception as exc:
        return False, {"ok": False, "decl": target_decl, "errors": [f"challenge_parse_failed: {exc}"]}

    try:
        sol = compute_ndjson_kernel_pin(
            solution_closure,
            target_decl,
            tier=tier,
            allowed_axioms=allowed_axioms,
            allowed_opaques=allowed_opaques,
            require_target_is_proof=True,
            origin_project_roots=origin_project_roots,
            allowed_statement_prefixes=allowed_statement_prefixes,
            foundation_constants=foundation_constants,
            forbidden_statement_prefixes=forbidden_statement_prefixes,
        )
    except Exception as exc:
        return False, {"ok": False, "decl": target_decl, "errors": [f"solution_audit_failed: {exc}"]}

    if sol["kernel_statement_sha256"] != chal["kernel_statement_sha256"]:
        errors.append(
            f"challenge_statement_mismatch for {target_decl} "
            f"(challenge={chal['kernel_statement_sha256']}, solution={sol['kernel_statement_sha256']})"
        )
    if sol["kernel_statement_and_type_cone_sha256"] != chal["kernel_statement_and_type_cone_sha256"]:
        old_map = {e["name"]: e["sha256"] for e in chal.get("type_cone", [])}
        new_map = {e["name"]: e["sha256"] for e in sol.get("type_cone", [])}
        mutated = sorted(n for n, sh in new_map.items() if old_map.get(n) != sh)
        removed = sorted(n for n in old_map if n not in new_map)
        errors.append(
            f"challenge_type_cone_mismatch for {target_decl} "
            f"(mutated={mutated[:10]}, removed={removed[:10]})"
        )
    if not sol["policy_ok"]:
        errors.extend(sol["policy_violations"])

    ok = len(errors) == 0
    return ok, {
        "schema": SCHEMA_VERSION,
        "mode": "compare-challenge",
        "ok": ok,
        "decl": target_decl,
        "tier": tier,
        "challenge_kind": chal["kind"],
        "solution_kind": sol["kind"],
        "kernel_statement_sha256": sol["kernel_statement_sha256"],
        "kernel_statement_and_type_cone_sha256": sol["kernel_statement_and_type_cone_sha256"],
        "type_cone_size": sol["type_cone_size"],
        "proof_closure_size": sol["proof_closure_size"],
        "axioms_used": sol["axioms_used"],
        "non_canonical_standard_axioms": sol.get("non_canonical_standard_axioms", []),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kernel-level lean4export 3.1.0 NDJSON statement/type-cone pin & origin auditor"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_policy_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--tier",
            choices=("kernel_pure", "zero_axiom"),
            default=DEFAULT_TIER,
            help="Verification trust tier (default: kernel_pure; zero_axiom enforces CIC_0)",
        )
        p.add_argument(
            "--allow-axiom",
            action="append",
            default=None,
            help="Explicitly allow an axiom (replaces default standard 3 if specified; repeat for multiple)",
        )
        p.add_argument(
            "--allow-opaque",
            action="append",
            default=None,
            help="Explicitly allow a non-unsafe opaque constant (replaces default if specified)",
        )
        p.add_argument(
            "--project-root",
            action="append",
            default=[],
            help="Project namespace root(s) scoped by --allow-statement-prefix (e.g. PhysProof.)",
        )
        p.add_argument(
            "--allow-statement-prefix",
            action="append",
            default=[],
            help="Positive namespace prefix allowlist for constants inside the theorem's type cone",
        )
        p.add_argument(
            "--forbid-statement-prefix",
            action="append",
            default=[],
            help="Negative namespace prefix denylist forbidden anywhere in the theorem's type cone",
        )

    p_pin = sub.add_parser("pin", help="Compute & audit a kernel-level NDJSON pin for a theorem")
    p_pin.add_argument("--ndjson", required=True, help="Path to .ndjson or .ndjson.gz closure")
    p_pin.add_argument("--decl", required=True, help="Fully qualified theorem/def name")
    p_pin.add_argument("--out", default=None, help="Optional JSON output path")
    add_policy_args(p_pin)

    p_ver = sub.add_parser("verify", help="Verify an NDJSON closure against a saved kernel pin")
    p_ver.add_argument("--ndjson", required=True, help="Path to .ndjson or .ndjson.gz closure")
    p_ver.add_argument("--pin", required=True, help="Path to saved kernel pin JSON")

    p_aud = sub.add_parser("audit", help="Audit an NDJSON closure's trust surface & statement origin")
    p_aud.add_argument("--ndjson", required=True, help="Path to .ndjson or .ndjson.gz closure")
    p_aud.add_argument("--decl", required=True, help="Fully qualified theorem/def name")
    add_policy_args(p_aud)

    p_cmp = sub.add_parser(
        "compare-challenge",
        help="Verify a solution NDJSON closure matches a challenge NDJSON statement + type cone",
    )
    p_cmp.add_argument("--challenge-ndjson", required=True, help="Path to challenge .ndjson(.gz)")
    p_cmp.add_argument("--solution-ndjson", required=True, help="Path to solution .ndjson(.gz)")
    p_cmp.add_argument("--decl", required=True, help="Fully qualified theorem name")
    p_cmp.add_argument("--out", default=None, help="Optional JSON report output path")
    add_policy_args(p_cmp)

    args = parser.parse_args(argv)
    if args.cmd == "compare-challenge":
        if args.tier == "zero_axiom" and (
            args.allow_axiom is not None or args.allow_opaque is not None
        ):
            print(
                "ERROR: --tier zero_axiom cannot be combined with --allow-axiom or --allow-opaque",
                file=sys.stderr,
            )
            return 2
        try:
            chal_closure = parse_ndjson_file(Path(args.challenge_ndjson))
            sol_closure = parse_ndjson_file(Path(args.solution_ndjson))
        except (ValueError, OSError, gzip.BadGzipFile, EOFError) as exc:
            print(f"NDJSON COMPARE-CHALLENGE PARSE FAILED: {exc}", file=sys.stderr)
            return 1
        allowed_ax = frozenset(args.allow_axiom) if args.allow_axiom is not None else None
        allowed_op = frozenset(args.allow_opaque) if args.allow_opaque is not None else None
        ok, report = compare_challenge_closures(
            chal_closure,
            sol_closure,
            args.decl,
            tier=args.tier,
            allowed_axioms=allowed_ax,
            allowed_opaques=allowed_op,
            origin_project_roots=tuple(args.project_root),
            allowed_statement_prefixes=tuple(args.allow_statement_prefix),
            forbidden_statement_prefixes=tuple(args.forbid_statement_prefix),
        )
        txt = json.dumps(report, indent=2) + "\n"
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0 if ok else 1

    try:
        closure = parse_ndjson_file(Path(args.ndjson))
    except (ValueError, OSError, gzip.BadGzipFile, EOFError) as exc:
        print(f"NDJSON KERNEL PARSE FAILED ({args.ndjson}): {exc}", file=sys.stderr)
        return 1

    if args.cmd in ("pin", "audit"):
        if args.tier == "zero_axiom" and (
            args.allow_axiom is not None or args.allow_opaque is not None
        ):
            print(
                "ERROR: --tier zero_axiom cannot be combined with --allow-axiom or --allow-opaque",
                file=sys.stderr,
            )
            return 2
        allowed_ax = frozenset(args.allow_axiom) if args.allow_axiom is not None else None
        allowed_op = frozenset(args.allow_opaque) if args.allow_opaque is not None else None
        try:
            pin_doc = audit_closure(
                closure,
                args.decl,
                tier=args.tier,
                allowed_axioms=allowed_ax,
                allowed_opaques=allowed_op,
                origin_project_roots=tuple(args.project_root),
                allowed_statement_prefixes=tuple(args.allow_statement_prefix),
                forbidden_statement_prefixes=tuple(args.forbid_statement_prefix),
            )
        except (ValueError, KeyError) as exc:
            print(f"NDJSON KERNEL AUDIT FAILED ({args.decl}): {exc}", file=sys.stderr)
            return 1
        if args.cmd == "pin":
            if not pin_doc["policy_ok"]:
                print(
                    f"NDJSON KERNEL PIN POLICY FAILED ({args.decl}): {pin_doc['policy_violations']}",
                    file=sys.stderr,
                )
                return 1
            txt = json.dumps(pin_doc, indent=2) + "\n"
            if args.out:
                out_p = Path(args.out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(txt, encoding="utf-8")
            else:
                sys.stdout.write(txt)
            return 0

        summary = {k: v for k, v in pin_doc.items() if k != "type_cone"}
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0 if pin_doc["policy_ok"] else 1

    if args.cmd == "verify":
        pin_doc = json.loads(Path(args.pin).read_text(encoding="utf-8"))
        ok, errs = verify_ndjson_kernel_pin(closure, pin_doc)
        if not ok:
            print(f"NDJSON KERNEL PIN VERIFICATION FAILED ({pin_doc.get('decl')}):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(
            f"NDJSON KERNEL PIN PASSED ({pin_doc['decl']}, "
            f"type_cone={pin_doc['type_cone_size']} decl(s), "
            f"sha256={pin_doc['kernel_statement_and_type_cone_sha256'][:16]}...)."
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
