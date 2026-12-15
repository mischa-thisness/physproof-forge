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

DEFAULT_ALLOWED_AXIOMS: frozenset[str] = frozenset(
    {
        "propext",
        "Classical.choice",
        "Quot.sound",
    }
)

# Lean 4.36 `Init` core non-unsafe opaques present in pure zero-Mathlib closures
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


def _name_matches_prefix(name: str, prefix: str) -> bool:
    """Match exact constant name or hierarchical namespace prefix (`Foo` or `Foo.`)."""
    clean = prefix.rstrip(".")
    return name == clean or name.startswith(clean + ".")


@dataclass(frozen=True)
class NdjsonClosure:
    """Parsed, structurally validated `lean4export 3.1.0` NDJSON environment."""

    meta: dict[str, Any]
    names: dict[int, str]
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


def parse_ndjson_lines(lines: Iterable[str]) -> NdjsonClosure:
    """Parse and structurally validate a `lean4export 3.1.0` NDJSON stream.

    Fails closed on:
      - missing or unsupported `meta.format.version`;
      - duplicate `in`, `il`, or `ie` IDs or duplicate declaration names;
      - forward/dangling `in` parent references;
      - malformed or unrecognized record kinds.
    """
    meta: dict[str, Any] | None = None
    names: dict[int, str] = {0: ""}
    name_tokens: dict[int, bytes] = {0: b"N0"}
    levels: dict[int, dict[str, Any]] = {0: {"zero": True}}
    exprs: dict[int, dict[str, Any]] = {}
    decls: dict[str, tuple[str, dict[str, Any]]] = {}
    inductive_blocks: dict[str, dict[str, Any]] = {}

    def resolve_decl_name(nid: Any, kind: str, lineno: int) -> str:
        if not isinstance(nid, int) or nid not in names:
            raise ValueError(f"Dangling or invalid name id {nid!r} for {kind!r} at line {lineno}")
        return names[nid]

    def register_decl(decl_name: str, kind: str, payload: dict[str, Any]) -> None:
        if not decl_name:
            raise ValueError(f"Empty declaration name for kind={kind!r}")
        if decl_name in decls:
            raise ValueError(f"Duplicate declaration in NDJSON stream: {decl_name!r}")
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

        if "meta" in obj:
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

        if "in" in obj:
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
                names[nid] = f"{parent}.{seg}" if parent else seg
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
                name_tokens[nid] = _len_prefixed(
                    b"NN", [name_tokens[pre], str(num).encode("ascii")]
                )
            else:
                raise ValueError(f"Unknown name record shape at line {lineno}: {obj!r}")
            continue

        if "il" in obj:
            lid = obj["il"]
            if not isinstance(lid, int) or lid <= 0:
                raise ValueError(f"Invalid level id {lid!r} at line {lineno}")
            if lid in levels:
                raise ValueError(f"Duplicate level id {lid} at line {lineno}")
            levels[lid] = obj
            continue

        if "ie" in obj:
            eid = obj["ie"]
            if not isinstance(eid, int) or eid < 0:
                raise ValueError(f"Invalid expr id {eid!r} at line {lineno}")
            if eid in exprs:
                raise ValueError(f"Duplicate expr id {eid} at line {lineno}")
            exprs[eid] = obj
            continue

        if "thm" in obj:
            payload = obj["thm"]
            register_decl(resolve_decl_name(payload.get("name"), "thm", lineno), "thm", payload)
            continue

        if "def" in obj:
            payload = obj["def"]
            register_decl(resolve_decl_name(payload.get("name"), "def", lineno), "def", payload)
            continue

        if "axiom" in obj:
            payload = obj["axiom"]
            register_decl(resolve_decl_name(payload.get("name"), "axiom", lineno), "axiom", payload)
            continue

        if "opaque" in obj:
            payload = obj["opaque"]
            register_decl(resolve_decl_name(payload.get("name"), "opaque", lineno), "opaque", payload)
            continue

        if "quot" in obj:
            payload = obj["quot"]
            register_decl(resolve_decl_name(payload.get("name"), "quot", lineno), "quot", payload)
            continue

        if "inductive" in obj:
            block = obj["inductive"]
            block_types = block.get("types") or []
            block_ctors = block.get("ctors") or []
            block_recs = block.get("recs") or []
            if not block_types:
                raise ValueError(f"Inductive block with empty types at line {lineno}")
            for t in block_types:
                tname = resolve_decl_name(t.get("name"), "inductive", lineno)
                register_decl(tname, "inductive", t)
                inductive_blocks[tname] = block
            for c in block_ctors:
                cname = resolve_decl_name(c.get("name"), "ctor", lineno)
                register_decl(cname, "ctor", c)
                inductive_blocks[cname] = block
            for r in block_recs:
                rname = resolve_decl_name(r.get("name"), "rec", lineno)
                register_decl(rname, "rec", r)
                inductive_blocks[rname] = block
            continue

        raise ValueError(f"Unrecognized NDJSON record at line {lineno}: {sorted(obj.keys())}")

    if meta is None:
        raise ValueError("Missing mandatory `meta` record in NDJSON stream")

    return NdjsonClosure(
        meta=meta,
        names=names,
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
    sorted_unsafe = sorted(unsafe_decls)
    sorted_partial = sorted(partial_decls)
    sorted_opaques = sorted(opaques_used)
    sorted_quots = sorted(quots_used)

    violations = _audit_ndjson_policy(
        axioms_used=sorted_axioms,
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

    args = parser.parse_args(argv)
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
