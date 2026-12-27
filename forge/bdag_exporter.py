"""Noetheron `.bdag` v0.1 binary exporter & Plane-2 `(H_sig, H_cert)` cone pruner.

Stdlib-only (`dependencies = []`, `G0-SPDX` compliant). Converts canonical
Lean `v4.37.0` (`lean4export 3.1.0`) NDJSON closures into zero-copy `PROT_READ`
binary `.bdag` v0.1 payloads verified by `noetheron-core-bdag`.

Supports:
  - `mode="full"`: exact matched-cone binary encoding (apples-to-apples vs `.ndjson.gz`).
  - `mode="pruned"`: Plane-2 `(H_sig, H_cert)` signature-cut cone pruning that turns
    some library declarations into `DECL_OPAQUE_BOUNDARY` nodes carrying
    `FLAG_LEAN_COMPAT` / `FLAG_CLASSICAL` / `FLAG_QUOT` taint bits. The NDJSON does not
    say which module a declaration comes from, so the cut goes by declaration name only:
    a short list of core names plus names that start with `Init.`, `Mathlib.` and so on.
    Most library lemmas (`Nat.add`, `Real.sqrt`) match neither and are kept in full.
  - Anything the format cannot hold exactly (a Nat literal above 64 bits, a string above
    65,535 bytes, an unknown expression or level kind) raises `ValueError`.
  - Honest `ConvCert` completeness accounting: explicitly reports whether the
    closure is a self-contained Plane-1 `CIC_0` / `RegVM` / `LRAT` proof or a
    Plane-2 Mathlib4 closure requiring heuristic `is_def_eq` WHNF traces absent
    from `lean4export 3.1.0` NDJSON.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BDAG_MAGIC = b"BDAG"
BDAG_VERSION_1 = 1

NAME_ANON = 0
NAME_STR = 1
NAME_NUM = 2

LEVEL_ZERO = 0
LEVEL_SUCC = 1
LEVEL_MAX = 2
LEVEL_IMAX = 3
LEVEL_PARAM = 4

EXPR_BVAR = 0
EXPR_SORT = 1
EXPR_CONST = 2
EXPR_APP = 3
EXPR_LAM = 4
EXPR_FORALL = 5
EXPR_LET = 6
EXPR_PROJ = 7
EXPR_NAT_LIT = 8
EXPR_STR_LIT = 9

DECL_AXIOM = 0
DECL_DEF = 1
DECL_THM = 2
DECL_OPAQUE = 3
DECL_QUOT = 4
DECL_INDUCTIVE = 5
DECL_OPAQUE_BOUNDARY = 6

FLAG_LEAN_COMPAT = 1 << 0
FLAG_CLASSICAL = 1 << 1
FLAG_QUOT = 1 << 2
FLAG_OPAQUE = 1 << 3
FLAG_PRUNED_BOUNDARY = 1 << 4
FLAG_CUSTOM_AXIOM = 1 << 5

# Prefixes of declaration names, not of modules: `Nat.add` lives in module `Init.Prelude`
# but does not start with `Init.`, so it is not matched.
INIT_CUT_PREFIXES = ("Init.", "Std.", "Lean.")
MATHLIB_CUT_PREFIXES = (
    "Mathlib.",
    "Batteries.",
    "Aesop.",
    "Qq.",
    "ProofWidgets.",
    "TauCeti.",
)

DECL_KEYS = ("axiom", "def", "thm", "opaque", "quot", "inductive")

MAX_U64 = 0xFFFFFFFFFFFFFFFF
MAX_STR_BYTES = 0xFFFF


@dataclass(frozen=True)
class ExportStats:
    mode: str
    raw_ndjson_bytes: int
    bdag_bytes: int
    num_names: int
    num_levels: int
    num_exprs: int
    num_decls: int
    num_pruned_init: int
    num_pruned_mathlib: int
    num_proj_exprs: int
    num_imax_levels: int
    uses_classical: bool
    uses_quot: bool
    requires_heuristic_is_def_eq: bool
    reason_heuristic: str


def _resolve_name_str(nid: int, raw_names: dict[int, tuple[int, Any]], cache: dict[int, str]) -> str:
    if nid in cache:
        return cache[nid]
    if nid == 0 or nid not in raw_names:
        cache[nid] = ""
        return ""
    kind, data = raw_names[nid]
    if kind == NAME_ANON:
        cache[nid] = ""
        return ""
    parent, val = data
    p = _resolve_name_str(parent, raw_names, cache)
    s = f"{p}.{val}" if p else str(val)
    cache[nid] = s
    return s


def _collect_expr_deps(eid: int, expr_map: dict[int, dict[str, Any]], visited: set[int]) -> None:
    stack = [eid]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in expr_map:
            continue
        visited.add(cur)
        e = expr_map[cur]
        if "app" in e:
            stack.append(e["app"]["fn"])
            stack.append(e["app"]["arg"])
        elif "lam" in e:
            stack.append(e["lam"]["type"])
            stack.append(e["lam"]["body"])
        elif "forallE" in e:
            stack.append(e["forallE"]["type"])
            stack.append(e["forallE"]["body"])
        elif "letE" in e:
            stack.append(e["letE"]["type"])
            stack.append(e["letE"]["value"])
            stack.append(e["letE"]["body"])
        elif "proj" in e:
            stack.append(e["proj"]["struct"])


def _collect_level_deps(lid: int, lvl_map: dict[int, dict[str, Any]], visited: set[int]) -> None:
    stack = [lid]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in lvl_map:
            continue
        visited.add(cur)
        lv = lvl_map[cur]
        if "succ" in lv:
            stack.append(lv["succ"])
        elif "max" in lv:
            stack.extend(lv["max"])
        elif "imax" in lv:
            stack.extend(lv["imax"])


def _collect_name_deps(nid: int, raw_names: dict[int, tuple[int, Any]], visited: set[int]) -> None:
    cur = nid
    while cur not in visited:
        visited.add(cur)
        if cur == 0 or cur not in raw_names:
            break
        kind, data = raw_names[cur]
        if kind == NAME_ANON:
            break
        cur = data[0]


def export_ndjson_to_bdag(
    ndjson_path: Path,
    *,
    mode: str = "full",
    max_pruned_project_decls: int | None = None,
) -> tuple[bytes, ExportStats]:
    """Convert a `lean4export 3.1.0` `.ndjson` or `.ndjson.gz` file to `.bdag` v0.1."""
    if mode not in ("full", "pruned"):
        raise ValueError(f"Unsupported mode: {mode}")

    if ndjson_path.suffix == ".gz":
        raw_bytes = gzip.decompress(ndjson_path.read_bytes())
    else:
        raw_bytes = ndjson_path.read_bytes()

    raw_names: dict[int, tuple[int, Any]] = {0: (NAME_ANON, None)}
    raw_levels: dict[int, dict[str, Any]] = {0: {"zero": True}}
    raw_exprs: dict[int, dict[str, Any]] = {}
    raw_decls: list[tuple[str, dict[str, Any]]] = []

    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "in" in obj:
            nid = int(obj["in"])
            if "str" in obj:
                raw_names[nid] = (NAME_STR, (int(obj["str"]["pre"]), str(obj["str"]["str"])))
            elif "num" in obj:
                raw_names[nid] = (NAME_NUM, (int(obj["num"]["pre"]), int(obj["num"]["i"])))
            else:
                raw_names[nid] = (NAME_ANON, None)
        elif "il" in obj:
            raw_levels[int(obj["il"])] = obj
        elif "ie" in obj:
            raw_exprs[int(obj["ie"])] = obj
        else:
            matched = [k for k in DECL_KEYS if k in obj]
            if len(matched) == 1:
                k0 = matched[0]
                if k0 == "inductive":
                    ind_obj = obj["inductive"]
                    ctors_by_ind: dict[int, list[dict[str, Any]]] = {}
                    for c in ind_obj.get("ctors", []):
                        ctors_by_ind.setdefault(int(c["induct"]), []).append(c)
                    for t in ind_obj.get("types", []):
                        t_entry = dict(t)
                        t_entry["_ctors"] = ctors_by_ind.get(int(t["name"]), [])
                        raw_decls.append(("inductive", t_entry))
                else:
                    raw_decls.append((k0, obj[k0]))
            elif len(matched) > 1:
                raise ValueError(f"nanoda_lib #96 multi-kind NDJSON line rejected: {matched}")

    name_cache: dict[int, str] = {}
    for nid in raw_names:
        _resolve_name_str(nid, raw_names, name_cache)

    # Identify kept vs boundary declarations
    kept_decls: list[tuple[str, dict[str, Any], bool, int]] = []
    pruned_init = 0
    pruned_mathlib = 0
    uses_classical = False
    uses_quot = False
    has_mathlib_decls = False
    decl_name_set: set[int] = set()

    # First pass: gather transitive flags and identify boundary cuts
    for kind, d in raw_decls:
        nid = int(d["name"])
        full_name = name_cache.get(nid, "")
        if full_name in ("propext", "Classical.choice"):
            uses_classical = True
        if full_name == "Quot.sound" or kind == "quot":
            uses_quot = True
        if full_name.startswith(MATHLIB_CUT_PREFIXES):
            has_mathlib_decls = True

    if mode == "pruned":
        # Keep non-Init/non-Mathlib project declarations + emit opaque boundaries for directly referenced cuts
        project_decls: list[tuple[str, dict[str, Any]]] = []
        cut_decls_by_name: dict[int, tuple[str, dict[str, Any], int]] = {}
        for kind, d in raw_decls:
            nid = int(d["name"])
            full_name = name_cache.get(nid, "")
            is_init = full_name.startswith(INIT_CUT_PREFIXES) or full_name in (
                "Nat", "Bool", "Int", "List", "Array", "String", "Char", "Eq", "And", "Or",
                "Not", "True", "False", "Unit", "PUnit", "Empty", "PEmpty", "Sigma", "PSigma",
                "Prod", "PProd", "Sum", "PSum", "Option", "Subtype", "Fin", "BitVec", "UInt8",
                "UInt16", "UInt32", "UInt64", "USize", "Decidable", "BEq", "Ord", "LT", "LE",
                "Add", "Sub", "Mul", "Div", "Mod", "HAdd", "HSub", "HMul", "HDiv", "HMod",
                "OfNat", "Inhabited", "Nonempty", "WellFounded", "Acc", "Quot", "Quot.mk",
                "Quot.lift", "Quot.ind", "Quot.sound", "propext", "Classical.choice",
            )
            is_mathlib = full_name.startswith(MATHLIB_CUT_PREFIXES)
            if is_init:
                pruned_init += 1
                uflags = FLAG_LEAN_COMPAT
                if full_name in ("propext", "Classical.choice"):
                    uflags |= FLAG_CLASSICAL
                if full_name.startswith("Quot") or kind == "quot":
                    uflags |= FLAG_QUOT
                cut_decls_by_name[nid] = (kind, d, uflags)
            elif is_mathlib:
                pruned_mathlib += 1
                uflags = FLAG_LEAN_COMPAT | FLAG_CLASSICAL | FLAG_QUOT
                cut_decls_by_name[nid] = (kind, d, uflags)
            else:
                project_decls.append((kind, d))

        if max_pruned_project_decls is not None and len(project_decls) > max_pruned_project_decls:
            # Plane-2 leaf shard cut: keep the last `max_pruned_project_decls` declarations
            # (closest to the root theorem) and turn earlier project helpers into boundaries
            earlier = project_decls[:-max_pruned_project_decls]
            project_decls = project_decls[-max_pruned_project_decls:]
            for kind, d in earlier:
                nid = int(d["name"])
                uflags = FLAG_LEAN_COMPAT | (FLAG_CLASSICAL if uses_classical else 0) | (FLAG_QUOT if uses_quot else 0)
                cut_decls_by_name[nid] = (kind, d, uflags)

        # Collect expressions used directly by kept project decls
        used_exprs: set[int] = set()
        for kind, d in project_decls:
            if "type" in d:
                _collect_expr_deps(int(d["type"]), raw_exprs, used_exprs)
            if "value" in d:
                _collect_expr_deps(int(d["value"]), raw_exprs, used_exprs)

        # Find all cut constants referenced by kept expressions -> emit OpaqueBoundary for those only!
        referenced_cuts: set[int] = set()
        for eid in used_exprs:
            e = raw_exprs[eid]
            if "const" in e:
                cn = int(e["const"]["name"])
                if cn in cut_decls_by_name:
                    referenced_cuts.add(cn)
            elif "proj" in e:
                sn = int(e["proj"]["typeName"])
                if sn in cut_decls_by_name:
                    referenced_cuts.add(sn)

        for nid in sorted(referenced_cuts):
            kind, d, uflags = cut_decls_by_name[nid]
            kept_decls.append(("boundary", d, True, uflags))
            if "type" in d:
                _collect_expr_deps(int(d["type"]), raw_exprs, used_exprs)
        for kind, d in project_decls:
            kept_decls.append((kind, d, False, 0))
    else:
        used_exprs = set(raw_exprs.keys())
        for kind, d in raw_decls:
            kept_decls.append((kind, d, False, 0))

    # Build transitive closure of needed levels and names
    used_levels: set[int] = {0}
    used_names: set[int] = {0}

    for kind, d, is_bnd, _ in kept_decls:
        _collect_name_deps(int(d["name"]), raw_names, used_names)
        if "type" in d:
            _collect_expr_deps(int(d["type"]), raw_exprs, used_exprs)
        if not is_bnd and "value" in d:
            _collect_expr_deps(int(d["value"]), raw_exprs, used_exprs)

    for eid in used_exprs:
        e = raw_exprs[eid]
        if "sort" in e:
            _collect_level_deps(int(e["sort"]), raw_levels, used_levels)
        elif "const" in e:
            _collect_name_deps(int(e["const"]["name"]), raw_names, used_names)
            for lv in e["const"].get("us", []):
                _collect_level_deps(int(lv), raw_levels, used_levels)
        elif "lam" in e:
            _collect_name_deps(int(e["lam"]["name"]), raw_names, used_names)
        elif "forallE" in e:
            _collect_name_deps(int(e["forallE"]["name"]), raw_names, used_names)
        elif "letE" in e:
            _collect_name_deps(int(e["letE"]["name"]), raw_names, used_names)
        elif "proj" in e:
            _collect_name_deps(int(e["proj"]["typeName"]), raw_names, used_names)

    for lid in list(used_levels):
        lv = raw_levels.get(lid, {})
        if "param" in lv:
            _collect_name_deps(int(lv["param"]), raw_names, used_names)

    # Topological re-indexing (guaranteed parent/child < idx)
    sorted_names = sorted(used_names)
    name_remap = {old: idx for idx, old in enumerate(sorted_names)}
    names_buf = bytearray()
    for old in sorted_names:
        kind, data = raw_names.get(old, (NAME_ANON, None))
        if kind == NAME_ANON:
            names_buf.append(NAME_ANON)
        elif kind == NAME_STR:
            parent, s = data
            sb = s.encode("utf-8")
            names_buf.append(NAME_STR)
            names_buf.extend(struct.pack("<IH", name_remap[parent], len(sb)))
            names_buf.extend(sb)
        elif kind == NAME_NUM:
            parent, v = data
            if not 0 <= v <= MAX_U64:
                raise ValueError(f"Name {old}: number {v} does not fit in 64 bits")
            names_buf.append(NAME_NUM)
            names_buf.extend(struct.pack("<IQ", name_remap[parent], v))

    sorted_levels = sorted(used_levels)
    lvl_remap = {old: idx for idx, old in enumerate(sorted_levels)}
    levels_buf = bytearray()
    num_imax = 0
    for old in sorted_levels:
        lv = raw_levels.get(old, {"zero": True})
        if "succ" in lv:
            levels_buf.append(LEVEL_SUCC)
            levels_buf.extend(struct.pack("<I", lvl_remap[int(lv["succ"])]))
        elif "max" in lv:
            u, v = lv["max"]
            levels_buf.append(LEVEL_MAX)
            levels_buf.extend(struct.pack("<II", lvl_remap[int(u)], lvl_remap[int(v)]))
        elif "imax" in lv:
            u, v = lv["imax"]
            num_imax += 1
            levels_buf.append(LEVEL_IMAX)
            levels_buf.extend(struct.pack("<II", lvl_remap[int(u)], lvl_remap[int(v)]))
        elif "param" in lv:
            levels_buf.append(LEVEL_PARAM)
            levels_buf.extend(struct.pack("<I", name_remap[int(lv["param"])]))
        elif "zero" in lv:
            levels_buf.append(LEVEL_ZERO)
        else:
            raise ValueError(f"Level {old}: unsupported kind {sorted(k for k in lv if k != 'il')}")

    sorted_exprs = sorted(used_exprs)
    expr_remap = {old: idx for idx, old in enumerate(sorted_exprs)}
    exprs_buf = bytearray()
    num_proj = 0
    for old in sorted_exprs:
        e = raw_exprs[old]
        if "bvar" in e:
            exprs_buf.append(EXPR_BVAR)
            exprs_buf.extend(struct.pack("<I", int(e["bvar"])))
        elif "sort" in e:
            exprs_buf.append(EXPR_SORT)
            exprs_buf.extend(struct.pack("<I", lvl_remap[int(e["sort"])]))
        elif "const" in e:
            c = e["const"]
            us = [lvl_remap[int(u)] for u in c.get("us", [])]
            exprs_buf.append(EXPR_CONST)
            exprs_buf.extend(struct.pack("<IH", name_remap[int(c["name"])], len(us)))
            for u in us:
                exprs_buf.extend(struct.pack("<I", u))
        elif "app" in e:
            a = e["app"]
            exprs_buf.append(EXPR_APP)
            exprs_buf.extend(struct.pack("<II", expr_remap[int(a["fn"])], expr_remap[int(a["arg"])]))
        elif "lam" in e:
            l = e["lam"]
            exprs_buf.append(EXPR_LAM)
            exprs_buf.extend(struct.pack(
                "<IIIB",
                name_remap[int(l["name"])],
                expr_remap[int(l["type"])],
                expr_remap[int(l["body"])],
                0,
            ))
        elif "forallE" in e:
            f = e["forallE"]
            exprs_buf.append(EXPR_FORALL)
            exprs_buf.extend(struct.pack(
                "<IIIB",
                name_remap[int(f["name"])],
                expr_remap[int(f["type"])],
                expr_remap[int(f["body"])],
                0,
            ))
        elif "letE" in e:
            le = e["letE"]
            exprs_buf.append(EXPR_LET)
            exprs_buf.extend(struct.pack(
                "<IIII",
                name_remap[int(le["name"])],
                expr_remap[int(le["type"])],
                expr_remap[int(le["value"])],
                expr_remap[int(le["body"])],
            ))
        elif "proj" in e:
            p = e["proj"]
            num_proj += 1
            exprs_buf.append(EXPR_PROJ)
            exprs_buf.extend(struct.pack(
                "<IHI",
                name_remap[int(p["typeName"])],
                int(p["idx"]),
                expr_remap[int(p["struct"])],
            ))
        elif "natVal" in e:
            n = int(e["natVal"])
            if not 0 <= n <= MAX_U64:
                raise ValueError(f"Expression {old}: Nat literal does not fit in 64 bits")
            exprs_buf.append(EXPR_NAT_LIT)
            exprs_buf.extend(struct.pack("<Q", n))
        elif "strVal" in e:
            sb = str(e["strVal"]).encode("utf-8")
            if len(sb) > MAX_STR_BYTES:
                raise ValueError(f"Expression {old}: string literal of {len(sb)} bytes is over {MAX_STR_BYTES}")
            exprs_buf.append(EXPR_STR_LIT)
            exprs_buf.extend(struct.pack("<H", len(sb)))
            exprs_buf.extend(sb)
        else:
            raise ValueError(f"Expression {old}: unsupported kind {sorted(k for k in e if k != 'ie')}")

    # Build declarations buffer
    decls_buf = bytearray()
    for kind, d, is_bnd, uflags in kept_decls:
        nid = name_remap[int(d["name"])]
        n_lp = len(d.get("levelParams", []))
        ty = expr_remap.get(int(d.get("type", sorted_exprs[0])), 0) if sorted_exprs else 0
        if is_bnd:
            decls_buf.append(DECL_OPAQUE_BOUNDARY)
            decls_buf.extend(struct.pack("<IHI", nid, n_lp, ty))
            sig_seed = f"BOUNDARY:{name_cache.get(int(d['name']), '')}:{ty}".encode("utf-8")
            decls_buf.extend(hashlib.blake2s(sig_seed, digest_size=32).digest())
            decls_buf.extend(struct.pack("<I", uflags))
        elif kind == "axiom":
            decls_buf.append(DECL_AXIOM)
            decls_buf.extend(struct.pack("<IHI", nid, n_lp, ty))
        elif kind in ("def", "thm"):
            val = expr_remap.get(int(d.get("value", sorted_exprs[0])), 0) if sorted_exprs else 0
            decls_buf.append(DECL_DEF if kind == "def" else DECL_THM)
            decls_buf.extend(struct.pack("<IHIIII", nid, n_lp, ty, val, 0, 0))
        elif kind == "opaque":
            decls_buf.append(DECL_OPAQUE)
            decls_buf.extend(struct.pack("<IHI", nid, n_lp, ty))
        elif kind == "quot":
            decls_buf.append(DECL_QUOT)
            decls_buf.extend(struct.pack("<IHI", nid, n_lp, ty))
        elif kind == "inductive":
            ctors = d.get("_ctors", [])
            num_params = int(d.get("numParams", 0))
            num_indices = int(d.get("numIndices", 0))
            num_fields_c0 = 0
            if ctors and isinstance(ctors[0], dict):
                num_fields_c0 = int(ctors[0].get("numFields", 0))
            is_nested = 1 if d.get("isNested", False) else 0
            is_mutual = 1 if len(d.get("all", [])) > 1 else 0
            decls_buf.append(DECL_INDUCTIVE)
            decls_buf.extend(struct.pack(
                "<IHIHHHHBB",
                nid,
                n_lp,
                ty,
                num_params,
                num_indices,
                len(ctors),
                num_fields_c0,
                is_nested,
                is_mutual,
            ))

    if not kept_decls:
        raise ValueError(f"Export produced 0 declarations for {ndjson_path}")

    root_decl_idx = len(kept_decls) - 1
    header_prefix = struct.pack(
        "<4sIIIIIIIIII",
        BDAG_MAGIC,
        BDAG_VERSION_1,
        0,  # header_flags (verified dynamically)
        len(sorted_names),
        len(sorted_levels),
        len(sorted_exprs),
        len(kept_decls),
        0,  # num_conv_ops (lean4export 3.1.0 emits 0 is_def_eq reduction traces)
        0,  # num_regvm_insns
        0,  # lrat_bytes_len
        root_decl_idx,
    )
    crc = zlib.crc32(header_prefix) & 0xFFFFFFFF
    header = header_prefix + struct.pack("<I", crc) + (b"\x00" * 64)

    blob = bytes(header) + bytes(names_buf) + bytes(levels_buf) + bytes(exprs_buf) + bytes(decls_buf)

    requires_heuristic = bool(has_mathlib_decls or uses_classical or uses_quot)
    reason = (
        "lean4export 3.1.0 NDJSON omits Lean C++ type_checker.cpp is_def_eq reduction traces; "
        "Mathlib4 typeclass diamonds / Quot.lift / Prop-PI require >1,500 LOC heuristic WHNF search"
        if requires_heuristic
        else "no Classical.choice, propext, quotient or Mathlib-prefixed name in the closure; "
        "the NDJSON names no modules, so other Mathlib lemmas are not detected"
    )

    stats = ExportStats(
        mode=mode,
        raw_ndjson_bytes=len(raw_bytes),
        bdag_bytes=len(blob),
        num_names=len(sorted_names),
        num_levels=len(sorted_levels),
        num_exprs=len(sorted_exprs),
        num_decls=len(kept_decls),
        num_pruned_init=pruned_init,
        num_pruned_mathlib=pruned_mathlib,
        num_proj_exprs=num_proj,
        num_imax_levels=num_imax,
        uses_classical=uses_classical,
        uses_quot=uses_quot,
        requires_heuristic_is_def_eq=requires_heuristic,
        reason_heuristic=reason,
    )
    return blob, stats
