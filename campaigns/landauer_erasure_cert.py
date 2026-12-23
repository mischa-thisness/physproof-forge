#!/usr/bin/env python3
"""Pure-Peano CIC_0 Landauer Erasure & Fiber-Multiplicity Dual-Wasm Certificate Generator.

Strictly off-kernel (`KERNEL_AUTHORITY == 0`), zero third-party dependencies in the core
(Python >= 3.10 standard library only). Compiles exact finite gate-table erasure lower bounds
(`1-bit reset`, `2-bit NAND fiber=3`, `3-bit majority fiber=4`, `4-bit register clear fiber=16`)
into pure-Peano zero-axiom `CIC_0` proof closures (`LandauerErasure.landauer_sound`),
de-accelerating `Nat.{add,mul,ble,pow,beq}` to `Nat.peano_*`, and verifies every closure +
fail-closed tamper mutant through BOTH:
  1. `ndjson_pin --tier zero_axiom` + `kernel_primitives` + `nanoda_lib 0.4.33` (`kernel.wasm`,
     `proves_target == True`, `changed_builtins == []`, `< 200 ms` 1T Chrome 500 KB stack)
  2. `noetheron-core-bdag` (`noetheron.wasm`, `rc == 0`, `flags == 0`, `< 200 ms` 1T).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Sequence

from campaigns.magic_polytope_cert import (
    _deaccelerate_nat_ops_ndjson,
    locate_noetheron_wasm,
    run_noetheron_wasm_check,
)
from forge.bdag_exporter import export_ndjson_to_bdag
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.nanoda_fastpath import (
    NanodaFastPathError,
    locate_kernel,
    run_nanoda_kernel,
    verify_cic0_closure_with_nanoda,
)
from guards.landauer_erasure_guard import (
    KERNEL_AUTHORITY,
    MAX_WASM_VERIFY_MS,
    SCHEMA_LANDAUER_ERASURE_RECEIPT,
    LandauerErasureGuardError,
    validate_landauer_cert_receipt,
    validate_landauer_erasure_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
THEORY_DIR = REPO_ROOT / "forge" / "cic0" / "theory"
THEORY_PATH = THEORY_DIR / "landauer_erasure.cic0"
BASE_THEORY_FILES = ("base.cic0", "algebra.cic0", "landauer_erasure.cic0")


@dataclass(frozen=True)
class LandauerCertificateSpec:
    cert_id: str
    label: str
    gate_symbol: str
    theorem_name: str
    table: tuple[int, ...]
    target_output: int
    bath_in: int
    bath_out: int
    description: str


def default_landauer_certificate_specs() -> tuple[LandauerCertificateSpec, ...]:
    """Canonical Landauer fiber-multiplicity erasure refutation witnesses in pure-Peano CIC_0."""
    return (
        LandauerCertificateSpec(
            cert_id="landauer_1bit_reset",
            label="1-Bit Reset Erasure (Fiber 2, Refutes Bath B_out=1)",
            gate_symbol="RESET₁",
            theorem_name="LandauerErasure.cert_landauer_1bit_reset",
            table=(0, 0),
            target_output=0,
            bath_in=1,
            bath_out=1,
            description="2-to-1 single-bit reset gate T=[0,0] has fiber size F(0)=2; constructive pure-Peano pigeonhole refutes any reversible embedding with bath capacity B_out=1 < 2*1 (forcing >= 1 bit bath entropy).",
        ),
        LandauerCertificateSpec(
            cert_id="landauer_2bit_nand_fiber",
            label="2-Bit NAND Gate (Fiber 3, Refutes Bath B_out=2)",
            gate_symbol="NAND₂",
            theorem_name="LandauerErasure.cert_landauer_2bit_nand_fiber",
            table=(1, 1, 1, 0),
            target_output=1,
            bath_in=1,
            bath_out=2,
            description="2-bit NAND gate T=[1,1,1,0] maps 3 distinct inputs {00,01,10} to output 1; exact fiber pigeonhole refutes B_out=2 < 3*1 (strictly tighter than naive global cardinality 4 <= 2*2, forcing log2(3)=1.585 bits worst-case bath entropy).",
        ),
        LandauerCertificateSpec(
            cert_id="landauer_3bit_majority_fiber",
            label="3-Bit Majority Gate (Fiber 4, Refutes Bath B_out=3)",
            gate_symbol="MAJ₃",
            theorem_name="LandauerErasure.cert_landauer_3bit_majority_fiber",
            table=(0, 0, 0, 1, 0, 1, 1, 1),
            target_output=0,
            bath_in=1,
            bath_out=3,
            description="3-bit majority gate T=[0,0,0,1,0,1,1,1] collapses 4 inputs of Hamming weight <= 1 into output 0; pure-Peano pigeonhole refutes B_out=3 < 4*1 (forcing >= 2 bits bath entropy).",
        ),
        LandauerCertificateSpec(
            cert_id="landauer_4bit_clear",
            label="4-Bit Register Clear (Fiber 16, Refutes Bath B_out=15)",
            gate_symbol="CLR₄",
            theorem_name="LandauerErasure.cert_landauer_4bit_clear",
            table=(0,) * 16,
            target_output=0,
            bath_in=1,
            bath_out=15,
            description="4-bit register clear T=[0]^16 erases all 16 logical microstates into state 0; pure-Peano pigeonhole refutes B_out=15 < 16*1 (forcing B_out >= 16, exact 4-bit Landauer floor).",
        ),
    )


def _fmt_table(vals: Sequence[int]) -> str:
    out = "Table.nil"
    for v in reversed(vals):
        out = f"(Table.cons {v} {out})"
    return out


def render_landauer_cic0_source(
    *,
    theorem_short_name: str,
    table: Sequence[int],
    target_output: int,
    bath_in: int,
    bath_out: int,
) -> str:
    """Render an instance certificate snippet appended to `LandauerErasure` theory."""
    sfx = theorem_short_name
    t_term = _fmt_table(table)
    return (
        "\nnamespace LandauerErasure\n\n"
        f"def table_{sfx} : Table := {t_term}\n\n"
        f"theorem {sfx} : ReversibleGateEmbedding table_{sfx} {bath_in} {bath_out} → False :=\n"
        f"  landauer_sound table_{sfx} {target_output} {bath_in} {bath_out} rfl\n\n"
        "end LandauerErasure\n"
    )


def _elaborate_landauer_cic0(inst_src: str) -> Elaborator:
    el = Elaborator()
    for fname in BASE_THEORY_FILES:
        el.load((THEORY_DIR / fname).read_text(encoding="utf-8"))
    el.load(inst_src)
    return el


def compile_and_verify_landauer_certificate(
    *,
    cert_id: str,
    theorem_short_name: str,
    table: Sequence[int],
    target_output: int,
    bath_in: int,
    bath_out: int,
    out_dir: Path,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a validated Landauer spec to pure-Peano CIC_0 `.ndjson.gz` + `.bdag` and dual-Wasm check."""
    spec_summary = validate_landauer_erasure_spec(
        table=table,
        target_output=target_output,
        bath_in=bath_in,
        bath_out=bath_out,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    inst_src = render_landauer_cic0_source(
        theorem_short_name=theorem_short_name,
        table=table,
        target_output=target_output,
        bath_in=bath_in,
        bath_out=bath_out,
    )
    target_decl = f"LandauerErasure.{theorem_short_name}"
    t_elab0 = time.perf_counter()
    el = _elaborate_landauer_cic0(inst_src)
    ndjson_text = _deaccelerate_nat_ops_ndjson(export_closure(el.env, [target_decl]))
    elab_ms = (time.perf_counter() - t_elab0) * 1000.0

    ndjson_gz_path = out_dir / f"{cert_id}.ndjson.gz"
    ndjson_bytes = ndjson_text.encode("utf-8")
    ndjson_gz_bytes = gzip.compress(ndjson_bytes, compresslevel=9, mtime=0)
    ndjson_gz_path.write_bytes(ndjson_gz_bytes)

    bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
    bdag_path = out_dir / f"{cert_id}.bdag"
    bdag_path.write_bytes(bdag_bytes)

    _, kwasm = locate_kernel(kernel_wasm_path)
    nwasm = locate_noetheron_wasm(noetheron_wasm_path)

    nanoda_rec = verify_cic0_closure_with_nanoda(ndjson_gz_path, target_decl, kernel_wasm_path=kwasm)
    direct_k = run_nanoda_kernel(ndjson_text, target_decl, kernel_wasm_path=kwasm)
    direct_rep = direct_k.get("report") or {}
    if direct_rep.get("proves_target") is not True or direct_rep.get("changed_builtins"):
        raise NanodaFastPathError(
            f"kernel.wasm proves_target check failed for {target_decl}: "
            f"proves_target={direct_rep.get('proves_target')}, "
            f"changed_builtins={direct_rep.get('changed_builtins')}, "
            f"objection={direct_rep.get('objection')}"
        )
    noeth_rec = run_noetheron_wasm_check(bdag_path, nwasm)

    return {
        "id": cert_id,
        "decl": target_decl,
        "tier": "zero_axiom",
        "axioms": list(nanoda_rec.get("axioms") or []),
        "quots_used": list(nanoda_rec.get("quots_used") or []),
        "opaques_used": list(nanoda_rec.get("opaques_used") or []),
        "kernel_wasm_ok": bool(nanoda_rec.get("verify_ready") and direct_rep.get("proves_target") is True),
        "kernel_proves_target": bool(direct_rep.get("proves_target") is True),
        "kernel_changed_builtins": list(direct_rep.get("changed_builtins") or []),
        "kernel_wasm_ms": round(float(nanoda_rec.get("wasm_elapsed_ms", -1.0)), 3),
        "kernel_decls": int(nanoda_rec.get("decls_checked", 0)),
        "kernel_statement_and_type_cone_sha256": str(
            nanoda_rec.get("kernel_statement_and_type_cone_sha256") or ""
        ),
        "noetheron_wasm_ok": bool(noeth_rec.get("ok")),
        "noetheron_wasm_rc": int(noeth_rec.get("rc", -1)),
        "noetheron_flags": int(noeth_rec.get("flags", -1)),
        "noetheron_wasm_ms": round(float(noeth_rec.get("ms", -1.0)), 3),
        "noetheron_h_sig": str(noeth_rec.get("h_sig", "")),
        "ndjson_gz_bytes": len(ndjson_gz_bytes),
        "ndjson_gz_sha256": hashlib.sha256(ndjson_gz_bytes).hexdigest(),
        "bdag_bytes": len(bdag_bytes),
        "bdag_sha256": hashlib.sha256(bdag_bytes).hexdigest(),
        "bdag_exprs": int(bdag_stats.num_exprs),
        "elab_ms": round(elab_ms, 2),
        "spec_summary": spec_summary,
        "ndjson_gz_filename": ndjson_gz_path.name,
        "bdag_filename": bdag_path.name,
    }


def run_landauer_tamper_mutants(
    *,
    valid_ndjson_gz: Path,
    valid_bdag: Path,
    valid_decl: str,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Verify 4 fail-closed tamper mutants across guard, CIC_0 checker, noetheron.wasm, and ndjson_pin."""
    _, kwasm = locate_kernel(kernel_wasm_path)
    nwasm = locate_noetheron_wasm(noetheron_wasm_path)
    mutants: list[dict[str, Any]] = []

    # Mutant 1: Reversible 1-bit NOT gate [1, 0] masquerading as irreversible erasure
    m1_guard_rej = False
    m1_cic0_rej = False
    try:
        validate_landauer_erasure_spec(table=(1, 0), target_output=0, bath_in=1, bath_out=1)
    except LandauerErasureGuardError:
        m1_guard_rej = True
    try:
        _elaborate_landauer_cic0(
            render_landauer_cic0_source(
                theorem_short_name="mutant_reversible_not",
                table=(1, 0),
                target_output=0,
                bath_in=1,
                bath_out=1,
            )
        )
    except Exception:
        m1_cic0_rej = True
    mutants.append({
        "id": "mutant_reversible_not_gate",
        "kind": "reversible_gate_as_erasure",
        "rejected": bool(m1_guard_rej and m1_cic0_rej),
        "guard_rejected": m1_guard_rej,
        "cic0_rejected": m1_cic0_rej,
        "description": "Reversible NOT gate [1,0] has fiber size 1 <= B_out=1; rejected by both guard and CIC_0 kernel.",
    })

    # Mutant 2: Sufficient bath capacity (B_out=3 for 2-bit NAND fiber=3) cannot be refuted
    m2_guard_rej = False
    m2_cic0_rej = False
    try:
        validate_landauer_erasure_spec(table=(1, 1, 1, 0), target_output=1, bath_in=1, bath_out=3)
    except LandauerErasureGuardError:
        m2_guard_rej = True
    try:
        _elaborate_landauer_cic0(
            render_landauer_cic0_source(
                theorem_short_name="mutant_sufficient_bath",
                table=(1, 1, 1, 0),
                target_output=1,
                bath_in=1,
                bath_out=3,
            )
        )
    except Exception:
        m2_cic0_rej = True
    mutants.append({
        "id": "mutant_sufficient_bath_capacity",
        "kind": "sufficient_bath_not_refuted",
        "rejected": bool(m2_guard_rej and m2_cic0_rej),
        "guard_rejected": m2_guard_rej,
        "cic0_rejected": m2_cic0_rej,
        "description": "2-bit NAND with sufficient bath B_out=3 >= F(1)=3 admits a reversible embedding; rejected by both guard and CIC_0 kernel.",
    })

    # Mutant 3: Corrupted .bdag payload (bit-flip in last byte) rejected by noetheron.wasm
    with tempfile.TemporaryDirectory(prefix="pp-landauer-mut-") as td:
        corrupt_bdag = Path(td) / "corrupt.bdag"
        raw = bytearray(valid_bdag.read_bytes())
        raw[-1] ^= 0xFF
        corrupt_bdag.write_bytes(bytes(raw))
        m3_res = run_noetheron_wasm_check(corrupt_bdag, nwasm)
        mutants.append({
            "id": "mutant_corrupted_bdag_crc",
            "kind": "bdag_bitflip",
            "rejected": (not m3_res.get("ok")) and int(m3_res.get("rc", 0)) != 0,
            "noetheron_rc": int(m3_res.get("rc", 0)),
            "description": "Single-byte bit-flip in verified .bdag closure rejected fail-closed by noetheron.wasm.",
        })

        # Mutant 4: Smuggled custom axiom injected into .ndjson.gz rejected by ndjson_pin --tier zero_axiom
        raw_ndjson = gzip.decompress(valid_ndjson_gz.read_bytes()).decode("utf-8").splitlines()
        max_in = max((int(json.loads(ln)["in"]) for ln in raw_ndjson if '"in":' in ln), default=0)
        max_ie = max((int(json.loads(ln)["ie"]) for ln in raw_ndjson if '"ie":' in ln), default=0)
        ax_name_id = max_in + 1
        ax_expr_id = max_ie + 1
        tampered_lines = list(raw_ndjson)
        target_line_idx = None
        for idx, ln in enumerate(tampered_lines):
            obj = json.loads(ln)
            if "thm" in obj:
                target_line_idx = idx
        if target_line_idx is None:
            raise RuntimeError("Could not locate target thm line for smuggled-axiom mutant")
        target_obj = json.loads(tampered_lines[target_line_idx])
        target_type_ie = int(target_obj["thm"]["type"])
        tampered_lines.insert(
            target_line_idx,
            json.dumps(
                {"in": ax_name_id, "str": {"pre": 0, "str": "smuggled_landauer_axiom"}},
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        tampered_lines.insert(
            target_line_idx + 1,
            json.dumps(
                {"axiom": {"isUnsafe": False, "levelParams": [], "name": ax_name_id, "type": target_type_ie}},
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        tampered_lines.insert(
            target_line_idx + 2,
            json.dumps(
                {"ie": ax_expr_id, "const": {"name": ax_name_id, "us": []}},
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        target_obj["thm"]["value"] = ax_expr_id
        tampered_lines[target_line_idx + 3] = json.dumps(target_obj, sort_keys=True, separators=(",", ":"))
        tampered_gz = Path(td) / "tampered_axiom.ndjson.gz"
        tampered_gz.write_bytes(gzip.compress(("\n".join(tampered_lines) + "\n").encode("utf-8"), mtime=0))
        m4_rej = False
        m4_err = ""
        try:
            verify_cic0_closure_with_nanoda(tampered_gz, valid_decl, kernel_wasm_path=kwasm)
        except NanodaFastPathError as exc:
            m4_rej = True
            m4_err = str(exc)[:180]
        mutants.append({
            "id": "mutant_smuggled_axiom",
            "kind": "zero_axiom_breach",
            "rejected": m4_rej,
            "rejection_reason": m4_err,
            "description": "Custom axiom smuggled into target theorem proof rejected fail-closed by ndjson_pin --tier zero_axiom.",
        })

    return mutants


def generate_landauer_erasure_receipt(
    out_dir: Path,
    *,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    specs: Sequence[LandauerCertificateSpec] | None = None,
) -> dict[str, Any]:
    """Generate, dual-Wasm verify, mutant-test, and guard-validate the Landauer erasure receipt."""
    chosen = tuple(specs) if specs is not None else default_landauer_certificate_specs()
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_rows: list[dict[str, Any]] = []

    for spec in chosen:
        short_name = spec.theorem_name.split(".")[-1]
        cert = compile_and_verify_landauer_certificate(
            cert_id=spec.cert_id,
            theorem_short_name=short_name,
            table=spec.table,
            target_output=spec.target_output,
            bath_in=spec.bath_in,
            bath_out=spec.bath_out,
            out_dir=out_dir,
            kernel_wasm_path=kernel_wasm_path,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        cert.update({
            "label": spec.label,
            "gate_symbol": spec.gate_symbol,
            "table": list(spec.table),
            "target_output": spec.target_output,
            "bath_in": spec.bath_in,
            "bath_out": spec.bath_out,
            "description": spec.description,
        })
        cert_rows.append(cert)

    first = cert_rows[0]
    mutants = run_landauer_tamper_mutants(
        valid_ndjson_gz=out_dir / first["ndjson_gz_filename"],
        valid_bdag=out_dir / first["bdag_filename"],
        valid_decl=first["decl"],
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )

    receipt: dict[str, Any] = {
        "schema": SCHEMA_LANDAUER_ERASURE_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "lean_modules": [
            "PhysProof.Foundations.InformationThermodynamics.LandauerErasureCert",
        ],
        "certificates": cert_rows,
        "tamper_mutants": mutants,
        "max_wasm_budget_ms": MAX_WASM_VERIFY_MS,
    }
    validate_landauer_cert_receipt(receipt)
    (out_dir / "landauer-erasure-certs.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile and dual-Wasm verify pure-Peano CIC_0 Landauer erasure certificates."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .ndjson.gz, .bdag, and JSON receipt")
    parser.add_argument("--kernel-wasm", type=Path, default=None, help="Explicit path to kernel.wasm")
    parser.add_argument("--noetheron-wasm", type=Path, default=None, help="Explicit path to noetheron.wasm")
    args = parser.parse_args(argv)
    rec = generate_landauer_erasure_receipt(
        args.out_dir,
        kernel_wasm_path=args.kernel_wasm,
        noetheron_wasm_path=args.noetheron_wasm,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "schema": rec["schema"],
                "certificates": [
                    {
                        "id": c["id"],
                        "kernel_proves_target": c["kernel_proves_target"],
                        "kernel_changed_builtins": c["kernel_changed_builtins"],
                        "kernel_wasm_ms": c["kernel_wasm_ms"],
                        "noetheron_wasm_rc": c["noetheron_wasm_rc"],
                        "noetheron_flags": c["noetheron_flags"],
                        "noetheron_wasm_ms": c["noetheron_wasm_ms"],
                    }
                    for c in rec["certificates"]
                ],
                "mutants_rejected": sum(1 for m in rec["tamper_mutants"] if m["rejected"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
