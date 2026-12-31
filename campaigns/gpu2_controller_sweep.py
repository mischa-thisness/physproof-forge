#!/usr/bin/env python3
"""GPU-2 Colab FP64 Worker Builder & Local Dual-Kernel Verification Harness (stdlib core).

Pure Python >= 3.10 standard library (`KERNEL_AUTHORITY == 0`, zero third-party deps, zero PII).
Generates self-contained FP64 worker scripts executed via `@gpu-0`'s `R6GpuQueue` strictly on
A100/H100 GPUs (`U1` first), serializes proposed exact integer `LiftedSystem`/`Certificate` pairs
back to local disk, and independently verifies every certificate with:
  1. `control/lifted_certificate.py::check` (exact Python mirror);
  2. `forge/lifted_theory.py` + `forge/nanoda_fastpath.py` (unmodified `nanoda_lib 0.4.33`
     `kernel.wasm`, 0 axioms, monolithic + 3-axis browser check);
  3. `forge/lifted_split.py` (split-per-identity pure-`CIC_0` closures + schematic assembly,
     0 axioms, 3-axis browser check);
  4. `forge/lean_check.py` (Lean `v4.37.0` C++ kernel, 0 axioms).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from control.lifted_certificate import (
    Certificate,
    LiftedSystem,
    Op,
    Proof,
    Row,
    Step,
    Term,
    check,
    explain_check,
)
from forge.lean_check import LeanRunner, check_file as lean_check_file, locate_lean
from forge.lifted_split import (
    check_browser_3axis_limits,
    measure_nanoda_3axis,
    verify_split_bundle_with_nanoda,
    write_split_bundle,
)
from forge.lifted_theory import (
    PIN,
    export_certificate,
    statement_pin,
    theorem_name,
)
from forge.nanoda_fastpath import verify_cic0_closure_with_nanoda
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_GPU2_BUNDLE = "physproof-gpu2-cert-bundle/v1"
SCHEMA_GPU2_VERIFIED = "physproof-gpu2-verified-receipt/v1"

# Minimal self-contained subset of repository files bundled into ephemeral Colab FP64 workers.
REMOTE_BUNDLE_FILES: Tuple[str, ...] = (
    "control/__init__.py",
    "control/lifted_certificate.py",
    "control/lifted_sdp.py",
    "control/lifted_search.py",
    "control/lifted_systems.py",
    "control/lifted_train.py",
    "control/lifted_sdp_batch.py",
    "control/lifted_harder.py",
    "control/lifted_networks.json",
    "control/polytope_crown_6d.py",
    "control/polytope_crown_nd.py",
    "control/clf_cbf_crown_nd.py",
    "control/q411_crown.py",
)


# ---------------------------------------------------------------------------
# Lossless JSON serialization for exact integer LiftedSystem & Certificate
# ---------------------------------------------------------------------------
def _ser_row(r: Row) -> List[List[int]]:
    return [[int(i), int(v)] for i, v in r]


def _deser_row(raw: Sequence[Sequence[int]]) -> Row:
    return tuple((int(i), int(v)) for i, v in raw)


def _ser_term(t: Term) -> List[Any]:
    if t[0] == "sq":
        return ["sq", int(t[1]), _ser_row(t[2])]
    return [str(t[0]), *(int(x) for x in t[1:])]


def _deser_term(raw: Sequence[Any]) -> Term:
    kind = str(raw[0])
    if kind == "sq":
        return ("sq", int(raw[1]), _deser_row(raw[2]))
    return (kind, *(int(x) for x in raw[1:]))


def _ser_proof(p: Proof) -> Dict[str, Any]:
    return {"k": int(p.k), "b": int(p.b), "w": int(p.w), "terms": [_ser_term(t) for t in p.terms]}


def _deser_proof(d: Dict[str, Any]) -> Proof:
    return Proof(int(d["k"]), int(d["b"]), int(d["w"]), tuple(_deser_term(t) for t in d["terms"]))


def serialize_system(s: LiftedSystem) -> Dict[str, Any]:
    return {
        "name": s.name,
        "n": int(s.n),
        "e": int(s.e),
        "ops": [
            {"kind": o.kind, "a": _ser_row(o.a), "b": _ser_row(o.b), "lo": int(o.lo), "hi": int(o.hi)}
            for o in s.ops
        ],
        "out": [_ser_row(r) for r in s.out],
        "p": [_ser_row(r) for r in s.p],
        "c": int(s.c),
        "eps": int(s.eps),
        "rn": int(s.rn),
        "m": int(s.m),
        "safe": [_ser_row(r) for r in s.safe],
        "state_names": list(s.state_names),
        "register_names": list(s.register_names),
        "safe_names": list(s.safe_names),
    }


def deserialize_system(d: Dict[str, Any]) -> LiftedSystem:
    return LiftedSystem(
        name=str(d["name"]),
        n=int(d["n"]),
        e=int(d["e"]),
        ops=tuple(
            Op(str(o["kind"]), _deser_row(o["a"]), _deser_row(o["b"]), int(o["lo"]), int(o["hi"]))
            for o in d["ops"]
        ),
        out=tuple(_deser_row(r) for r in d["out"]),
        p=tuple(_deser_row(r) for r in d["p"]),
        c=int(d["c"]),
        eps=int(d["eps"]),
        rn=int(d["rn"]),
        m=int(d["m"]),
        safe=tuple(_deser_row(r) for r in d["safe"]),
        state_names=tuple(str(x) for x in d.get("state_names", ())),
        register_names=tuple(str(x) for x in d.get("register_names", ())),
        safe_names=tuple(str(x) for x in d.get("safe_names", ())),
    )


def serialize_certificate(c: Certificate) -> Dict[str, Any]:
    return {
        "steps": [
            {
                "kind": st.kind,
                "proofs": [_ser_proof(p) for p in st.proofs],
                "g": _ser_row(st.g),
                "i": int(st.i),
                "lo": int(st.lo),
                "hi": int(st.hi),
            }
            for st in c.steps
        ],
        "main": _ser_proof(c.main),
        "safe": [_ser_proof(p) for p in c.safe],
    }


def deserialize_certificate(d: Dict[str, Any]) -> Certificate:
    return Certificate(
        steps=tuple(
            Step(
                kind=str(st["kind"]),
                proofs=tuple(_deser_proof(p) for p in st["proofs"]),
                g=_deser_row(st.get("g", ())),
                i=int(st.get("i", 0)),
                lo=int(st.get("lo", 0)),
                hi=int(st.get("hi", 0)),
            )
            for st in d["steps"]
        ),
        main=_deser_proof(d["main"]),
        safe=tuple(_deser_proof(p) for p in d["safe"]),
    )


def bundle_forge_modules(repo_root: Path) -> Tuple[str, str]:
    """Pack `REMOTE_BUNDLE_FILES` into a deterministic base64 zip string and return `(b64, sha256)`."""
    root = Path(repo_root).resolve()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in REMOTE_BUNDLE_FILES:
            src = root / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing bundle source file: {rel}")
            zi = zipfile.ZipInfo(rel, date_time=(2026, 12, 30, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, src.read_bytes())
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Local Dual-Kernel Verification of Any Proposed Certificate
# ---------------------------------------------------------------------------
def verify_proposed_certificate_locally(
    system: LiftedSystem,
    cert: Certificate,
    loop_name: str,
    *,
    run_split: bool = True,
    run_lean: bool = True,
    lean_runner: Optional[LeanRunner] = None,
    kernel_wasm_path: Optional[Path] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Independently judge a proposed exact integer certificate in nanoda_lib & Lean v4.37.0."""
    issues = explain_check(system, cert)
    if issues:
        raise ValueError(f"{loop_name}: exact Python checker rejected certificate: {issues}")

    pin = statement_pin(system, loop_name)
    identities = 1 + len(cert.safe) + sum(len(s.proofs) for s in cert.steps)
    main_terms = len(cert.main.terms)
    max_b = max(
        [cert.main.b] + [p.b for p in cert.safe] + [p.b for s in cert.steps for p in s.proofs]
    )
    max_w = max(
        [cert.main.w] + [p.w for p in cert.safe] + [p.w for s in cert.steps for p in s.proofs]
    )

    out: Dict[str, Any] = {
        "schema": SCHEMA_GPU2_VERIFIED,
        "kernel_authority": KERNEL_AUTHORITY,
        "loop": loop_name,
        "n_states": system.n,
        "dim": system.dim,
        "n_ops": len(system.ops),
        "n_relu": sum(1 for o in system.ops if o.kind == "relu"),
        "n_mul": sum(1 for o in system.ops if o.kind == "mul"),
        "n_inp": sum(1 for o in system.ops if o.kind == "inp"),
        "n_safe": len(system.safe),
        "integer_identities": identities,
        "main_terms": main_terms,
        "max_b": max_b,
        "max_w": max_w,
        "claim_pin": pin,
    }

    with tempfile.TemporaryDirectory(prefix="pp-gpu2-verify-") as td:
        tdp = Path(td)
        mono_path = tdp / f"{loop_name}.ndjson"
        mono_text = export_certificate(system, cert, loop_name)
        mono_path.write_text(mono_text, encoding="utf-8", newline="\n")

        # Monolithic nanoda_lib verification + 3-axis measurement
        try:
            mono_rec = verify_cic0_closure_with_nanoda(
                mono_path, theorem_name(loop_name), kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
            )
            mono_3 = measure_nanoda_3axis(
                mono_path, theorem_name(loop_name), kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
            )
            m_ok, m_viols = check_browser_3axis_limits(
                raw_bytes=mono_3["raw_bytes"],
                ram_mb=mono_3["wasm_linear_mem_mb"],
                verify_ms=mono_3["wasm_elapsed_ms"],
            )
            out["monolithic_nanoda"] = {
                "accepted": True,
                "axioms": mono_rec["axioms"],
                "raw_bytes": mono_3["raw_bytes"],
                "wasm_elapsed_ms": mono_3["wasm_elapsed_ms"],
                "wasm_linear_mem_mb": mono_3["wasm_linear_mem_mb"],
                "process_rss_mb": mono_3["process_rss_mb"],
                "browser_3axis_ok": m_ok,
                "browser_violations": m_viols,
            }
        except Exception as exc:
            out["monolithic_nanoda"] = {"accepted": False, "error": str(exc)[:300]}

        # Split-per-identity verification + 3-axis measurement
        if run_split:
            split_dir = tdp / "split"
            write_split_bundle(split_dir, system, cert, loop_name)
            try:
                sp_rec = verify_split_bundle_with_nanoda(
                    split_dir, system, loop_name, kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
                )
                out["split_nanoda"] = {
                    "accepted": True,
                    "all_zero_axiom": sp_rec["all_zero_axiom"],
                    "identity_count": sp_rec["identity_count"],
                    "assembly_raw_bytes": sp_rec["assembly_raw_bytes"],
                    "assembly_wasm_ms": sp_rec["assembly_wasm_ms"],
                    "main_wasm_ms": sp_rec["main_wasm_ms"],
                    "max_file_raw_bytes": sp_rec["max_file_raw_bytes"],
                    "max_file_wasm_ms": sp_rec["max_file_wasm_ms"],
                    "max_file_wasm_mem_mb": sp_rec["max_file_wasm_mem_mb"],
                    "sum_wasm_ms": sp_rec["sum_wasm_ms"],
                    "browser_3axis_ok": sp_rec["browser_3axis_ok"],
                    "browser_violations": sp_rec["browser_violations"],
                }
            except Exception as exc:
                out["split_nanoda"] = {"accepted": False, "error": str(exc)[:300]}

        # Independent Lean v4.37.0 kernel check
        if run_lean:
            try:
                if lean_runner is None:
                    lb = tdp / "lean_build"
                    lb.mkdir()
                    runner = LeanRunner(locate_lean(), lb)
                else:
                    runner = lean_runner
                lrec = lean_check_file(runner, mono_path, loop_name, system=system)
                out["lean_v437"] = {
                    "accepted": True,
                    "lean": lrec["lean"],
                    "axioms": lrec["axioms"],
                    "kernel_ms": lrec["kernel_ms"],
                    "constants": lrec["constants"],
                    "theorems": lrec["theorems"],
                }
            except Exception as exc:
                out["lean_v437"] = {"accepted": False, "error": str(exc)[:300]}

    assert_zero_pii(json.dumps(out, sort_keys=True), context="gpu2_verified_receipt")
    return out


# ---------------------------------------------------------------------------
# Self-Contained Colab FP64 Worker Script Generators (Pilot & Full Campaign)
# ---------------------------------------------------------------------------
def _worker_bootstrap_header(repo_root: Path) -> Tuple[str, str]:
    b64_zip, zip_sha = bundle_forge_modules(repo_root)
    header = f'''#!/usr/bin/env python3
"""Ephemeral GPU-2 Colab FP64 Worker (strict A100/H100 float64, kernel_authority == 0)."""
import base64
import io
import json
import math
import os
import sys
import time
import zipfile
from fractions import Fraction as F
from pathlib import Path

_ZIP_B64 = {b64_zip!r}
_SRC_DIR = Path("/content/forge_src")
_SRC_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(_ZIP_B64)), "r") as _zf:
    _zf.extractall(_SRC_DIR)
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
from control.lifted_certificate import (
    Certificate, LiftedSystem, check, circuit_facts, apply_step, main_target,
    sym, unit, above, below,
)
from control.lifted_sdp import solve as solve_cpu
from control.lifted_sdp_batch import (
    Fp64HardwareViolationError,
    assert_fp64_dtype,
    assert_fp64_gpu_allowed,
    build_matrix_program_fast,
    find_certificate_fast,
    solve_batch,
)
from control.lifted_search import Region, SearchFailure, candidate_form, coordinates, index
from control.lifted_systems import CERTIFIED_LOOPS
from control.lifted_harder import (
    ALL_INPUT_DIMS,
    ALL_PLANTS,
    ALL_STATES,
    CartPoleMassLengthRange,
    build_delayed_lyapunov_and_linear,
    cartpole4d_loop,
    cartpole_uncertain_mass_length_loop,
    eval_policy_on_ellipsoid,
    fit_best_linear_controller,
    harder_loop,
    load_plant_bundle,
    plant_step_float,
    quadrotor6d_uncertain_mass_length_loop,
    train_mlp_controller,
)

def ser_row(r):
    return [[int(i), int(v)] for i, v in r]

def ser_term(t):
    if t[0] == "sq":
        return ["sq", int(t[1]), ser_row(t[2])]
    return [str(t[0]), *(int(x) for x in t[1:])]

def ser_proof(p):
    return {{"k": int(p.k), "b": int(p.b), "w": int(p.w), "terms": [ser_term(t) for t in p.terms]}}

def ser_system(s):
    return {{
        "name": s.name, "n": int(s.n), "e": int(s.e),
        "ops": [{{"kind": o.kind, "a": ser_row(o.a), "b": ser_row(o.b), "lo": int(o.lo), "hi": int(o.hi)}} for o in s.ops],
        "out": [ser_row(r) for r in s.out],
        "p": [ser_row(r) for r in s.p],
        "c": int(s.c), "eps": int(s.eps), "rn": int(s.rn), "m": int(s.m),
        "safe": [ser_row(r) for r in s.safe],
        "state_names": list(s.state_names),
        "register_names": list(s.register_names),
        "safe_names": list(s.safe_names),
    }}

def ser_cert(c):
    return {{
        "steps": [
            {{"kind": st.kind, "proofs": [ser_proof(p) for p in st.proofs], "g": ser_row(st.g), "i": int(st.i), "lo": int(st.lo), "hi": int(st.hi)}}
            for st in c.steps
        ],
        "main": ser_proof(c.main),
        "safe": [ser_proof(p) for p in c.safe],
    }}

def train_mlp_torch_fp64(
    plant_name, p_mat, level, hidden, *,
    u_clamps, with_bias=True, seed=1, steps=1200, batch=512, effort=0.05, lr=0.015, sharpness=35.0,
    delay_one_step=False, delay_aware=False, ml_corners=None,
):
    """Exact IEEE-754 float64 PyTorch trainer on A100/H100 (supports arbitrary width H >= 32)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    dtype = torch.float64
    torch.manual_seed(seed)
    bundle = load_plant_bundle(plant_name)
    n_phys, m_out = bundle["n"], bundle["m"]
    n_state = n_phys + (m_out if delay_one_step else 0)
    in_dim = n_state if (delay_one_step and delay_aware) else n_phys
    p_t = torch.tensor([[float(v) for v in r] for r in p_mat], dtype=dtype, device=dev)
    low_p = torch.linalg.cholesky(p_t / float(level))
    inv_lt = torch.linalg.solve_triangular(low_p.T, torch.eye(n_state, dtype=dtype, device=dev), upper=True)
    cl_t = torch.tensor([float(c) for c in u_clamps], dtype=dtype, device=dev)
    pf = {{k: float(v) for k, v in bundle["params"].items()}}

    def step_batch_phys(s_b, u_b, ml_override=None):
        if plant_name == "cartpole4d":
            x, xd, th, thd = s_b[:, 0], s_b[:, 1], s_b[:, 2], s_b[:, 3]
            u0 = u_b[:, 0]
            th2 = th * th
            sin_th = th - pf["c_sin3"] * th2 * th
            cos_th = 1.0 - pf["c_cos2"] * th2
            cent = sin_th * thd * thd
            if ml_override is None:
                a_th = pf["c_th_g"] * sin_th - pf["c_th_u"] * cos_th * u0 - pf["c_th_c"] * cos_th * cent - pf["c_th_d"] * thd
                a_x = pf["c_x_u"] * u0 + pf["c_x_c"] * cent - pf["c_x_th"] * cos_th * a_th - pf["c_x_d"] * xd
            else:
                mc, mp, lv = ml_override
                mt = mc + mp
                al = 1.0 / mt
                be = 1.0 / (lv * (4.0 / 3.0 - mp / mt))
                ga = (mp * lv) / mt
                a_th = be * (9.8 * sin_th - al * (10.0 * cos_th * u0 + 0.05 * thd) - ga * cos_th * cent)
                a_x = al * (10.0 * u0 - 0.1 * xd) + ga * (cent - cos_th * a_th)
            h = pf["h"]
            xd_n = xd + h * a_x
            thd_n = thd + h * a_th
            return torch.stack([x + h * xd_n, xd_n, th + h * thd_n, thd_n], dim=1)
        elif plant_name == "symplectic4d":
            q1, q2, p1, p2 = s_b[:, 0], s_b[:, 1], s_b[:, 2], s_b[:, 3]
            u0 = u_b[:, 0]
            def force(a, b):
                a2, b2 = a * a, b * b
                fa = a * pf["w1_sq"] + b * pf["kappa"] + (a2 * pf["alpha"] + b2 * pf["beta"]) * a
                fb = b * pf["w2_sq"] + a * pf["kappa"] + (b2 * pf["alpha"] + a2 * pf["beta"]) * b
                return -fa, -fb
            h, hh = pf["h"], pf["h_half"]
            fa0, fb0 = force(q1, q2)
            p1h = p1 + (fa0 + u0 * pf["b1"]) * hh
            p2h = p2 + (fb0 + u0 * pf["b2"]) * hh
            q1n, q2n = q1 + p1h * h, q2 + p2h * h
            fa1, fb1 = force(q1n, q2n)
            return torch.stack([q1n, q2n, p1h + (fa1 + u0 * pf["b1"]) * hh, p2h + (fb1 + u0 * pf["b2"]) * hh], dim=1)
        elif plant_name == "lindblad2q4d":
            q1, q2, q3, q4 = s_b[:, 0], s_b[:, 1], s_b[:, 2], s_b[:, 3]
            u1, u2 = u_b[:, 0], u_b[:, 1]
            r2 = q1*q1 + q2*q2 + q3*q3 + q4*q4
            u1e = u1 - r2 * u1 * pf["c_curv"]
            u2e = u2 - r2 * u2 * pf["c_curv"]
            wd, jc, gl, gd = pf["omega_d"], pf["j_coup"], pf["gamma_leak"], pf["gamma_deph"]
            g1, g2, cb, ck = pf["g1"], pf["g2"], pf["c_bi"], pf["c_kerr"]
            f1 = q2*wd + q4*jc + q1*gl + u1e*g1 + u1*q3*cb - r2*q2*ck
            f2 = -q1*wd - q3*jc - q2*gd + u1e*g2 - u1*q4*cb + r2*q1*ck
            f3 = q2*jc + q4*wd + q3*gl + u2e*g1 - u2*q2*cb - r2*q4*ck
            f4 = -q1*jc - q3*wd - q4*gd + u2e*g2 + u2*q1*cb + r2*q3*ck
            h = pf["h"]
            return torch.stack([q1 + f1*h, q2 + f2*h, q3 + f3*h, q4 + f4*h], dim=1)
        elif plant_name == "quadrotor6d":
            x, z, th, vx, vz, om = [s_b[:, i] for i in range(6)]
            u1, u2 = u_b[:, 0], u_b[:, 1]
            th2 = th * th
            sin = th - th2 * th * pf["c_sin3"]
            ver = th2 * pf["c_cos2"]
            dm, dl = (1.0, 1.0) if ml_override is None else ml_override
            gu1 = pf["g_u1"] / dm
            gu2 = pf["g_u2"] / (dm * dl)
            cthg = pf["c_th_g"] / dl
            ax = -(sin * pf["g"] + u1 * sin * gu1) - vx * pf["b_x"]
            az = (u1 - u1 * ver) * gu1 - ver * pf["g"] - vz * pf["b_z"]
            aom = sin * cthg + u2 * gu2 - om * pf["b_w"]
            h = pf["h"]
            vx1, vz1, om1 = vx + ax*h, vz + az*h, om + aom*h
            return torch.stack([x + vx1*h, z + vz1*h, th + om1*h, vx1, vz1, om1], dim=1)
        elif plant_name == "plaquette4q8d":
            outs = []
            for q in range(4):
                x, y = s_b[:, 2*q], s_b[:, 2*q+1]
                xn, yp = s_b[:, (2*q+2) % 8], s_b[:, (2*q-1) % 8]
                r2 = x*x + y*y
                dx = x*pf["gamma_deph"] - y*pf["j_zz"] + xn*(pf["j_zz"]/2) - r2*x*pf["kappa"]
                dy = x*pf["j_zz"] - y*pf["gamma_t1"] - yp*(pf["j_zz"]/2) - r2*y*pf["kappa"]
                outs.extend([x + (dx + u_b[:, q]*pf["b_ctrl"])*pf["h"], y + (dy + u_b[:, q]*(pf["b_ctrl"]/4))*pf["h"]])
            return torch.stack(outs, dim=1)
        elif plant_name == "quadrotor3d12d":
            x, y, z, phi, th, psi, vx, vy, vz, p, q, r = [s_b[:, i] for i in range(12)]
            thrust, tx, ty, tz = [u_b[:, i] for i in range(4)]
            g, kd, h = pf["g"], pf["kd"], pf["h"]
            tilt2 = phi*phi + th*th
            ax, ay = th*g - vx*kd, -phi*g - vy*kd
            az = thrust*pf["b_t"] - tilt2*(g/2) - vz*kd
            dp = phi*pf["k_grav_pitch"] + tx*pf["b_tau"] + q*r*pf["k_gyro"]
            dq = th*pf["k_grav_pitch"] + ty*pf["b_tau"] - p*r*pf["k_gyro"]
            dr = tz*pf["b_tau"] - r*kd
            rates = [vx, vy, vz, p, q, r, ax, ay, az, dp, dq, dr]
            return torch.stack([s_b[:, i] + rates[i]*h for i in range(12)], dim=1)
        raise ValueError(plant_name)

    # Initialize near best linear law (warm-start for large H) plus diverse ReLU directions!
    unit_s = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(p_t)[:in_dim], min=1e-12))
    w1 = torch.nn.Parameter(torch.randn((hidden, in_dim), dtype=dtype, device=dev) / (unit_s[None, :] * math.sqrt(in_dim)) * unit_s.min())
    b1 = torch.nn.Parameter(0.05 * torch.randn((hidden,), dtype=dtype, device=dev)) if with_bias else None
    w2 = torch.nn.Parameter(0.15 * torch.randn((m_out, hidden), dtype=dtype, device=dev) / math.sqrt(max(1.0, hidden / 6.0)))
    params_opt = [w1, w2] + ([b1] if b1 is not None else [])
    opt = torch.optim.Adam(params_opt, lr=lr)

    corners = list(ml_corners) if ml_corners else [None]
    for step_i in range(1, steps + 1):
        g_raw = torch.randn((batch, n_state), dtype=dtype, device=dev)
        g_unit = g_raw / torch.clamp(torch.linalg.norm(g_raw, dim=1, keepdim=True), min=1e-12)
        rad = torch.rand((batch, 1), dtype=dtype, device=dev) ** 0.25
        # Half on boundary, half inside!
        rad[: batch // 2] = 1.0
        s_b = (g_unit * rad) @ inv_lt.T
        x_in = s_b[:, :in_dim]
        pre = x_in @ w1.T + (b1[None, :] if b1 is not None else 0.0)
        h_act = torch.relu(pre)
        u_raw = h_act @ w2.T
        u_clamped = torch.clamp(u_raw, -cl_t[None, :], cl_t[None, :])
        v0 = torch.einsum("bi,ij,bj->b", s_b, p_t, s_b)

        ratios_all = []
        for corn in corners:
            if delay_one_step:
                s_next_phys = step_batch_phys(s_b[:, :n_phys], s_b[:, n_phys:], ml_override=corn)
                nxt = torch.cat([s_next_phys, u_clamped], dim=1)
            else:
                nxt = step_batch_phys(s_b, u_clamped, ml_override=corn)
            v1 = torch.einsum("bi,ij,bj->b", nxt, p_t, nxt)
            sat_pen = torch.relu(torch.abs(u_raw) - 0.96 * cl_t[None, :]).pow(2).sum(dim=1)
            ratios_all.append((v1 + effort * (u_raw * u_raw).sum(dim=1) + 4.0 * float(level) * sat_pen) / torch.clamp(v0, min=1e-12))
        ratios = torch.stack(ratios_all, dim=0).amax(dim=0)
        beta = sharpness * step_i / steps
        loss = torch.logsumexp(beta * ratios, dim=0) / beta
        opt.zero_grad()
        loss.backward()
        cur_lr = lr * min(1.0, 10.0 * step_i / steps) * 0.5 * (1.0 + math.cos(math.pi * step_i / steps)) + 1e-5
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

    w1_c = w1.detach().cpu().tolist()
    b1_c = b1.detach().cpu().tolist() if b1 is not None else [0.0] * hidden
    w2_c = w2.detach().cpu().tolist()
    q_step = 512
    q411 = lambda v: max(-32768, min(32767, round(v * 2048.0))) * q_step
    scales = [math.sqrt(max(1e-12, math.hypot(*(w2_c[o][j] for o in range(m_out)))) / max(1e-12, math.hypot(*w1_c[j]))) for j in range(hidden)]
    w1_q = [[q411(v * sc) for v in row] for row, sc in zip(w1_c, scales)]
    b1_q = [q411(bi * sc) if with_bias else 0 for bi, sc in zip(b1_c, scales)]
    w2_q = [[q411(v / sc) for v, sc in zip(row, scales)] for row in w2_c]
    b2_q = [0] * m_out
    return w1_q, b1_q, w2_q, b2_q
'''
    return header, zip_sha


def build_pilot_worker_source(repo_root: Path) -> Tuple[str, str]:
    """Generate the self-contained worker script for the pre-registered GPU-2 pilot (`<= 10 CU`)."""
    header, zip_sha = _worker_bootstrap_header(repo_root)
    body = '''
def main():
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required on Colab A100/H100 pilot"
    gpu_name = torch.cuda.get_device_name(0)
    assert_fp64_gpu_allowed(gpu_name)
    torch.backends.cuda.matmul.allow_tf32 = False

    # Check 1: FP64 Hardware & Dtype Fail-Closed Self-Tests
    neg_tests = {}
    for bad_gpu in ("Tesla T4", "NVIDIA L4", "NVIDIA RTX PRO 6000", "NVIDIA GeForce RTX 5090"):
        try:
            assert_fp64_gpu_allowed(bad_gpu)
            neg_tests[bad_gpu] = "FAIL_ALLOWED"
        except Fp64HardwareViolationError:
            neg_tests[bad_gpu] = "PASS_REJECTED"
    for bad_dt in ("float32", "bfloat16", "float16"):
        try:
            assert_fp64_dtype(bad_dt)
            neg_tests[bad_dt] = "FAIL_ALLOWED"
        except Fp64HardwareViolationError:
            neg_tests[bad_dt] = "PASS_REJECTED"
    check1_ok = all(v == "PASS_REJECTED" for v in neg_tests.values())
    print(f"[PILOT CHECK 1] GPU={gpu_name} | neg_tests_ok={check1_ok}", flush=True)

    # Check 2: 6/6 Calibration Parity (CPU lifted_sdp vs GPU FP64 lifted_sdp_batch + exact cert)
    calib_systems = {
        "cartpole4d": cartpole4d_loop(rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d"),
        "symplectic4d": CERTIFIED_LOOPS["symplectic4d"](),
        "lindblad2q4d": CERTIFIED_LOOPS["lindblad2q4d"](),
        "quadrotor6d": CERTIFIED_LOOPS["quadrotor6d"](),
        "plaquette4q8d": CERTIFIED_LOOPS["plaquette4q8d"](),
        "quadrotor3d12d": CERTIFIED_LOOPS["quadrotor3d12d"](),
    }
    calib_results = {}
    calib_certs = {}
    check2_ok = True
    for lname, sys_obj in calib_systems.items():
        # Run full GPU FP64 certificate search first
        t0 = time.perf_counter()
        cert_gpu = find_certificate_fast(sys_obj, backend="torch", device="cuda")
        t_gpu_cert = time.perf_counter() - t0
        ok_chk = check(sys_obj, cert_gpu)

        # Build the exact main-decrease MatrixProgram and compare CPU vs GPU solve()!
        region = Region(sys_obj, seed=0)
        facts = circuit_facts(sys_obj)
        for st in cert_gpu.steps:
            facts = apply_step(sys_obj, facts, st)
        at = lambda label: index(facts, label)
        one = unit(sys_obj.one)
        terms = [("hh", at("region"))]
        for k, op in enumerate(sys_obj.ops):
            if op.kind == "relu":
                terms += [("ez", at(f"rt{k}")), ("gg", at(f"r{k}"), at("one")), ("gg", at(f"t{k}"), at("one"))]
            elif op.kind == "mul":
                terms.append(("ez", at(f"w{k}")))
                if any(f.label == f"s{k}sector" for f in facts):
                    terms.append(("hh", at(f"s{k}sector")))
            else:
                terms += [("gg", at(f"lo{k}"), at("one")), ("gg", at(f"hi{k}"), at("one")), ("gg", at(f"lo{k}"), at(f"hi{k}"))]
        neurons = [k for k, op in enumerate(sys_obj.ops) if op.kind == "relu"]
        for k in neurons:
            for sign, other in (("on", "t"), ("off", "r")):
                if any(f.label == f"{sign}{k}" for f in facts):
                    terms.append(("gg", at(f"{sign}{k}"), at(f"{other}{k}")))
        sides = [(k, at(f"{s}{k}")) for k in neurons for s in "rt"]
        terms += [("gg", i, j) for a, (k, i) in enumerate(sides) for m_i, j in sides[a + 1 :] if m_i != k]
        if not sys_obj.eps:
            terms = [t for t in terms if sys_obj.one not in coordinates(candidate_form(sys_obj, facts, t))]
        tgt = main_target(sys_obj)
        coords = sorted(set().union(*map(coordinates, [tgt] + [candidate_form(sys_obj, facts, t) for t in terms])))
        prog, _tau = build_matrix_program_fast(sys_obj, region, tgt, facts, terms, coords)

        t0 = time.perf_counter()
        sol_cpu = solve_cpu(prog, iterations=60)
        t_cpu_sdp = time.perf_counter() - t0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sol_gpu = solve_batch([prog], backend="torch", device="cuda", iterations=60)[0]
        torch.cuda.synchronize()
        t_gpu_sdp = time.perf_counter() - t0

        rel_err = abs(sol_gpu.t - sol_cpu.t) / max(1.0, abs(sol_cpu.t))
        row_ok = bool(ok_chk and sol_gpu.t > 0 and sol_cpu.t > 0 and rel_err <= 1e-4)
        if not row_ok:
            check2_ok = False
        calib_results[lname] = {
            "dim": sys_obj.dim,
            "n_facts": len(prog.facts),
            "t_cpu": round(sol_cpu.t, 8),
            "t_gpu": round(sol_gpu.t, 8),
            "rel_err": rel_err,
            "cpu_sdp_s": round(t_cpu_sdp, 4),
            "gpu_sdp_s": round(t_gpu_sdp, 4),
            "gpu_cert_s": round(t_gpu_cert, 4),
            "exact_check_ok": ok_chk,
            "parity_ok": row_ok,
        }
        calib_certs[lname] = {"system": ser_system(sys_obj), "cert": ser_cert(cert_gpu)}
        print(f"  [CALIB] {lname:<16} dim={sys_obj.dim:2d} m={len(prog.facts):4d} t_cpu={sol_cpu.t:.6f} t_gpu={sol_gpu.t:.6f} rel_err={rel_err:.2e} cpu={t_cpu_sdp:.3f}s gpu={t_gpu_sdp:.3f}s ok={row_ok}", flush=True)

    # Check 3: 32-ReLU Controller Speedup & Exact Feasibility (cartpole4d, m >= 2000 facts!)
    bundle_cp = load_plant_bundle("cartpole4d")
    step_cp_f = plant_step_float("cartpole4d", bundle_cp["params"])
    pf_cp = [[float(v) for v in r] for r in bundle_cp["p"]]
    t0 = time.perf_counter()
    best_w32 = None
    best_wr32 = 1e9
    for tr_seed in (42, 43, 44):
        cand_w32 = train_mlp_torch_fp64(
            "cartpole4d", bundle_cp["p"], float(bundle_cp["c"]), 32,
            u_clamps=[4.0], with_bias=False, seed=tr_seed, steps=1800, batch=512, effort=0.02, lr=0.015,
        )
        def _pol32(s, w=cand_w32):
            h = [max(sum(wi/2**20 * si for wi, si in zip(row, s)) + bi/2**20, 0.0) for row, bi in zip(w[0], w[1])]
            return [sum(wi/2**20 * hi for wi, hi in zip(row, h)) + bi/2**20 for row, bi in zip(w[2], w[3])]
        d32 = eval_policy_on_ellipsoid(step_cp_f, pf_cp, float(bundle_cp["c"]), _pol32, [4.0], samples=400, seed=tr_seed)
        if d32["worst_ratio"] < best_wr32 and d32["max_u_clamp_frac"] < 0.95:
            best_wr32, best_w32 = d32["worst_ratio"], cand_w32
        if best_wr32 < 0.935:
            break
    w32 = best_w32
    t_train32 = time.perf_counter() - t0
    print(f"  [TRAIN 32-ReLU] best worst_ratio={best_wr32:.5f} in {t_train32:.2f}s", flush=True)
    sys32 = cartpole4d_loop(
        rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=False,
        mlp_weights=w32, name="cartpole4d_relu32",
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cert32 = find_certificate_fast(sys32, backend="torch", device="cuda", iterations=80, aggressive_prune=True)
    torch.cuda.synchronize()
    t_cert32 = time.perf_counter() - t0
    ok32 = check(sys32, cert32)

    # Time the 32-ReLU main SDP specifically on GPU vs 2-iteration CPU timing (extrapolated to 60 iters)!
    reg32 = Region(sys32, seed=0)
    facts32 = circuit_facts(sys32)
    for st in cert32.steps:
        facts32 = apply_step(sys32, facts32, st)
    at32 = lambda label: index(facts32, label)
    terms32 = [("hh", at32("region"))]
    for k, op in enumerate(sys32.ops):
        if op.kind == "relu":
            terms32 += [("ez", at32(f"rt{k}")), ("gg", at32(f"r{k}"), at32("one")), ("gg", at32(f"t{k}"), at32("one"))]
        elif op.kind == "mul":
            terms32.append(("ez", at32(f"w{k}")))
            if any(f.label == f"s{k}sector" for f in facts32):
                terms32.append(("hh", at32(f"s{k}sector")))
        else:
            terms32 += [("gg", at32(f"lo{k}"), at32("one")), ("gg", at32(f"hi{k}"), at32("one")), ("gg", at32(f"lo{k}"), at32(f"hi{k}"))]
    neurons32 = [k for k, op in enumerate(sys32.ops) if op.kind == "relu"]
    sides32 = [(k, at32(f"{s}{k}")) for k in neurons32 for s in "rt"]
    terms32 += [("gg", i, j) for a, (k, i) in enumerate(sides32) for m_i, j in sides32[a + 1 :] if m_i != k]
    tgt32 = main_target(sys32)
    coords32 = sorted(set().union(*map(coordinates, [tgt32] + [candidate_form(sys32, facts32, t) for t in terms32])))
    prog32, _ = build_matrix_program_fast(sys32, reg32, tgt32, facts32, terms32, coords32)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    sol32_gpu = solve_batch([prog32], backend="torch", device="cuda", iterations=60)[0]
    torch.cuda.synchronize()
    t_gpu32_sdp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = solve_cpu(prog32, iterations=1)
    t_cpu32_1iter = time.perf_counter() - t0
    cpu32_est_60 = t_cpu32_1iter * max(1, sol32_gpu.iterations)
    speedup32 = cpu32_est_60 / max(1e-6, t_gpu32_sdp)
    check3_ok = bool(ok32 and len(prog32.facts) >= 2000 and t_gpu32_sdp <= 30.0 and speedup32 >= 10.0)
    print(f"[PILOT CHECK 3] 32-ReLU dim={sys32.dim} m={len(prog32.facts)} train={t_train32:.2f}s gpu_sdp={t_gpu32_sdp:.3f}s ({sol32_gpu.iterations} it) cpu_1iter={t_cpu32_1iter:.2f}s est_speedup={speedup32:.1f}x cert_total={t_cert32:.2f}s ok={check3_ok} pruned_main_terms={len(cert32.main.terms)}", flush=True)

    # Check 4: Batched Throughput (B = 24 simultaneous SDPs across safety rows of quadrotor3d12d)
    q12 = calib_systems["quadrotor3d12d"]
    reg12 = Region(q12, seed=0)
    facts12 = circuit_facts(q12)
    cert12 = find_certificate_fast(q12, backend="torch", device="cuda")
    for st in cert12.steps:
        facts12 = apply_step(q12, facts12, st)
    at12 = lambda label: index(facts12, label)
    one12 = unit(q12.one)
    base12 = [("hh", at12("region"))]
    for k, op in enumerate(q12.ops):
        if op.kind == "relu":
            base12 += [("ez", at12(f"rt{k}")), ("gg", at12(f"r{k}"), at12("one")), ("gg", at12(f"t{k}"), at12("one"))]
        elif op.kind == "mul":
            base12.append(("ez", at12(f"w{k}")))
            if any(f.label == f"s{k}sector" for f in facts12):
                base12.append(("hh", at12(f"s{k}sector")))
    batch_progs = []
    for row in q12.safe[:24]:
        t_r = sym(row, one12)
        c_r = sorted(set().union(*map(coordinates, [t_r] + [candidate_form(q12, facts12, tm) for tm in base12])))
        p_r, _ = build_matrix_program_fast(q12, reg12, t_r, facts12, base12, c_r)
        batch_progs.append(p_r)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    bsols = solve_batch(batch_progs, backend="torch", device="cuda", iterations=60)
    torch.cuda.synchronize()
    t_batch24 = time.perf_counter() - t0
    batch24_ok_cnt = sum(1 for s in bsols if s.t > 0)
    check4_ok = bool(len(batch_progs) == 24 and batch24_ok_cnt == 24 and t_batch24 <= 10.0)
    print(f"[PILOT CHECK 4] Batch B=24 quadrotor3d12d safety SDPs: {batch24_ok_cnt}/24 positive in {t_batch24:.3f}s ok={check4_ok}", flush=True)

    pilot_go = bool(check1_ok and check2_ok and check3_ok and check4_ok)
    wall_s = round(time.perf_counter() - t_start, 2)
    result = {
        "schema": "physproof-gpu2-pilot-result/v1",
        "kernel_authority": 0,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "pilot_go": pilot_go,
        "verdict": "GO" if pilot_go else "STOP",
        "wall_s": wall_s,
        "check1_fp64_lock": {"ok": check1_ok, "neg_tests": neg_tests},
        "check2_calibration_parity": {"ok": check2_ok, "loops": calib_results},
        "check3_relu32": {
            "ok": check3_ok,
            "dim": sys32.dim,
            "n_facts": len(prog32.facts),
            "train_s": round(t_train32, 3),
            "gpu_sdp_s": round(t_gpu32_sdp, 4),
            "gpu_sdp_iters": sol32_gpu.iterations,
            "gpu_margin_t": round(sol32_gpu.t, 8),
            "cpu_1iter_s": round(t_cpu32_1iter, 3),
            "cpu_est_full_s": round(cpu32_est_60, 2),
            "speedup_x": round(speedup32, 1),
            "gpu_cert_total_s": round(t_cert32, 3),
            "pruned_main_terms": len(cert32.main.terms),
            "exact_check_ok": ok32,
        },
        "check4_batch24": {
            "ok": check4_ok,
            "batch_size": len(batch_progs),
            "feasible_count": batch24_ok_cnt,
            "gpu_batch_s": round(t_batch24, 4),
        },
    }
    # Store bulky exact integer certificates in R6_CHECKPOINT_PATH (downloaded & SHA-256 verified by R6GpuQueue)
    # so the spend-ledger receipt at R6_RESULT_PATH stays compact and human-readable.
    calib_certs["cartpole4d_relu32"] = {"system": ser_system(sys32), "cert": ser_cert(cert32)}
    cp_path = Path(os.environ.get("R6_CHECKPOINT_PATH", "/content/r6_checkpoint.json"))
    cp_path.write_text(json.dumps({"certificates": calib_certs}), encoding="utf-8")
    result["certificate_keys"] = sorted(calib_certs.keys())
    result["certificates_saved_in_checkpoint"] = True
    res_path = Path(os.environ.get("R6_RESULT_PATH", "/content/r6_result.json"))
    res_path.write_text(json.dumps(result), encoding="utf-8")
    print(f"[PILOT DONE] verdict={result['verdict']} wall_s={wall_s}", flush=True)

if __name__ == "__main__":
    main()
'''
    src = header + body
    return src, hashlib.sha256(src.encode("utf-8")).hexdigest()
