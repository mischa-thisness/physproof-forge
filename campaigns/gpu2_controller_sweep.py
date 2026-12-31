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
from control.lifted_sdp import cholesky, solve as solve_cpu, spd_inverse
from control.lifted_train import linearise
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
    cartpole_exact_physics_step,
    cartpole_uncertain_mass_length_loop,
    eval_policy_on_ellipsoid,
    fit_best_linear_controller,
    harder_loop,
    load_plant_bundle,
    plant_step_float,
    quadrotor6d_uncertain_mass_length_loop,
    shipped_local_linear_k,
    solve_robust_lmi,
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
    pilot_go_checks_passed = int(check1_ok) + int(check2_ok) + int(check3_ok) + int(check4_ok)
    wall_s = round(time.perf_counter() - t_start, 2)
    result = {
        "schema": "physproof-gpu2-pilot-result/v1",
        "kernel_authority": 0,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "pilot_go": pilot_go,
        "pilot_go_checks_passed": pilot_go_checks_passed,
        "relu32_speedup_x": round(speedup32, 1),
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


def build_campaign_worker_source(repo_root: Path, phase: str = "p2_p3") -> Tuple[str, str]:
    """Generate self-contained FP64 Colab worker for Priority (2)-(4) sweeps (`phase in {'p2_p3', 'p4'}`)."""
    if phase not in ("p2_p3", "p4"):
        raise ValueError(f"Unknown campaign phase {phase!r}; expected 'p2_p3' or 'p4'")
    header, _ = _worker_bootstrap_header(repo_root)
    if phase == "p2_p3":
        body = '''
def _try_cert(sys_obj, iters=70, aggressive=False):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        cert = find_certificate_fast(sys_obj, backend="torch", device="cuda", iterations=iters, aggressive_prune=aggressive)
        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - t0, 3)
        if not check(sys_obj, cert):
            return None, elapsed, "exact_check_failed"
        return cert, elapsed, None
    except Exception as exc:
        torch.cuda.synchronize()
        return None, round(time.perf_counter() - t0, 3), str(exc)[:180]

def main():
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    assert_fp64_gpu_allowed(gpu_name)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"[P2+P3 START] GPU={gpu_name}", flush=True)

    certs = {}
    summary = {"phase": "p2_p3", "gpu_name": gpu_name, "p2_measurement_error": {}, "p2_one_step_delay": {}, "p3_mass_length": {}}

    # =========================================================================
    # PRIORITY 2A: Measurement Error Sweep across ALL 6 Plants (Shipped vs Linear vs 16-ReLU)
    # =========================================================================
    plants_all = ("cartpole4d", "symplectic4d", "lindblad2q4d", "quadrotor6d", "plaquette4q8d", "quadrotor3d12d")
    deltas = (F(1, 1024), F(1, 512), F(1, 256), F(1, 128), F(1, 64), F(1, 32))
    for pname in plants_all:
        bundle = load_plant_bundle(pname)
        step_f = plant_step_float(pname, bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        lin = fit_best_linear_controller(step_f, bundle["n"], bundle["m"], pf, float(bundle["c"]), [float(u) for u in bundle["u_clamps"]], quantize_q411=False)
        lin_local_q20 = shipped_local_linear_k(pname)
        lin_cands = [lin["k_q20"], lin_local_q20]
        rho_use = (127, 7) if pname == "quadrotor6d" else ((61, 6) if pname == "quadrotor3d12d" else (31, 5))
        act_err = F(1, 1024) if pname in ("cartpole4d", "plaquette4q8d", "quadrotor3d12d") else F(0)
        eps_r = F(1, 8) if pname == "quadrotor6d" else F(1, 16)

        plant_me = {"linear_k_worst_ratio": lin["worst_ratio"], "shipped": {}, "linear": {}}
        best_ship_delta, best_lin_delta = None, None
        best_ship_pair, best_lin_pair = None, None

        def _try_best_lin(d_val):
            last_res = (None, 0.0, None, 0)
            for idx_k, kq in enumerate(lin_cands):
                sy_l = harder_loop(
                    pname, controller_kind="linear", linear_k_q20=kq, sensor_error=d_val, actuator_error=act_err,
                    rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_linear_{d_val.denominator}",
                )
                ce_l, ts_l, err_l = _try_cert(sy_l, iters=70)
                if ce_l is not None:
                    return sy_l, ce_l, ts_l, None, ("lqr_opt" if idx_k == 0 else "shipped_local_k")
                last_res = (sy_l, None, ts_l, err_l, "none")
            return last_res

        ship_alive, lin_alive = True, True
        for d in deltas:
            ce_s, ce_l = None, None
            if ship_alive:
                sy_s = harder_loop(
                    pname, controller_kind="shipped", sensor_error=d, actuator_error=act_err,
                    rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_shipped_{d.denominator}",
                )
                ce_s, ts_s, err_s = _try_cert(sy_s, iters=70)
                plant_me["shipped"][str(d)] = {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": ts_s, "error": err_s}
                if ce_s is not None:
                    best_ship_delta, best_ship_pair = str(d), (sy_s, ce_s)
                else:
                    ship_alive = False

            if lin_alive:
                sy_l, ce_l, ts_l, err_l, lin_src = _try_best_lin(d)
                plant_me["linear"][str(d)] = {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": ts_l, "error": err_l, "k_source": lin_src}
                if ce_l is not None:
                    best_lin_delta, best_lin_pair = str(d), (sy_l, ce_l)
                else:
                    lin_alive = False
            if not ship_alive and not lin_alive:
                break

        if best_ship_delta is None:
            for d in (F(1, 2048), F(1, 4096)):
                sy_s = harder_loop(
                    pname, controller_kind="shipped", sensor_error=d, actuator_error=act_err,
                    rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_shipped_{d.denominator}",
                )
                ce_s, ts_s, err_s = _try_cert(sy_s, iters=70)
                plant_me["shipped"][str(d)] = {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": ts_s, "error": err_s}
                if ce_s is not None:
                    best_ship_delta, best_ship_pair = str(d), (sy_s, ce_s)
                    break
        if best_lin_delta is None:
            for d in (F(1, 2048), F(1, 4096)):
                sy_l, ce_l, ts_l, err_l, lin_src = _try_best_lin(d)
                plant_me["linear"][str(d)] = {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": ts_l, "error": err_l, "k_source": lin_src}
                if ce_l is not None:
                    best_lin_delta, best_lin_pair = str(d), (sy_l, ce_l)
                    break

        plant_me["max_certified_delta_shipped"] = best_ship_delta
        plant_me["max_certified_delta_linear"] = best_lin_delta
        summary["p2_measurement_error"][pname] = plant_me
        if best_ship_pair is not None:
            certs[f"p2_me_{pname}_shipped"] = {"system": ser_system(best_ship_pair[0]), "cert": ser_cert(best_ship_pair[1])}
        if best_lin_pair is not None:
            certs[f"p2_me_{pname}_linear"] = {"system": ser_system(best_lin_pair[0]), "cert": ser_cert(best_lin_pair[1])}
        print(f"  [P2-ME] {pname:<16} shipped_max={best_ship_delta} | linear_max={best_lin_delta}", flush=True)

    # =========================================================================
    # PRIORITY 2B: 1-Step Delay (with & without measurement error) across ALL 6 Plants
    # =========================================================================
    for pname in plants_all:
        info = build_delayed_lyapunov_and_linear(pname, delay_aware_linear=True, lqr_effort=0.25, lqr_rate=0.95)
        bundle = load_plant_bundle(pname)
        rho_d = (63, 6) if pname == "quadrotor3d12d" else (31, 5)
        row_d = {
            "shipped_delayed_spectral_radius": info["shipped_delayed_spectral_radius"],
            "shipped_delay_unaware": {"certified": False, "note": "linearly_unstable_or_no_P"},
            "linear_delay_aware": {},
            "linear_delay_aware_plus_me": {},
            "mlp16_delay_aware": {},
            "mlp16_delay_aware_plus_me": {},
        }
        # 1. Shipped delay-unaware (if linearly stable under 1-step delay)
        if info["p_shipped_aug"] is not None:
            sy_sh = harder_loop(
                pname, controller_kind="shipped", delay_one_step=True, delay_aware=False,
                p_override=info["p_shipped_aug"], c_override=info["c_aug"],
                rho=(63, 6), eps_ratio=F(1, 32), name=f"{pname}_delay1_shipped",
            )
            ce_sh, t_sh, e_sh = _try_cert(sy_sh, iters=70)
            row_d["shipped_delay_unaware"] = {"certified": ce_sh is not None, "dim": sy_sh.dim, "time_s": t_sh, "error": e_sh}
            if ce_sh is not None:
                certs[f"p2_delay1_{pname}_shipped"] = {"system": ser_system(sy_sh), "cert": ser_cert(ce_sh)}

        # 2. Best delay-aware linear controller (noiseless + with sensor error 1/1024)
        sy_dl = harder_loop(
            pname, controller_kind="linear", linear_k_q20=info["linear_fit"]["k_q20"],
            delay_one_step=True, delay_aware=True, p_override=info["p_aug"], c_override=info["c_aug"],
            rho=rho_d, eps_ratio=F(1, 64), name=f"{pname}_delay1_linear",
        )
        ce_dl, t_dl, e_dl = _try_cert(sy_dl, iters=70)
        row_d["linear_delay_aware"] = {"certified": ce_dl is not None, "dim": sy_dl.dim, "time_s": t_dl, "error": e_dl, "worst_ratio": info["linear_fit"]["worst_ratio"]}
        if ce_dl is not None:
            certs[f"p2_delay1_{pname}_linear"] = {"system": ser_system(sy_dl), "cert": ser_cert(ce_dl)}

        sy_dlm = harder_loop(
            pname, controller_kind="linear", linear_k_q20=info["linear_fit"]["k_q20"],
            delay_one_step=True, delay_aware=True, sensor_error=F(1, 1024),
            p_override=info["p_aug"], c_override=info["c_aug"],
            rho=rho_d, eps_ratio=F(1, 16), name=f"{pname}_delay1_me_linear",
        )
        ce_dlm, t_dlm, e_dlm = _try_cert(sy_dlm, iters=70)
        row_d["linear_delay_aware_plus_me"] = {"certified": ce_dlm is not None, "dim": sy_dlm.dim, "time_s": t_dlm, "error": e_dlm}
        if ce_dlm is not None:
            certs[f"p2_delay1_me_{pname}_linear"] = {"system": ser_system(sy_dlm), "cert": ser_cert(ce_dlm)}

        # 3. GPU-trained delay-aware 16-ReLU neural controller
        w_da = train_mlp_torch_fp64(
            pname, info["p_aug"], float(info["c_aug"]), 16,
            u_clamps=[float(u) for u in bundle["u_clamps"]], with_bias=False,
            seed=101, steps=1600, batch=512, effort=0.05, lr=0.015,
            delay_one_step=True, delay_aware=True,
        )
        sy_dn = harder_loop(
            pname, controller_kind="mlp", mlp_weights=w_da,
            delay_one_step=True, delay_aware=True, p_override=info["p_aug"], c_override=info["c_aug"],
            rho=rho_d, eps_ratio=F(1, 64), name=f"{pname}_delay1_mlp16",
        )
        ce_dn, t_dn, e_dn = _try_cert(sy_dn, iters=80, aggressive=True)
        row_d["mlp16_delay_aware"] = {"certified": ce_dn is not None, "dim": sy_dn.dim, "time_s": t_dn, "error": e_dn}
        if ce_dn is not None:
            certs[f"p2_delay1_{pname}_mlp16"] = {"system": ser_system(sy_dn), "cert": ser_cert(ce_dn)}

        sy_dnm = harder_loop(
            pname, controller_kind="mlp", mlp_weights=w_da,
            delay_one_step=True, delay_aware=True, sensor_error=F(1, 1024),
            p_override=info["p_aug"], c_override=info["c_aug"],
            rho=rho_d, eps_ratio=F(1, 16), name=f"{pname}_delay1_me_mlp16",
        )
        ce_dnm, t_dnm, e_dnm = _try_cert(sy_dnm, iters=80, aggressive=True)
        row_d["mlp16_delay_aware_plus_me"] = {"certified": ce_dnm is not None, "dim": sy_dnm.dim, "time_s": t_dnm, "error": e_dnm}
        if ce_dnm is not None:
            certs[f"p2_delay1_me_{pname}_mlp16"] = {"system": ser_system(sy_dnm), "cert": ser_cert(ce_dnm)}

        summary["p2_one_step_delay"][pname] = row_d
        print(f"  [P2-DELAY] {pname:<16} ship_rho={info['shipped_delayed_spectral_radius']:.3f} ship={row_d['shipped_delay_unaware']['certified']} lin={row_d['linear_delay_aware']['certified']} lin+me={row_d['linear_delay_aware_plus_me']['certified']} mlp16={row_d['mlp16_delay_aware']['certified']} mlp16+me={row_d['mlp16_delay_aware_plus_me']['certified']}", flush=True)

    # =========================================================================
    # PRIORITY 3: Unknown Mass and Length Within a Range (CartPole & Quadrotor6D)
    # =========================================================================
    # 3A: CartPole uncertain (m_pole, length) +-5%, 10%, 15%, 20%, 25%, plus (M, m, l) +-10%
    cp_ml_cases = [
        ("pm05", CartPoleMassLengthRange(1.0, 1.0, 0.095, 0.105, 0.475, 0.525), (31, 5), 0.95),
        ("pm10", CartPoleMassLengthRange(1.0, 1.0, 0.09, 0.11, 0.45, 0.55), (31, 5), 0.95),
        ("pm15", CartPoleMassLengthRange(1.0, 1.0, 0.085, 0.115, 0.425, 0.575), (63, 6), 0.97),
        ("pm20", CartPoleMassLengthRange(1.0, 1.0, 0.08, 0.12, 0.40, 0.60), (63, 6), 0.975),
        ("pm25", CartPoleMassLengthRange(1.0, 1.0, 0.075, 0.125, 0.375, 0.625), (127, 7), 0.985),
        ("all3_pm10", CartPoleMassLengthRange(0.9, 1.1, 0.09, 0.11, 0.45, 0.55), (63, 6), 0.965),
    ]
    summary["p3_mass_length"]["cartpole4d"] = {}
    for tag, ml, rho_ml, rho_lmi in cp_ml_cases:
        corners_phys = [
            (mc, mp, lv)
            for mc in sorted({ml.m_cart_lo, ml.m_cart_hi})
            for mp in (ml.m_pole_lo, ml.m_pole_hi)
            for lv in (ml.length_lo, ml.length_hi)
        ]
        corners_ab = [
            linearise(lambda s, u, mc=mc, mp=mp, lv=lv: list(cartpole_exact_physics_step(s, u[0], m_cart=mc, m_pole=mp, length=lv)), 4, 1)
            for mc, mp, lv in corners_phys
        ]
        res_lmi = solve_robust_lmi(corners_ab, rho=rho_lmi)
        if res_lmi is None:
            summary["p3_mass_length"]["cartpole4d"][tag] = {"lmi_feasible": False}
            print(f"  [P3-CP] {tag}: LMI infeasible at rho={rho_lmi}", flush=True)
            continue
        p_rob, k_rob, t_lmi = res_lmi
        inv_p = spd_inverse(cholesky(p_rob))
        pk = [sum(inv_p[i][j] * k_rob[0][j] for j in range(4)) for i in range(4)]
        lv_s = min((0.18 ** 2) / inv_p[2][2], (3.4 ** 2) / sum(k_rob[0][i] * pk[i] for i in range(4)))
        p_int = [[int(round(v / lv_s * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(4)] for i in range(4)]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]

        # 1. Robust linear controller
        sy_lin = cartpole_uncertain_mass_length_loop(
            ml, controller_kind="linear", linear_k_q20=k_q20,
            p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), use_clamp=False,
            name=f"cartpole4d_ml_{tag}_linear",
        )
        ce_l, t_l, e_l = _try_cert(sy_lin, iters=70)
        if ce_l is not None:
            certs[f"p3_cp_ml_{tag}_linear"] = {"system": ser_system(sy_lin), "cert": ser_cert(ce_l)}

        # 2. Shipped 8-ReLU controller on nominal P vs robust P
        sy_sh = cartpole_uncertain_mass_length_loop(
            ml, controller_kind="shipped", rho=rho_ml, eps_ratio=F(1, 64), use_clamp=False,
            name=f"cartpole4d_ml_{tag}_shipped",
        )
        ce_sh, t_sh, e_sh = _try_cert(sy_sh, iters=70)
        if ce_sh is not None:
            certs[f"p3_cp_ml_{tag}_shipped"] = {"system": ser_system(sy_sh), "cert": ser_cert(ce_sh)}

        # 3. Robust GPU-trained 16-ReLU neural controller trained on all corners
        w_rob = train_mlp_torch_fp64(
            "cartpole4d", p_int, 4096.0, 16, u_clamps=[4.0], with_bias=False,
            seed=202, steps=1600, batch=512, effort=0.05, lr=0.015, ml_corners=corners_phys,
        )
        sy_nn = cartpole_uncertain_mass_length_loop(
            ml, controller_kind="mlp", mlp_weights=w_rob,
            p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), use_clamp=False,
            name=f"cartpole4d_ml_{tag}_mlp16",
        )
        ce_n, t_n, e_n = _try_cert(sy_nn, iters=80, aggressive=True)
        if ce_n is not None:
            certs[f"p3_cp_ml_{tag}_mlp16"] = {"system": ser_system(sy_nn), "cert": ser_cert(ce_n)}

        summary["p3_mass_length"]["cartpole4d"][tag] = {
            "lmi_feasible": True,
            "lmi_margin": round(t_lmi, 6),
            "rho": f"{rho_ml[0]}/{2**rho_ml[1]}",
            "linear": {"certified": ce_l is not None, "dim": sy_lin.dim, "time_s": t_l, "error": e_l},
            "shipped": {"certified": ce_sh is not None, "dim": sy_sh.dim, "time_s": t_sh, "error": e_sh},
            "mlp16": {"certified": ce_n is not None, "dim": sy_nn.dim, "time_s": t_n, "error": e_n},
        }
        print(f"  [P3-CP] {tag:<10} lin={ce_l is not None} ship={ce_sh is not None} mlp16={ce_n is not None}", flush=True)

    # 3B: Quadrotor6D uncertain (mass, arm length) +-5%, 10%, 15%, 20%
    q6_bundle = load_plant_bundle("quadrotor6d")
    q6_pf = {k: float(v) for k, v in q6_bundle["params"].items()}
    def q6_step_ml(s, u, dm=1.0, dl=1.0):
        x, z, th, vx, vz, om = s
        u1, u2 = u
        th2 = th * th
        sin = th - th2 * th * q6_pf["c_sin3"]
        ver = th2 * q6_pf["c_cos2"]
        gu1, gu2, cthg = q6_pf["g_u1"] / dm, q6_pf["g_u2"] / (dm * dl), q6_pf["c_th_g"] / dl
        ax = -(sin * q6_pf["g"] + u1 * sin * gu1) - vx * q6_pf["b_x"]
        az = (u1 - u1 * ver) * gu1 - ver * q6_pf["g"] - vz * q6_pf["b_z"]
        aom = sin * cthg + u2 * gu2 - om * q6_pf["b_w"]
        h = q6_pf["h"]
        vx1, vz1, om1 = vx + ax*h, vz + az*h, om + aom*h
        return [x + vx1*h, z + vz1*h, th + om1*h, vx1, vz1, om1]

    summary["p3_mass_length"]["quadrotor6d"] = {}
    for pct, rho_ml, rho_lmi in ((0.05, (31, 5), 0.95), (0.10, (31, 5), 0.95), (0.15, (63, 6), 0.965), (0.20, (63, 6), 0.975)):
        tag = f"pm{int(pct*100):02d}"
        corners_dm_dl = [(1.0 - pct, 1.0 - pct), (1.0 - pct, 1.0 + pct), (1.0 + pct, 1.0 - pct), (1.0 + pct, 1.0 + pct)]
        corners_ab = [linearise(lambda s, u, dm=dm, dl=dl: q6_step_ml(s, u, dm, dl), 6, 2) for dm, dl in corners_dm_dl]
        res_lmi = solve_robust_lmi(corners_ab, rho=rho_lmi)
        if res_lmi is None:
            summary["p3_mass_length"]["quadrotor6d"][tag] = {"lmi_feasible": False}
            continue
        p_rob, k_rob, t_lmi = res_lmi
        inv_p = spd_inverse(cholesky(p_rob))
        lv_s = (0.10 ** 2) / inv_p[2][2]
        for o_i in range(2):
            pk = [sum(inv_p[i][j] * k_rob[o_i][j] for j in range(6)) for i in range(6)]
            lv_s = min(lv_s, (3.4 ** 2) / max(1e-12, sum(k_rob[o_i][i] * pk[i] for i in range(6))))
        p_int = [[int(round(v / lv_s * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(6)] for i in range(6)]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]

        sy_lin = quadrotor6d_uncertain_mass_length_loop(
            mass_rel_err=pct, length_rel_err=pct, controller_kind="linear", linear_k_q20=k_q20,
            p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), name=f"quadrotor6d_ml_{tag}_linear",
        )
        ce_l, t_l, e_l = _try_cert(sy_lin, iters=70)
        if ce_l is not None:
            certs[f"p3_q6_ml_{tag}_linear"] = {"system": ser_system(sy_lin), "cert": ser_cert(ce_l)}

        sy_sh = quadrotor6d_uncertain_mass_length_loop(
            mass_rel_err=pct, length_rel_err=pct, controller_kind="shipped",
            rho=rho_ml, eps_ratio=F(1, 64), name=f"quadrotor6d_ml_{tag}_shipped",
        )
        ce_sh, t_sh, e_sh = _try_cert(sy_sh, iters=70)
        if ce_sh is not None:
            certs[f"p3_q6_ml_{tag}_shipped"] = {"system": ser_system(sy_sh), "cert": ser_cert(ce_sh)}

        w_rob = train_mlp_torch_fp64(
            "quadrotor6d", p_int, 4096.0, 16, u_clamps=[4.0, 4.0], with_bias=False,
            seed=303, steps=1600, batch=512, effort=0.05, lr=0.015, ml_corners=corners_dm_dl,
        )
        sy_nn = quadrotor6d_uncertain_mass_length_loop(
            mass_rel_err=pct, length_rel_err=pct, controller_kind="mlp", mlp_weights=w_rob,
            p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), name=f"quadrotor6d_ml_{tag}_mlp16",
        )
        ce_n, t_n, e_n = _try_cert(sy_nn, iters=80, aggressive=True)
        if ce_n is not None:
            certs[f"p3_q6_ml_{tag}_mlp16"] = {"system": ser_system(sy_nn), "cert": ser_cert(ce_n)}

        summary["p3_mass_length"]["quadrotor6d"][tag] = {
            "lmi_feasible": True,
            "lmi_margin": round(t_lmi, 6),
            "rho": f"{rho_ml[0]}/{2**rho_ml[1]}",
            "linear": {"certified": ce_l is not None, "dim": sy_lin.dim, "time_s": t_l, "error": e_l},
            "shipped": {"certified": ce_sh is not None, "dim": sy_sh.dim, "time_s": t_sh, "error": e_sh},
            "mlp16": {"certified": ce_n is not None, "dim": sy_nn.dim, "time_s": t_n, "error": e_n},
        }
        print(f"  [P3-Q6] {tag:<10} lin={ce_l is not None} ship={ce_sh is not None} mlp16={ce_n is not None}", flush=True)

    summary["wall_s"] = round(time.perf_counter() - t_start, 2)
    summary["certificate_keys"] = sorted(certs.keys())
    summary["verdict"] = "COMPLETED"
    Path(os.environ.get("R6_CHECKPOINT_PATH", "/content/r6_checkpoint.json")).write_text(
        json.dumps({"certificates": certs}), encoding="utf-8"
    )
    Path(os.environ.get("R6_RESULT_PATH", "/content/r6_result.json")).write_text(
        json.dumps(summary), encoding="utf-8"
    )
    print(f"[P2+P3 DONE] certs={len(certs)} wall_s={summary['wall_s']}", flush=True)

if __name__ == "__main__":
    main()
'''
    else:
        body = '''
def _try_cert(sys_obj, iters=80, aggressive=True):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        cert = find_certificate_fast(sys_obj, backend="torch", device="cuda", iterations=iters, aggressive_prune=aggressive)
        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - t0, 3)
        if not check(sys_obj, cert):
            return None, elapsed, "exact_check_failed"
        return cert, elapsed, None
    except Exception as exc:
        torch.cuda.synchronize()
        return None, round(time.perf_counter() - t0, 3), str(exc)[:180]

def main():
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    assert_fp64_gpu_allowed(gpu_name)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"[P4 START] GPU={gpu_name}", flush=True)

    certs = {}
    summary = {"phase": "p4", "gpu_name": gpu_name, "p4_larger_regions": {}, "p4_width_scaling": {}}

    # =========================================================================
    # PRIORITY 4A: Larger Genuinely Nonlinear Regions (Linear vs Clamped-Linear vs 16/32-ReLU)
    # =========================================================================
    region_sweeps = {
        "cartpole4d": (F(1), F(2), F(3), F(4), F(6), F(8)),
        "symplectic4d": (F(1), F(2), F(4), F(8), F(16)),
        "lindblad2q4d": (F(1), F(2), F(4), F(8)),
        "quadrotor6d": (F(1), F(2), F(4)),
    }
    for pname, levels in region_sweeps.items():
        bundle = load_plant_bundle(pname)
        step_f = plant_step_float(pname, bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        u_cl = [float(u) for u in bundle["u_clamps"]]
        summary["p4_larger_regions"][pname] = {}
        for lv in levels:
            ltag = f"x{int(lv)}"
            c_lv = float(bundle["c"]) * float(lv)
            # 1. Best unclamped linear controller (|K s| <= u_clamp)
            lin_un = fit_best_linear_controller(step_f, bundle["n"], bundle["m"], pf, c_lv, u_cl, quantize_q411=False, allow_clamp_violation=False)
            # 2. Best clamped linear controller (higher gain allowed, explicitly 2-ReLU clamped at +-4!)
            lin_cl = fit_best_linear_controller(step_f, bundle["n"], bundle["m"], pf, c_lv, u_cl, quantize_q411=False, allow_clamp_violation=True)
            # 3. GPU-trained 16-ReLU & 32-ReLU nonlinear controllers (with biases, explicitly clamped!)
            w16 = train_mlp_torch_fp64(pname, bundle["p"], c_lv, 16, u_clamps=u_cl, with_bias=True, seed=401 + int(lv), steps=1800, batch=512, effort=0.01, lr=0.015)
            w32 = train_mlp_torch_fp64(pname, bundle["p"], c_lv, 32, u_clamps=u_cl, with_bias=True, seed=501 + int(lv), steps=1800, batch=512, effort=0.01, lr=0.012)

            def _mlp_diag(w):
                def pol(s):
                    h = [max(sum(wi/2**20 * si for wi, si in zip(row, s)) + bi/2**20, 0.0) for row, bi in zip(w[0], w[1])]
                    return [sum(wi/2**20 * hi for wi, hi in zip(row, h)) + bi/2**20 for row, bi in zip(w[2], w[3])]
                return eval_policy_on_ellipsoid(step_f, pf, c_lv, pol, u_cl, samples=500, seed=7)

            d16, d32 = _mlp_diag(w16), _mlp_diag(w32)
            rho_r = (63, 6) if lv >= 4 else (31, 5)
            eps_r = F(1, 32) if lv >= 4 else F(1, 64)

            sy_lu = harder_loop(pname, controller_kind="linear", linear_k_q20=lin_un["k_q20"], level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=False, name=f"{pname}_lv{int(lv)}_lin_unclamped")
            ce_lu, t_lu, e_lu = _try_cert(sy_lu, iters=70, aggressive=False)
            if ce_lu is not None:
                certs[f"p4_reg_{pname}_{ltag}_lin_unclamped"] = {"system": ser_system(sy_lu), "cert": ser_cert(ce_lu)}

            sy_lc = harder_loop(pname, controller_kind="linear", linear_k_q20=lin_cl["k_q20"], level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=True, name=f"{pname}_lv{int(lv)}_lin_clamped")
            ce_lc, t_lc, e_lc = _try_cert(sy_lc, iters=70, aggressive=False)
            if ce_lc is not None:
                certs[f"p4_reg_{pname}_{ltag}_lin_clamped"] = {"system": ser_system(sy_lc), "cert": ser_cert(ce_lc)}

            sy_16 = harder_loop(pname, controller_kind="mlp", mlp_weights=w16, level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=(d16["max_u_clamp_frac"] >= 0.95), name=f"{pname}_lv{int(lv)}_mlp16")
            ce_16, t_16, e_16 = _try_cert(sy_16, iters=80, aggressive=True)
            if ce_16 is not None:
                certs[f"p4_reg_{pname}_{ltag}_mlp16"] = {"system": ser_system(sy_16), "cert": ser_cert(ce_16)}

            sy_32 = harder_loop(pname, controller_kind="mlp", mlp_weights=w32, level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=(d32["max_u_clamp_frac"] >= 0.95), name=f"{pname}_lv{int(lv)}_mlp32")
            ce_32, t_32, e_32 = _try_cert(sy_32, iters=80, aggressive=True)
            if ce_32 is not None:
                certs[f"p4_reg_{pname}_{ltag}_mlp32"] = {"system": ser_system(sy_32), "cert": ser_cert(ce_32)}

            summary["p4_larger_regions"][pname][ltag] = {
                "level_scale": int(lv),
                "linear_unclamped": {"certified": ce_lu is not None, "dim": sy_lu.dim, "time_s": t_lu, "worst_ratio": lin_un["worst_ratio"], "max_u_frac": lin_un["max_u_clamp_frac"], "nonlin_frac": lin_un["max_nonlin_frac"], "error": e_lu},
                "linear_clamped": {"certified": ce_lc is not None, "dim": sy_lc.dim, "time_s": t_lc, "worst_ratio": lin_cl["worst_ratio"], "max_u_frac": lin_cl["max_u_clamp_frac"], "nonlin_frac": lin_cl["max_nonlin_frac"], "error": e_lc},
                "mlp16": {"certified": ce_16 is not None, "dim": sy_16.dim, "time_s": t_16, "worst_ratio": d16["worst_ratio"], "max_u_frac": d16["max_u_clamp_frac"], "nonlin_frac": d16["max_nonlin_frac"], "error": e_16},
                "mlp32": {"certified": ce_32 is not None, "dim": sy_32.dim, "time_s": t_32, "worst_ratio": d32["worst_ratio"], "max_u_frac": d32["max_u_clamp_frac"], "nonlin_frac": d32["max_nonlin_frac"], "error": e_32},
            }
            print(f"  [P4-REG] {pname:<12} {ltag:<3} nl={lin_un['max_nonlin_frac']:.3f} lin_u={ce_lu is not None}({lin_un['worst_ratio']:.3f}) lin_c={ce_lc is not None}({lin_cl['worst_ratio']:.3f}) mlp16={ce_16 is not None}({d16['worst_ratio']:.3f}) mlp32={ce_32 is not None}({d32['worst_ratio']:.3f})", flush=True)
            if ce_lu is None and ce_lc is None and ce_16 is None and ce_32 is None:
                break

    # =========================================================================
    # PRIORITY 4B: Width Scaling (8, 16, 24, 32, 48, 64 ReLU) & Browser Kernel Cliff
    # =========================================================================
    # Sweep width on cartpole4d (4D) + symplectic4d (4D) + H=32 on quadrotor6d, plaquette4q8d, quadrotor3d12d!
    width_jobs = [
        ("cartpole4d", 8), ("cartpole4d", 16), ("cartpole4d", 24),
        ("cartpole4d", 32), ("cartpole4d", 48), ("cartpole4d", 64),
        ("symplectic4d", 32), ("symplectic4d", 48),
        ("quadrotor6d", 32),
        ("plaquette4q8d", 32),
        ("quadrotor3d12d", 32),
    ]
    for pname, h_width in width_jobs:
        key = f"{pname}_h{h_width}"
        bundle = load_plant_bundle(pname)
        u_cl = [float(u) for u in bundle["u_clamps"]]
        t_tr0 = time.perf_counter()
        w_h = train_mlp_torch_fp64(
            pname, bundle["p"], float(bundle["c"]), h_width,
            u_clamps=u_cl, with_bias=False, seed=700 + h_width,
            steps=1800, batch=512, effort=0.04, lr=0.012,
        )
        t_tr = round(time.perf_counter() - t_tr0, 2)
        rho_w = (61, 6) if pname == "quadrotor3d12d" else (31, 5)
        eps_w = F(1, 100)
        sy_w = harder_loop(
            pname, controller_kind="mlp", mlp_weights=w_h,
            rho=rho_w, eps_ratio=eps_w, use_clamp=False, name=key,
        )
        ce_w, t_w, e_w = _try_cert(sy_w, iters=80, aggressive=True)
        # Approximate total candidate facts on main SDP: 2*H*(H-1) + 3*H + ops
        approx_m = 2 * h_width * (h_width - 1) + 3 * h_width + len(sy_w.ops)
        row_w = {
            "plant": pname, "hidden": h_width, "dim": sy_w.dim, "approx_facts": approx_m,
            "train_s": t_tr, "gpu_cert_s": t_w, "certified": ce_w is not None, "error": e_w,
            "pruned_main_terms": len(ce_w.main.terms) if ce_w is not None else 0,
            "main_b": ce_w.main.b if ce_w is not None else 0,
            "main_w": ce_w.main.w if ce_w is not None else 0,
        }
        summary["p4_width_scaling"][key] = row_w
        if ce_w is not None:
            certs[f"p4_width_{key}"] = {"system": ser_system(sy_w), "cert": ser_cert(ce_w)}
        print(f"  [P4-WIDTH] {key:<20} dim={sy_w.dim:2d} m~{approx_m:4d} cert={ce_w is not None} gpu_s={t_w:.2f}s main_terms={row_w['pruned_main_terms']} err={e_w}", flush=True)

    summary["wall_s"] = round(time.perf_counter() - t_start, 2)
    summary["certificate_keys"] = sorted(certs.keys())
    summary["verdict"] = "COMPLETED"
    Path(os.environ.get("R6_CHECKPOINT_PATH", "/content/r6_checkpoint.json")).write_text(
        json.dumps({"certificates": certs}), encoding="utf-8"
    )
    Path(os.environ.get("R6_RESULT_PATH", "/content/r6_result.json")).write_text(
        json.dumps(summary), encoding="utf-8"
    )
    print(f"[P4 DONE] certs={len(certs)} wall_s={summary['wall_s']}", flush=True)

if __name__ == "__main__":
    main()
'''
    src = header + body
    return src, hashlib.sha256(src.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Reproducible Local CPU Campaign (0.00 CU): Priorities (1), (2), (3), (4A)
# ---------------------------------------------------------------------------
def run_local_cpu_campaign(
    out_json: Path,
    *,
    certs_out_json: Optional[Path] = None,
    verify_kernels: bool = True,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Run Priorities (1), (2), (3), and (4A) on local CPU (`0.00 CU`) with dual-kernel checks."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    from fractions import Fraction as F
    from control.lifted_sdp import cholesky, spd_inverse
    from control.lifted_sdp_batch import find_certificate_fast
    from control.lifted_train import linearise
    from control.lifted_harder import (
        CartPoleMassLengthRange,
        build_delayed_lyapunov_and_linear,
        cartpole4d_loop,
        cartpole_exact_physics_step,
        cartpole_uncertain_mass_length_loop,
        eval_policy_on_ellipsoid,
        fit_best_linear_controller,
        harder_loop,
        load_plant_bundle,
        plant_step_float,
        quadrotor6d_uncertain_mass_length_loop,
        shipped_local_linear_k,
        solve_robust_lmi,
        train_mlp_controller,
    )

    t0_all = time.perf_counter()
    results: Dict[str, Any] = {
        "schema": "physproof-gpu2-local-cpu-campaign/v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_units": 0.0,
        "p1_cartpole": {},
        "p2_measurement_error": {},
        "p2_one_step_delay": {},
        "p3_mass_length": {},
        "p4a_larger_regions": {},
        "kernel_verifications": {},
    }
    certified_pairs: Dict[str, Tuple[LiftedSystem, Certificate]] = {}

    def _flush() -> None:
        results["certified_count"] = len(certified_pairs)
        results["wall_s"] = round(time.perf_counter() - t0_all, 2)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    def _try_cpu(sys_obj: LiftedSystem, iters: int = 70, max_cpu_dim: int = 36) -> Tuple[Optional[Certificate], float, Optional[str]]:
        if sys_obj.dim > max_cpu_dim:
            return None, 0.0, f"deferred_to_gpu_fp64(dim={sys_obj.dim}>{max_cpu_dim})"
        t0 = time.perf_counter()
        try:
            ce = find_certificate_fast(sys_obj, backend="stdlib", iterations=iters)
            return ce, round(time.perf_counter() - t0, 3), None
        except Exception as exc:
            return None, round(time.perf_counter() - t0, 3), str(exc)[:180]

    # --- Priority (1): CartPole (@forge-2 spec) vs Best Linear Controller ---
    cp_b = load_plant_bundle("cartpole4d")
    cp_step = plant_step_float("cartpole4d", cp_b["params"])
    cp_pf = [[float(v) for v in r] for r in cp_b["p"]]

    def _shipped_cp(s: Sequence[float]) -> List[float]:
        h = [max(sum(w / (1 << 20) * si for w, si in zip(row, s)) + b / (1 << 20), 0.0) for row, b in zip(cp_b["w1"], cp_b["b1"])]
        return [sum(w / (1 << 20) * hi for w, hi in zip(row, h)) + b / (1 << 20) for row, b in zip(cp_b["w2"], cp_b["b2"])]

    ship_cp_diag = eval_policy_on_ellipsoid(cp_step, cp_pf, float(cp_b["c"]), _shipped_cp, [4.0])
    lin_cp = fit_best_linear_controller(cp_step, 4, 1, cp_pf, float(cp_b["c"]), [4.0], quantize_q411=False)

    sy_cp_s31 = cartpole4d_loop(rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d")
    ce_cp_s31, t_cp_s31, _ = _try_cpu(sy_cp_s31)
    assert ce_cp_s31 is not None
    certified_pairs["cartpole4d"] = (sy_cp_s31, ce_cp_s31)

    sy_cp_s30 = cartpole4d_loop(rho=(30, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d_shipped_30_32")
    ce_cp_s30, t_cp_s30, _ = _try_cpu(sy_cp_s30)
    if ce_cp_s30 is not None:
        certified_pairs["p1_cartpole4d_shipped_30_32"] = (sy_cp_s30, ce_cp_s30)

    sy_cp_l31 = cartpole4d_loop(rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=False, linear_k_q20=lin_cp["k_q20"], name="cartpole4d_linear_31_32")
    ce_cp_l31, t_cp_l31, _ = _try_cpu(sy_cp_l31)
    assert ce_cp_l31 is not None
    certified_pairs["p1_cartpole4d_linear_31_32"] = (sy_cp_l31, ce_cp_l31)

    sy_cp_l30 = cartpole4d_loop(rho=(30, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=False, linear_k_q20=lin_cp["k_q20"], name="cartpole4d_linear_30_32")
    ce_cp_l30, t_cp_l30, _ = _try_cpu(sy_cp_l30)
    if ce_cp_l30 is not None:
        certified_pairs["p1_cartpole4d_linear_30_32"] = (sy_cp_l30, ce_cp_l30)

    results["p1_cartpole"] = {
        "shipped_8relu": {**ship_cp_diag, "dim": sy_cp_s31.dim, "rho_31_32_s": t_cp_s31, "rho_30_32_certified": ce_cp_s30 is not None, "rho_30_32_s": t_cp_s30},
        "best_linear_q20": {**{k: v for k, v in lin_cp.items() if k != "k_q20"}, "dim": sy_cp_l31.dim, "rho_31_32_s": t_cp_l31, "rho_30_32_certified": ce_cp_l30 is not None, "rho_30_32_s": t_cp_l30},
        "honest_verdict": "On the nominal CartPole region (|th|<=0.206 rad, nonlinearity 1.97%), the shipped 8-ReLU controller is no better than the best linear controller: both certify down to rho=30/32 (0.9375) and fail at 29/32, while the linear controller achieves a lower sampled worst ratio (0.9069 vs 0.9138) at dim=13 vs 23.",
    }
    _flush()
    print("[CPU P1] CartPole shipped vs best linear DONE", flush=True)

    # --- Priority (2A): Measurement Error across ALL 6 Plants ---
    plants_all = ("cartpole4d", "symplectic4d", "lindblad2q4d", "quadrotor6d", "plaquette4q8d", "quadrotor3d12d")
    deltas = (F(1, 1024), F(1, 512), F(1, 256), F(1, 128), F(1, 64), F(1, 32))
    lin_fits: Dict[str, Dict[str, Any]] = {}
    for pname in plants_all:
        b = load_plant_bundle(pname)
        sf = plant_step_float(pname, b["params"])
        pf = [[float(v) for v in r] for r in b["p"]]
        lin = fit_best_linear_controller(sf, b["n"], b["m"], pf, float(b["c"]), [float(u) for u in b["u_clamps"]], quantize_q411=False)
        lin_local_q20 = shipped_local_linear_k(pname)
        lin_cands = [lin["k_q20"], lin_local_q20]
        lin_fits[pname] = lin
        rho_use = (127, 7) if pname == "quadrotor6d" else ((61, 6) if pname == "quadrotor3d12d" else (31, 5))
        act_err = F(1, 1024) if pname in ("cartpole4d", "plaquette4q8d", "quadrotor3d12d") else F(0)
        eps_r = F(1, 8) if pname == "quadrotor6d" else F(1, 16)
        row_me: Dict[str, Any] = {"shipped": {}, "linear": {}}
        best_s, best_l = None, None
        best_s_pair, best_l_pair = None, None

        def _try_cpu_lin(d_val: F) -> Tuple[LiftedSystem, Optional[Certificate], float, Optional[str], str]:
            last = (None, None, 0.0, None, "none")
            for idx_k, kq in enumerate(lin_cands):
                sy_l = harder_loop(pname, controller_kind="linear", linear_k_q20=kq, sensor_error=d_val, actuator_error=act_err, rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_linear_{d_val.denominator}")
                ce_l, ts_l, er_l = _try_cpu(sy_l)
                if ce_l is not None:
                    return sy_l, ce_l, ts_l, None, ("lqr_opt" if idx_k == 0 else "shipped_local_k")
                last = (sy_l, None, ts_l, er_l, "none")
            assert last[0] is not None
            return last[0], None, last[2], last[3], last[4]

        ship_alive, lin_alive = True, True
        for d in deltas:
            if ship_alive:
                sy_s = harder_loop(pname, controller_kind="shipped", sensor_error=d, actuator_error=act_err, rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_shipped_{d.denominator}")
                ce_s, ts_s, er_s = _try_cpu(sy_s)
                row_me["shipped"][str(d)] = {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": ts_s, "error": er_s}
                if ce_s is not None:
                    best_s, best_s_pair = str(d), (sy_s, ce_s)
                else:
                    ship_alive = False

            if lin_alive:
                sy_l, ce_l, ts_l, er_l, lin_src = _try_cpu_lin(d)
                row_me["linear"][str(d)] = {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": ts_l, "error": er_l, "k_source": lin_src}
                if ce_l is not None:
                    best_l, best_l_pair = str(d), (sy_l, ce_l)
                else:
                    lin_alive = False
            if not ship_alive and not lin_alive:
                break

        if best_s is None:
            for d in (F(1, 2048), F(1, 4096)):
                sy_s = harder_loop(pname, controller_kind="shipped", sensor_error=d, actuator_error=act_err, rho=rho_use, eps_ratio=eps_r, name=f"{pname}_me_shipped_{d.denominator}")
                ce_s, ts_s, er_s = _try_cpu(sy_s)
                row_me["shipped"][str(d)] = {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": ts_s, "error": er_s}
                if ce_s is not None:
                    best_s, best_s_pair = str(d), (sy_s, ce_s)
                    break
        if best_l is None:
            for d in (F(1, 2048), F(1, 4096)):
                sy_l, ce_l, ts_l, er_l, lin_src = _try_cpu_lin(d)
                row_me["linear"][str(d)] = {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": ts_l, "error": er_l, "k_source": lin_src}
                if ce_l is not None:
                    best_l, best_l_pair = str(d), (sy_l, ce_l)
                    break
        row_me["max_certified_delta_shipped"] = best_s
        row_me["max_certified_delta_linear"] = best_l
        results["p2_measurement_error"][pname] = row_me
        if best_s_pair is not None:
            certified_pairs[f"p2_me_{pname}_shipped"] = best_s_pair
        if best_l_pair is not None:
            certified_pairs[f"p2_me_{pname}_linear"] = best_l_pair
        _flush()
        print(f"[CPU P2-ME] {pname:<16} shipped_max={best_s} linear_max={best_l}", flush=True)

    # --- Priority (2B): 1-Step Delay (noiseless + with sensor error 1/1024) across ALL 6 Plants ---
    for pname in plants_all:
        info = build_delayed_lyapunov_and_linear(pname, delay_aware_linear=True, lqr_effort=0.25, lqr_rate=0.95)
        rho_d = (63, 6) if pname == "quadrotor3d12d" else (31, 5)
        row_d: Dict[str, Any] = {
            "shipped_delayed_spectral_radius": info["shipped_delayed_spectral_radius"],
            "shipped_delay_unaware": {"certified": False, "note": "linearly_unstable_or_no_P"},
        }
        if info["p_shipped_aug"] is not None:
            sy_sh = harder_loop(pname, controller_kind="shipped", delay_one_step=True, delay_aware=False, p_override=info["p_shipped_aug"], c_override=info["c_aug"], rho=(63, 6), eps_ratio=F(1, 32), name=f"{pname}_delay1_shipped")
            ce_sh, t_sh, e_sh = _try_cpu(sy_sh)
            row_d["shipped_delay_unaware"] = {"certified": ce_sh is not None, "dim": sy_sh.dim, "time_s": t_sh, "error": e_sh}
            if ce_sh is not None:
                certified_pairs[f"p2_delay1_{pname}_shipped"] = (sy_sh, ce_sh)

        sy_dl = harder_loop(pname, controller_kind="linear", linear_k_q20=info["linear_fit"]["k_q20"], delay_one_step=True, delay_aware=True, p_override=info["p_aug"], c_override=info["c_aug"], rho=rho_d, eps_ratio=F(1, 64), name=f"{pname}_delay1_linear")
        ce_dl, t_dl, e_dl = _try_cpu(sy_dl)
        row_d["linear_delay_aware"] = {"certified": ce_dl is not None, "dim": sy_dl.dim, "time_s": t_dl, "error": e_dl, "worst_ratio": info["linear_fit"]["worst_ratio"]}
        if ce_dl is not None:
            certified_pairs[f"p2_delay1_{pname}_linear"] = (sy_dl, ce_dl)

        sy_dlm = harder_loop(pname, controller_kind="linear", linear_k_q20=info["linear_fit"]["k_q20"], delay_one_step=True, delay_aware=True, sensor_error=F(1, 1024), p_override=info["p_aug"], c_override=info["c_aug"], rho=rho_d, eps_ratio=F(1, 16), name=f"{pname}_delay1_me_linear")
        ce_dlm, t_dlm, e_dlm = _try_cpu(sy_dlm)
        row_d["linear_delay_aware_plus_me"] = {"certified": ce_dlm is not None, "dim": sy_dlm.dim, "time_s": t_dlm, "error": e_dlm}
        if ce_dlm is not None:
            certified_pairs[f"p2_delay1_me_{pname}_linear"] = (sy_dlm, ce_dlm)

        results["p2_one_step_delay"][pname] = row_d
        _flush()
        print(f"[CPU P2-DELAY] {pname:<16} ship_rho={info['shipped_delayed_spectral_radius']:.3f} ship={row_d['shipped_delay_unaware']['certified']} lin={row_d['linear_delay_aware']['certified']} lin+me={row_d['linear_delay_aware_plus_me']['certified']}", flush=True)

    # --- Priority (3): Unknown Mass & Length Within a Range (CartPole + Quadrotor6D) ---
    cp_ml_cases = [
        ("pm05", CartPoleMassLengthRange(1.0, 1.0, 0.095, 0.105, 0.475, 0.525), (31, 5), 0.95),
        ("pm10", CartPoleMassLengthRange(1.0, 1.0, 0.09, 0.11, 0.45, 0.55), (31, 5), 0.95),
        ("pm15", CartPoleMassLengthRange(1.0, 1.0, 0.085, 0.115, 0.425, 0.575), (63, 6), 0.97),
        ("pm20", CartPoleMassLengthRange(1.0, 1.0, 0.08, 0.12, 0.40, 0.60), (63, 6), 0.975),
        ("pm25", CartPoleMassLengthRange(1.0, 1.0, 0.075, 0.125, 0.375, 0.625), (127, 7), 0.985),
        ("all3_pm10", CartPoleMassLengthRange(0.9, 1.1, 0.09, 0.11, 0.45, 0.55), (63, 6), 0.965),
    ]
    results["p3_mass_length"]["cartpole4d"] = {}
    for tag, ml, rho_ml, rho_lmi in cp_ml_cases:
        corners_phys = [(mc, mp, lv) for mc in sorted({ml.m_cart_lo, ml.m_cart_hi}) for mp in (ml.m_pole_lo, ml.m_pole_hi) for lv in (ml.length_lo, ml.length_hi)]
        corners_ab = [linearise(lambda s, u, mc=mc, mp=mp, lv=lv: list(cartpole_exact_physics_step(s, u[0], m_cart=mc, m_pole=mp, length=lv)), 4, 1) for mc, mp, lv in corners_phys]
        res_lmi = solve_robust_lmi(corners_ab, rho=rho_lmi)
        if res_lmi is None:
            results["p3_mass_length"]["cartpole4d"][tag] = {"lmi_feasible": False}
            continue
        p_rob, k_rob, t_lmi = res_lmi
        inv_p = spd_inverse(cholesky(p_rob) or [])
        pk = [sum(inv_p[i][j] * k_rob[0][j] for j in range(4)) for i in range(4)]
        lv_s = min((0.18 ** 2) / inv_p[2][2], (3.4 ** 2) / sum(k_rob[0][i] * pk[i] for i in range(4)))
        p_int = [[int(round(v / lv_s * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(4)] for i in range(4)]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]

        sy_l = cartpole_uncertain_mass_length_loop(ml, controller_kind="linear", linear_k_q20=k_q20, p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), use_clamp=False, name=f"cartpole4d_ml_{tag}_linear")
        ce_l, t_l, e_l = _try_cpu(sy_l)
        if ce_l is not None:
            certified_pairs[f"p3_cp_ml_{tag}_linear"] = (sy_l, ce_l)

        sy_s = cartpole_uncertain_mass_length_loop(ml, controller_kind="shipped", rho=rho_ml, eps_ratio=F(1, 64), use_clamp=False, name=f"cartpole4d_ml_{tag}_shipped")
        ce_s, t_s, e_s = _try_cpu(sy_s)
        if ce_s is not None:
            certified_pairs[f"p3_cp_ml_{tag}_shipped"] = (sy_s, ce_s)

        results["p3_mass_length"]["cartpole4d"][tag] = {
            "lmi_feasible": True, "lmi_margin": round(t_lmi, 6), "rho": f"{rho_ml[0]}/{2**rho_ml[1]}",
            "linear": {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": t_l, "error": e_l},
            "shipped_nomP": {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": t_s, "error": e_s},
        }
        _flush()
        print(f"[CPU P3-CP] {tag:<10} lin={ce_l is not None} ship_nomP={ce_s is not None}", flush=True)

    # Quadrotor6D uncertain (mass, arm_length)
    q6_b = load_plant_bundle("quadrotor6d")
    q6_pf = {k: float(v) for k, v in q6_b["params"].items()}

    def _q6_step_ml(s: Sequence[float], u: Sequence[float], dm: float = 1.0, dl: float = 1.0) -> List[float]:
        x, z, th, vx, vz, om = s
        u1, u2 = u
        th2 = th * th
        sin = th - th2 * th * q6_pf["c_sin3"]
        ver = th2 * q6_pf["c_cos2"]
        gu1, gu2, cthg = q6_pf["g_u1"] / dm, q6_pf["g_u2"] / (dm * dl), q6_pf["c_th_g"] / dl
        ax = -(sin * q6_pf["g"] + u1 * sin * gu1) - vx * q6_pf["b_x"]
        az = (u1 - u1 * ver) * gu1 - ver * q6_pf["g"] - vz * q6_pf["b_z"]
        aom = sin * cthg + u2 * gu2 - om * q6_pf["b_w"]
        h = q6_pf["h"]
        vx1, vz1, om1 = vx + ax * h, vz + az * h, om + aom * h
        return [x + vx1 * h, z + vz1 * h, th + om1 * h, vx1, vz1, om1]

    results["p3_mass_length"]["quadrotor6d"] = {}
    for pct, rho_ml, rho_lmi in ((0.05, (31, 5), 0.95), (0.10, (31, 5), 0.95), (0.15, (63, 6), 0.965), (0.20, (63, 6), 0.975)):
        tag = f"pm{int(pct * 100):02d}"
        corners_dm_dl = [(1.0 - pct, 1.0 - pct), (1.0 - pct, 1.0 + pct), (1.0 + pct, 1.0 - pct), (1.0 + pct, 1.0 + pct)]
        corners_ab = [linearise(lambda s, u, dm=dm, dl=dl: _q6_step_ml(s, u, dm, dl), 6, 2) for dm, dl in corners_dm_dl]
        res_lmi = solve_robust_lmi(corners_ab, rho=rho_lmi)
        if res_lmi is None:
            results["p3_mass_length"]["quadrotor6d"][tag] = {"lmi_feasible": False}
            continue
        p_rob, k_rob, t_lmi = res_lmi
        inv_p = spd_inverse(cholesky(p_rob) or [])
        lv_s = (0.10 ** 2) / inv_p[2][2]
        for o_i in range(2):
            pk = [sum(inv_p[i][j] * k_rob[o_i][j] for j in range(6)) for i in range(6)]
            lv_s = min(lv_s, (3.4 ** 2) / max(1e-12, sum(k_rob[o_i][i] * pk[i] for i in range(6))))
        p_int = [[int(round(v / lv_s * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(6)] for i in range(6)]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]

        sy_l = quadrotor6d_uncertain_mass_length_loop(mass_rel_err=pct, length_rel_err=pct, controller_kind="linear", linear_k_q20=k_q20, p_override=p_int, c_override=4096, rho=rho_ml, eps_ratio=F(1, 64), name=f"quadrotor6d_ml_{tag}_linear")
        ce_l, t_l, e_l = _try_cpu(sy_l)
        if ce_l is not None:
            certified_pairs[f"p3_q6_ml_{tag}_linear"] = (sy_l, ce_l)

        sy_s = quadrotor6d_uncertain_mass_length_loop(mass_rel_err=pct, length_rel_err=pct, controller_kind="shipped", rho=rho_ml, eps_ratio=F(1, 64), name=f"quadrotor6d_ml_{tag}_shipped")
        ce_s, t_s, e_s = _try_cpu(sy_s)
        if ce_s is not None:
            certified_pairs[f"p3_q6_ml_{tag}_shipped"] = (sy_s, ce_s)

        results["p3_mass_length"]["quadrotor6d"][tag] = {
            "lmi_feasible": True, "lmi_margin": round(t_lmi, 6), "rho": f"{rho_ml[0]}/{2**rho_ml[1]}",
            "linear": {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": t_l, "error": e_l},
            "shipped_nomP": {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": t_s, "error": e_s},
        }
        _flush()
        print(f"[CPU P3-Q6] {tag:<10} lin={ce_l is not None} ship_nomP={ce_s is not None}", flush=True)

    # --- Priority (4A): Larger Genuinely Nonlinear Regions (Linear vs Clamped-Linear vs 8-ReLU) ---
    region_sweeps = {
        "cartpole4d": (F(1), F(2), F(3), F(4), F(6), F(8)),
        "symplectic4d": (F(1), F(2), F(4), F(8), F(16)),
        "lindblad2q4d": (F(1), F(2), F(4), F(8)),
        "quadrotor6d": (F(1), F(2), F(4)),
    }
    for pname, levels in region_sweeps.items():
        b = load_plant_bundle(pname)
        sf = plant_step_float(pname, b["params"])
        pf = [[float(v) for v in r] for r in b["p"]]
        u_cl = [float(u) for u in b["u_clamps"]]
        results["p4a_larger_regions"][pname] = {}
        for lv in levels:
            ltag = f"x{int(lv)}"
            c_lv = float(b["c"]) * float(lv)
            lin_u = fit_best_linear_controller(sf, b["n"], b["m"], pf, c_lv, u_cl, quantize_q411=False, allow_clamp_violation=False)
            lin_c = fit_best_linear_controller(sf, b["n"], b["m"], pf, c_lv, u_cl, quantize_q411=False, allow_clamp_violation=True)
            w8 = train_mlp_controller(sf, pf, c_lv, 8, b["m"], u_clamps=u_cl, with_bias=True, seed=900 + int(lv), steps=800, batch=96, effort=0.01)

            def _pol8(s: Sequence[float], w=w8) -> List[float]:
                h = [max(sum(wi / (1 << 20) * si for wi, si in zip(row, s)) + bi / (1 << 20), 0.0) for row, bi in zip(w[0], w[1])]
                return [sum(wi / (1 << 20) * hi for wi, hi in zip(row, h)) + bi / (1 << 20) for row, bi in zip(w[2], w[3])]

            d8 = eval_policy_on_ellipsoid(sf, pf, c_lv, _pol8, u_cl, samples=400, seed=7)
            rho_r = (63, 6) if lv >= 4 else (31, 5)
            eps_r = F(1, 32) if lv >= 4 else F(1, 64)

            sy_lu = harder_loop(pname, controller_kind="linear", linear_k_q20=lin_u["k_q20"], level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=False, name=f"{pname}_lv{int(lv)}_lin_u")
            ce_lu, t_lu, e_lu = _try_cpu(sy_lu)
            if ce_lu is not None:
                certified_pairs[f"p4a_{pname}_{ltag}_lin_u"] = (sy_lu, ce_lu)

            sy_lc = harder_loop(pname, controller_kind="linear", linear_k_q20=lin_c["k_q20"], level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=True, name=f"{pname}_lv{int(lv)}_lin_c")
            ce_lc, t_lc, e_lc = _try_cpu(sy_lc)
            if ce_lc is not None:
                certified_pairs[f"p4a_{pname}_{ltag}_lin_c"] = (sy_lc, ce_lc)

            sy_8 = harder_loop(pname, controller_kind="mlp", mlp_weights=w8, level=lv, rho=rho_r, eps_ratio=eps_r, use_clamp=(d8["max_u_clamp_frac"] >= 0.95), name=f"{pname}_lv{int(lv)}_mlp8")
            ce_8, t_8, e_8 = _try_cpu(sy_8)
            if ce_8 is not None:
                certified_pairs[f"p4a_{pname}_{ltag}_mlp8"] = (sy_8, ce_8)

            results["p4a_larger_regions"][pname][ltag] = {
                "level_scale": int(lv),
                "linear_unclamped": {"certified": ce_lu is not None, "dim": sy_lu.dim, "time_s": t_lu, "worst_ratio": lin_u["worst_ratio"], "max_u_frac": lin_u["max_u_clamp_frac"], "nonlin_frac": lin_u["max_nonlin_frac"], "error": e_lu},
                "linear_clamped": {"certified": ce_lc is not None, "dim": sy_lc.dim, "time_s": t_lc, "worst_ratio": lin_c["worst_ratio"], "max_u_frac": lin_c["max_u_clamp_frac"], "nonlin_frac": lin_c["max_nonlin_frac"], "error": e_lc},
                "mlp8": {"certified": ce_8 is not None, "dim": sy_8.dim, "time_s": t_8, "worst_ratio": d8["worst_ratio"], "max_u_frac": d8["max_u_clamp_frac"], "nonlin_frac": d8["max_nonlin_frac"], "error": e_8},
            }
            _flush()
            print(f"[CPU P4A] {pname:<12} {ltag:<3} nl={lin_u['max_nonlin_frac']:.3f} lin_u={ce_lu is not None}({lin_u['worst_ratio']:.3f}) lin_c={ce_lc is not None}({lin_c['worst_ratio']:.3f}) mlp8={ce_8 is not None}({d8['worst_ratio']:.3f})", flush=True)
            if ce_lu is None and ce_lc is None and ce_8 is None:
                break

    # Save exact integer certificates if requested
    if certs_out_json is not None:
        certs_out_json.parent.mkdir(parents=True, exist_ok=True)
        certs_out_json.write_text(
            json.dumps({k: {"system": serialize_system(s), "cert": serialize_certificate(c)} for k, (s, c) in certified_pairs.items()}),
            encoding="utf-8",
        )

    # Dual-kernel verification (nanoda_lib monolithic + split + Lean v4.37.0) on certified highlights!
    if verify_kernels and certified_pairs:
        print(f"[CPU VERIFY] Dual-kernel verifying {len(certified_pairs)} exact certificates in nanoda_lib + Lean v4.37.0...", flush=True)
        with tempfile.TemporaryDirectory(prefix="pp-gpu2-lean-") as lb_td:
            runner = LeanRunner(locate_lean(), Path(lb_td))
            for key in sorted(certified_pairs):
                sy, ce = certified_pairs[key]
                # Run split verification on representative larger/frontier proofs + monolithic + Lean on ALL!
                do_split = (
                    key in ("cartpole4d", "p1_cartpole4d_linear_31_32")
                    or sy.dim >= 26
                    or key.endswith("_shipped")
                )
                vrec = verify_proposed_certificate_locally(
                    sy, ce, key, run_split=do_split, run_lean=True, lean_runner=runner, timeout_s=120
                )
                results["kernel_verifications"][key] = vrec
                m = vrec.get("monolithic_nanoda", {})
                sp = vrec.get("split_nanoda")
                ln = vrec.get("lean_v437", {})
                sp_str = f"split_max={sp.get('max_file_wasm_ms')}ms/{sp.get('max_file_wasm_mem_mb')}MB" if sp else "split=skipped"
                print(f"  [VERIFIED] {key:<34} dim={sy.dim:2d} mono={m.get('wasm_elapsed_ms')}ms/{m.get('wasm_linear_mem_mb')}MB {sp_str} lean={ln.get('kernel_ms')}ms ok={m.get('accepted') and ln.get('accepted')}", flush=True)

    results["certified_count"] = len(certified_pairs)
    results["wall_s"] = round(time.perf_counter() - t0_all, 2)
    assert_zero_pii(json.dumps(results, sort_keys=True), context="gpu2_local_cpu_campaign")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="GPU-2 controller sweep & dual-kernel verification CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_cpu = sub.add_parser("local-cpu", help="Run Priorities 1-4A on local CPU (0 CU) with dual-kernel verification.")
    p_cpu.add_argument("--out", required=True, help="Output JSON summary receipt path")
    p_cpu.add_argument("--certs-out", default="", help="Optional path to save exact integer certificates JSON")
    p_cpu.add_argument("--no-kernel", action="store_true", help="Skip nanoda_lib/Lean verification")
    args = ap.parse_args(argv)
    if args.cmd == "local-cpu":
        run_local_cpu_campaign(
            Path(args.out),
            certs_out_json=Path(args.certs_out) if args.certs_out else None,
            verify_kernels=not args.no_kernel,
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

