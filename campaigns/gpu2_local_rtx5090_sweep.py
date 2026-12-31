#!/usr/bin/env python3
"""GPU-2 Local RTX 5090 Campaign: Pure-Stdlib PTX 8.0 FP64 Batched Lifted-SDP Sweep.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, `compute_units == 0.0`, zero `torch`, zero cloud rental, zero PII).
Uses `control/lifted_sdp_cuda.py` (`libcuda.so.1` PTX 8.0 strict IEEE-754 `f64`) serialized
cooperatively with sibling local GPU jobs via `fcntl.flock` on `--lock`.

Subcommands:
  - `pilot`: Runs the 4 pre-registered pilot checks from
    `docs/research/2026-12-31_gpu2_local_rtx5090_protocol.md` (FP64 PTX lock, 6/6 calibration
    parity vs CPU `lifted_sdp.py`, `32`-ReLU CartPole speedup & dual-kernel cert, `B = 24`
    batched `quadrotor3d12d` safety SDPs).
  - `campaign`: Runs Priorities (2A), (2B), (3), (4A: CartPole `H=8..64` ReLU width scaling +
    monolithic-vs-split browser 3-axis cliff), and (4B: larger nonlinear regions with
    equilibrium-preserving LQR-warm-started `16/32`-ReLU vs linear), tracking
    `pairwise_comparison_count` strictly separately from `verified_certificate_count`, and
    verifying every exact integer certificate in BOTH empty-environment Lean `v4.37.0` and
    unmodified `nanoda_lib 0.4.33` (`kernel.wasm`, `0` axioms `[]`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from fractions import Fraction as F
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from campaigns.gpu2_controller_sweep import (
    serialize_certificate,
    serialize_system,
    verify_proposed_certificate_locally,
)
from control.lifted_certificate import (
    Certificate,
    LiftedSystem,
    check,
    circuit_facts,
    main_target,
    sym,
    unit,
)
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
    train_warmstart_mlp_controller,
)
from control.lifted_sdp import cholesky, solve as solve_stdlib, spd_inverse
from control.lifted_sdp_batch import (
    build_matrix_program_fast,
    find_certificate_fast,
)
from control.lifted_sdp_cuda import (
    CudaFp64GuardError,
    KERNEL_AUTHORITY as CUDA_KERNEL_AUTHORITY,
    LocalCudaPtxSdpEngine,
    PTX_LIFTED_SDP_F64_SOURCE,
    assert_cuda_parity_within_tol,
    assert_local_gpu_receipt_valid,
    assert_strict_fp64_ptx_source,
    close_shared_cuda_engine,
    get_shared_cuda_engine,
)
from control.lifted_search import Region, SearchFailure, candidate_form, coordinates, index
from control.lifted_train import linearise
from forge.lean_check import LeanRunner, locate_lean
from forge.lifted_theory import statement_pin

KERNEL_AUTHORITY: int = 0
SCHEMA_GPU2_LOCAL_PILOT = "physproof-gpu2-local-rtx5090-pilot/v1"
SCHEMA_GPU2_LOCAL_CAMPAIGN = "physproof-gpu2-local-rtx5090-receipt/v1"
PROTOCOL_DOC_PATH = "docs/research/2026-12-31_gpu2_local_rtx5090_protocol.md"
PROTOCOL_COMMIT_SHA = "585304f3228f272c6fb47f1b0846059fdc1f4296"

ALL_SIX_PLANTS: Tuple[str, ...] = (
    "cartpole4d",
    "symplectic4d",
    "lindblad2q4d",
    "quadrotor6d",
    "plaquette4q8d",
    "quadrotor3d12d",
)


@contextmanager
def _gpu_lock(lock_path: Optional[Path]) -> Iterator[None]:
    """Cooperatively serialize RTX 5090 access via `fcntl.flock` and close CUDA ctx on exit."""
    fd = None
    if lock_path is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = lock_path.open("a+")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        close_shared_cuda_engine()
        if fd is not None:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            fd.close()


def _eval_mlp_q20(
    weights: Tuple[Sequence[Sequence[int]], Sequence[int], Sequence[Sequence[int]], Sequence[int]],
    s: Sequence[float],
) -> List[float]:
    w1, b1, w2, b2 = weights
    inv_q = 1.0 / float(1 << 20)
    h = [max(sum(wi * si for wi, si in zip(row, s)) * inv_q + bi * inv_q, 0.0) for row, bi in zip(w1, b1)]
    return [sum(wi * hi for wi, hi in zip(row, h)) * inv_q + bi * inv_q for row, bi in zip(w2, b2)]


def _try_cuda(
    sys_obj: LiftedSystem,
    *,
    iterations: int = 70,
    aggressive_prune: bool = True,
) -> Tuple[Optional[Certificate], float, Optional[str]]:
    t0 = time.perf_counter()
    try:
        cert = find_certificate_fast(
            sys_obj,
            backend="cuda_ptx",
            iterations=iterations,
            aggressive_prune=aggressive_prune,
        )
        if not check(sys_obj, cert):
            return None, round(time.perf_counter() - t0, 3), "exact_check_failed"
        return cert, round(time.perf_counter() - t0, 3), None
    except Exception as exc:
        return None, round(time.perf_counter() - t0, 3), str(exc)


def _verify_cert_dual_kernel_safe(
    sys_obj: LiftedSystem,
    cert: Certificate,
    *,
    verify_split: bool = False,
    lean_runner: Optional[LeanRunner] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Verify exact certificate in Lean v4.37.0 and nanoda_lib 0.4.33 (monolithic + optional split)."""
    rec = verify_proposed_certificate_locally(
        sys_obj,
        cert,
        sys_obj.name,
        run_split=verify_split,
        run_lean=True,
        lean_runner=lean_runner,
        timeout_s=timeout_s,
    )
    mono = rec.get("monolithic_nanoda", {})
    sp = rec.get("split_nanoda", {})
    le = rec.get("lean_v437", {})
    nanoda_ok = bool(
        (mono.get("accepted") and mono.get("axioms") == [])
        or (sp.get("accepted") and sp.get("all_zero_axiom"))
    )
    lean_ok = bool(le.get("accepted") and le.get("axioms") == [])
    rec["dual_kernel_zero_axiom_ok"] = bool(nanoda_ok and lean_ok)
    return rec


# ---------------------------------------------------------------------------
# Subcommand 1: Pre-Registered Local RTX 5090 Pilot (4/4 Quantitative Checks)
# ---------------------------------------------------------------------------
def run_local_rtx5090_pilot(
    *,
    lock_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    verify_kernels: bool = True,
) -> Dict[str, Any]:
    """Execute the 4 pre-registered pilot checks on the local RTX 5090 at 0.00 CU."""
    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "schema": SCHEMA_GPU2_LOCAL_PILOT,
        "kernel_authority": 0,
        "compute_units": 0.0,
        "epistemic_label": "computed_not_proved",
        "protocol_doc": PROTOCOL_DOC_PATH,
        "protocol_commit": PROTOCOL_COMMIT_SHA,
        "checks": {},
        "verified_certificate_count": 0,
        "pairwise_comparison_count": 0,
    }

    # --- Check 1: Strict FP64 PTX Lock + Negative Self-Tests ---
    c1_neg_ok = True
    try:
        assert_strict_fp64_ptx_source(PTX_LIFTED_SDP_F64_SOURCE)
        for bad in ("fma.rn.f32", "cvt.rna.tf32", "mma.sync.aligned"):
            try:
                assert_strict_fp64_ptx_source(f"fma.rn.f64 %fd0,%fd1,%fd2,%fd3;\n{bad} %r0;")
                c1_neg_ok = False
            except CudaFp64GuardError:
                pass
        try:
            assert_cuda_parity_within_tol(float("nan"), 0.1, max_rel_err=1e-4)
            c1_neg_ok = False
        except CudaFp64GuardError:
            pass
    except Exception:
        c1_neg_ok = False

    cal_pairs: Dict[str, Tuple[LiftedSystem, Certificate]] = {}
    cal_rows: Dict[str, Any] = {}
    relu32_pair: Optional[Tuple[LiftedSystem, Certificate]] = None

    # Train 32-ReLU CartPole controller on CPU before taking GPU lock.
    cp_b = load_plant_bundle("cartpole4d")
    cp_sf = plant_step_float("cartpole4d", cp_b["params"])
    cp_pf = [[float(v) for v in r] for r in cp_b["p"]]
    cp_u_cl = [float(u) for u in cp_b["u_clamps"]]
    cp_lin = fit_best_linear_controller(cp_sf, 4, 1, cp_pf, float(cp_b["c"]), cp_u_cl, quantize_q411=False)
    w32 = train_warmstart_mlp_controller(
        [cp_sf],
        cp_pf,
        float(cp_b["c"]),
        cp_lin["k_float"],
        hidden=32,
        u_clamps=cp_u_cl,
        seed=2058,
        steps=200,
        batch=96,
        perturb_scale=0.20,
    )
    sys_relu32 = cartpole4d_loop(
        mlp_weights=w32,
        rho=(31, 5),
        eps=1073,
        actuator_error=F(1, 1024),
        use_clamp=True,
        name="cartpole4d_relu32_pilot",
    )

    with _gpu_lock(lock_path):
        eng = get_shared_cuda_engine()
        if True:
            report["device_info"] = dict(eng.device_info)
            report["checks"]["check1_fp64_ptx_lock"] = {
                "passed": bool(c1_neg_ok and eng.device_info.get("fp64_ptx_strict")),
                "device": eng.device_info,
                "negative_self_tests_passed": c1_neg_ok,
            }
            print(f"[PILOT C1] FP64 PTX lock passed={report['checks']['check1_fp64_ptx_lock']['passed']} on {eng.device_info['gpu_name']}", flush=True)

            # --- Check 2: 6/6 Calibration Parity vs CPU lifted_sdp.py + Full Exact Certs ---
            all_cal_ok = True
            for pname in ALL_SIX_PLANTS:
                sys_obj = (
                    cartpole4d_loop(name="cartpole4d")
                    if pname == "cartpole4d"
                    else harder_loop(pname, controller_kind="shipped", name=pname)
                )
                reg = Region(sys_obj)
                facts = list(circuit_facts(sys_obj))
                at = lambda lbl: index(facts, lbl)
                one = unit(sys_obj.one)
                row0 = sys_obj.safe[0]
                lim0 = max([i - sys_obj.n for i, _ in row0 if i > sys_obj.n], default=0)
                target = sym(row0, one)
                terms = [("hh", at("region"))]
                for k_i in range(lim0):
                    op = sys_obj.ops[k_i]
                    if op.kind == "relu":
                        terms += [("ez", at(f"rt{k_i}")), ("gg", at(f"r{k_i}"), at("one")), ("gg", at(f"t{k_i}"), at("one"))]
                    elif op.kind == "mul":
                        terms.append(("ez", at(f"w{k_i}")))
                    else:
                        terms += [
                            ("gg", at(f"lo{k_i}"), at("one")),
                            ("gg", at(f"hi{k_i}"), at("one")),
                            ("gg", at(f"lo{k_i}"), at(f"hi{k_i}")),
                        ]
                coords = sorted(set().union(*map(coordinates, [target] + [candidate_form(sys_obj, facts, t) for t in terms])))
                prog, _ = build_matrix_program_fast(sys_obj, reg, target, facts, terms, coords)

                t0 = time.perf_counter()
                s_cpu = solve_stdlib(prog, iterations=60)
                cpu_ms = (time.perf_counter() - t0) * 1000.0
                t0 = time.perf_counter()
                s_gpu = eng.solve(prog, iterations=60)
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                rel = assert_cuda_parity_within_tol(s_gpu.t, s_cpu.t, max_rel_err=1e-4)

                # Full exact certificate via cuda_ptx backend
                t0 = time.perf_counter()
                cert = find_certificate_fast(sys_obj, backend="cuda_ptx", iterations=60, aggressive_prune=False)
                cert_s = time.perf_counter() - t0
                py_ok = check(sys_obj, cert)
                if py_ok:
                    cal_pairs[pname] = (sys_obj, cert)
                else:
                    all_cal_ok = False
                cal_rows[pname] = {
                    "dim": prog.dim,
                    "m_facts": len(prog.facts),
                    "t_cpu": s_cpu.t,
                    "t_gpu": s_gpu.t,
                    "rel_err": rel,
                    "cpu_ms": round(cpu_ms, 2),
                    "gpu_ms": round(gpu_ms, 2),
                    "cert_s": round(cert_s, 3),
                    "exact_check_ok": py_ok,
                    "claim_pin": statement_pin(sys_obj, sys_obj.name),
                }
                print(
                    f"[PILOT C2] {pname:<15} dim={prog.dim:2d} m={len(prog.facts):3d} rel={rel:.2e} "
                    f"cpu={cpu_ms:6.1f}ms gpu={gpu_ms:5.1f}ms cert_ok={py_ok} ({cert_s:.2f}s)",
                    flush=True,
                )

            # --- Check 3: 32-ReLU CartPole Main-Decrease Speedup >= 10x + Exact Cert ---
            t0 = time.perf_counter()
            cert32, cert32_s, err32 = _try_cuda(sys_relu32, iterations=70, aggressive_prune=True)
            # Measure exact main-decrease SDP size and 1-iter CPU extrapolation vs GPU full solve!
            reg32 = Region(sys_relu32)
            facts32 = list(circuit_facts(sys_relu32))
            if cert32 is not None:
                from control.lifted_certificate import apply_step

                for idx_s, st in enumerate(cert32.steps):
                    facts32 = apply_step(sys_relu32, facts32, st, f"s{idx_s}" if st.kind == "rng" else f"on{idx_s}")
            at32 = lambda lbl: index(facts32, lbl)
            terms32: List[Any] = [("hh", at32("region"))]
            for k_i, op in enumerate(sys_relu32.ops):
                if op.kind == "relu":
                    terms32 += [("ez", at32(f"rt{k_i}")), ("gg", at32(f"r{k_i}"), at32("one")), ("gg", at32(f"t{k_i}"), at32("one"))]
                elif op.kind == "mul":
                    terms32.append(("ez", at32(f"w{k_i}")))
                    if any(f.label == f"s{k_i}sector" for f in facts32):
                        terms32.append(("hh", at32(f"s{k_i}sector")))
                else:
                    terms32 += [
                        ("gg", at32(f"lo{k_i}"), at32("one")),
                        ("gg", at32(f"hi{k_i}"), at32("one")),
                        ("gg", at32(f"lo{k_i}"), at32(f"hi{k_i}")),
                    ]
            neurons32 = [k_i for k_i, op in enumerate(sys_relu32.ops) if op.kind == "relu"]
            sides32 = [(k_i, at32(f"{s}{k_i}")) for k_i in neurons32 for s in "rt"]
            terms32 += [("gg", i, j) for a, (k_i, i) in enumerate(sides32) for m_i, j in sides32[a + 1 :] if m_i != k_i]
            tgt32 = main_target(sys_relu32)
            coords32 = sorted(set().union(*map(coordinates, [tgt32] + [candidate_form(sys_relu32, facts32, t) for t in terms32])))
            prog32, _ = build_matrix_program_fast(sys_relu32, reg32, tgt32, facts32, terms32, coords32)

            t0 = time.perf_counter()
            s32_gpu = eng.solve(prog32, iterations=60)
            gpu32_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            _ = solve_stdlib(prog32, iterations=1)
            cpu32_1iter_s = time.perf_counter() - t0
            cpu32_est_s = cpu32_1iter_s * max(1, s32_gpu.iterations)
            speedup32 = cpu32_est_s / max(gpu32_s, 1e-6)
            if cert32 is not None:
                relu32_pair = (sys_relu32, cert32)
            c3_pass = bool(
                cert32 is not None
                and len(prog32.facts) >= 1500
                and speedup32 >= 10.0
                and check(sys_relu32, cert32)
            )
            report["checks"]["check3_relu32_cartpole"] = {
                "passed": c3_pass,
                "dim": sys_relu32.dim,
                "m_facts": len(prog32.facts),
                "gpu_main_sdp_s": round(gpu32_s, 3),
                "gpu_iters": s32_gpu.iterations,
                "gpu_status": s32_gpu.status,
                "gpu_margin_t": s32_gpu.t,
                "cpu_1iter_s": round(cpu32_1iter_s, 3),
                "cpu_extrapolated_s": round(cpu32_est_s, 2),
                "speedup_x": round(speedup32, 2),
                "full_cert_s": cert32_s,
                "certified": cert32 is not None,
                "error": err32,
                "claim_pin": statement_pin(sys_relu32, sys_relu32.name),
            }
            print(
                f"[PILOT C3] 32-ReLU CartPole dim={sys_relu32.dim} m={len(prog32.facts)} "
                f"gpu={gpu32_s:.2f}s ({s32_gpu.iterations} iters) cpu_est={cpu32_est_s:.1f}s "
                f"speedup={speedup32:.1f}x cert={cert32 is not None}",
                flush=True,
            )

            # --- Check 4: B = 24 Simultaneous quadrotor3d12d Safety SDPs ---
            q12 = harder_loop("quadrotor3d12d", controller_kind="shipped", name="quadrotor3d12d")
            reg12 = Region(q12)
            facts12 = list(circuit_facts(q12))
            at12 = lambda lbl: index(facts12, lbl)
            one12 = unit(q12.one)

            def _struct12(limit: int) -> List[Any]:
                ts: List[Any] = [("hh", at12("region"))]
                for k_i in range(limit):
                    op = q12.ops[k_i]
                    if op.kind == "relu":
                        ts += [("ez", at12(f"rt{k_i}")), ("gg", at12(f"r{k_i}"), at12("one")), ("gg", at12(f"t{k_i}"), at12("one"))]
                    elif op.kind == "mul":
                        ts.append(("ez", at12(f"w{k_i}")))
                    else:
                        ts += [
                            ("gg", at12(f"lo{k_i}"), at12("one")),
                            ("gg", at12(f"hi{k_i}"), at12("one")),
                            ("gg", at12(f"lo{k_i}"), at12(f"hi{k_i}")),
                        ]
                return ts

            batch_progs = []
            for row in q12.safe[:24]:
                lim_r = max([i - q12.n for i, _ in row if i > q12.n], default=0)
                t_r = _struct12(lim_r)
                tgt = sym(row, one12)
                cds = sorted(set().union(*map(coordinates, [tgt] + [candidate_form(q12, facts12, t) for t in t_r])))
                pr, _ = build_matrix_program_fast(q12, reg12, tgt, facts12, t_r, cds)
                batch_progs.append(pr)
            while len(batch_progs) < 24:
                batch_progs.append(batch_progs[len(batch_progs) % len(q12.safe)])

            t0 = time.perf_counter()
            sols24 = eng.solve_batch(batch_progs, iterations=60)
            batch24_s = time.perf_counter() - t0
            pos24 = sum(1 for s in sols24 if s.t > 0.0)
            c4_pass = bool(pos24 == 24 and batch24_s <= 10.0)
            report["checks"]["check4_batch24"] = {
                "passed": c4_pass,
                "batch_size": len(batch_progs),
                "positive_margins": pos24,
                "wall_s": round(batch24_s, 3),
                "min_margin": min(s.t for s in sols24),
            }
            print(f"[PILOT C4] B=24 quadrotor3d12d safety SDPs: {pos24}/24 pos in {batch24_s:.2f}s (pass={c4_pass})", flush=True)
            report["engine_stats"] = dict(eng.stats)

    # Dual-kernel verification (outside GPU lock!) of all 6 calibration certs + 32-ReLU CartPole!
    kernel_recs: Dict[str, Any] = {}
    if verify_kernels:
        with tempfile.TemporaryDirectory(prefix="pp-gpu2-pilot-lean-") as td:
            runner = LeanRunner(locate_lean(), Path(td))
            for pname, (sy, ce) in cal_pairs.items():
                krec = _verify_cert_dual_kernel_safe(sy, ce, verify_split=False, lean_runner=runner)
                kernel_recs[pname] = krec
                cal_rows[pname]["dual_kernel_zero_axiom_ok"] = krec["dual_kernel_zero_axiom_ok"]
                if not krec["dual_kernel_zero_axiom_ok"]:
                    all_cal_ok = False
                print(
                    f"[PILOT VERIFY] {pname:<15} dual_ok={krec['dual_kernel_zero_axiom_ok']} "
                    f"nanoda={krec['monolithic_nanoda'].get('wasm_elapsed_ms')}ms lean={krec['lean_v437'].get('kernel_ms')}ms",
                    flush=True,
                )
            if relu32_pair is not None:
                krec32 = _verify_cert_dual_kernel_safe(
                    relu32_pair[0], relu32_pair[1], verify_split=True, lean_runner=runner
                )
                kernel_recs["cartpole4d_relu32_pilot"] = krec32
                report["checks"]["check3_relu32_cartpole"]["kernel_verification"] = krec32
                report["checks"]["check3_relu32_cartpole"]["passed"] = bool(
                    report["checks"]["check3_relu32_cartpole"]["passed"] and krec32["dual_kernel_zero_axiom_ok"]
                )
                print(
                    f"[PILOT VERIFY] 32-ReLU CartPole dual_ok={krec32['dual_kernel_zero_axiom_ok']} "
                    f"mono={krec32['monolithic_nanoda']} split={krec32.get('split_nanoda')} lean={krec32.get('lean_v437')}",
                    flush=True,
                )

    report["checks"]["check2_calibration_parity"] = {
        "passed": bool(all_cal_ok and len(cal_rows) == 6),
        "max_rel_err": max(r["rel_err"] for r in cal_rows.values()),
        "plants": cal_rows,
    }
    passed_cnt = sum(
        1
        for k in ("check1_fp64_ptx_lock", "check2_calibration_parity", "check3_relu32_cartpole", "check4_batch24")
        if report["checks"][k]["passed"]
    )
    report["pilot_go_checks_passed"] = passed_cnt
    report["pilot_verdict"] = "GO" if passed_cnt == 4 else "STOP"
    report["verified_certificate_count"] = sum(1 for r in kernel_recs.values() if r.get("dual_kernel_zero_axiom_ok"))
    report["kernel_verifications"] = kernel_recs
    report["wall_s"] = round(time.perf_counter() - t_start, 2)
    assert_local_gpu_receipt_valid(report)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Subcommand 2: Full Local RTX 5090 P2–P4 Campaign (Checkpointed, Dual-Kernel)
# ---------------------------------------------------------------------------
def _q6_step_ml(q6_pf: Dict[str, float], s: Sequence[float], u: Sequence[float], dm: float = 1.0, dl: float = 1.0) -> List[float]:
    x, z, th, vx, vz, om = s
    u1, u2 = u
    th2 = th * th
    sin = th - th2 * th * q6_pf["c_sin3"]
    ver = th2 * q6_pf["c_cos2"]
    gu1 = q6_pf["g_u1"] / dm
    gu2 = q6_pf["g_u2"] / (dm * dl)
    cthg = q6_pf["c_th_g"] / dl
    ax = -(sin * q6_pf["g"] + u1 * sin * gu1) - vx * q6_pf["b_x"]
    az = (u1 - u1 * ver) * gu1 - ver * q6_pf["g"] - vz * q6_pf["b_z"]
    aom = sin * cthg + u2 * gu2 - om * q6_pf["b_w"]
    h = q6_pf["h"]
    vx1, vz1, om1 = vx + ax * h, vz + az * h, om + aom * h
    return [x + vx1 * h, z + vz1 * h, th + om1 * h, vx1, vz1, om1]


def run_local_rtx5090_campaign(
    *,
    lock_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    certs_out_json: Optional[Path] = None,
    verify_kernels: bool = True,
) -> Dict[str, Any]:
    """Run all remaining Priorities (2A), (2B), (3), (4A), (4B) on local RTX 5090 at 0.00 CU."""
    t_start = time.perf_counter()
    results: Dict[str, Any] = {
        "schema": SCHEMA_GPU2_LOCAL_CAMPAIGN,
        "kernel_authority": 0,
        "compute_units": 0.0,
        "epistemic_label": "computed_not_proved",
        "protocol_doc": PROTOCOL_DOC_PATH,
        "protocol_commit": PROTOCOL_COMMIT_SHA,
        "p2a_deferred_measurement_error": {},
        "p2b_one_step_delay": {},
        "p3_mass_length": {"cartpole4d": {}, "quadrotor6d": {}},
        "p4a_cartpole_width_scaling": {},
        "p4b_larger_regions": {},
        "pairwise_comparisons": [],
        "kernel_verifications": {},
        "verified_certificate_count": 0,
        "pairwise_comparison_count": 0,
    }
    certified_pairs: Dict[str, Tuple[LiftedSystem, Certificate]] = {}
    split_keys: set[str] = set()

    def _flush() -> None:
        results["pairwise_comparison_count"] = len(results["pairwise_comparisons"])
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _add_cmp(
        cmp_id: str,
        section: str,
        plant: str,
        condition: str,
        neural_desc: str,
        linear_desc: str,
        neural_ok: bool,
        linear_ok: bool,
        neural_metric: Any,
        linear_metric: Any,
        winner: str,
    ) -> None:
        results["pairwise_comparisons"].append(
            {
                "comparison_id": cmp_id,
                "section": section,
                "plant": plant,
                "condition": condition,
                "neural_desc": neural_desc,
                "linear_desc": linear_desc,
                "neural_certified": bool(neural_ok),
                "linear_certified": bool(linear_ok),
                "neural_metric": neural_metric,
                "linear_metric": linear_metric,
                "winner": winner,
            }
        )

    # =========================================================================
    # SECTION P2A: Deferred High-Dim (dim > 36) Measurement Error Loops
    # =========================================================================
    print("=== [P2A] Deferred dim > 36 Measurement Error Loops (plaquette4q8d, quadrotor3d12d) ===", flush=True)
    with _gpu_lock(lock_path):
        for pname in ("plaquette4q8d", "quadrotor3d12d"):
            b = load_plant_bundle(pname)
            sf = plant_step_float(pname, b["params"])
            pf = [[float(v) for v in r] for r in b["p"]]
            u_cl = [float(u) for u in b["u_clamps"]]
            lin_fit = fit_best_linear_controller(sf, b["n"], b["m"], pf, float(b["c"]), u_cl, quantize_q411=False)
            k_loc = shipped_local_linear_k(pname)
            act_err = F(1, 1024)
            row_me: Dict[str, Any] = {"shipped": {}, "linear": {}}
            best_sh_d: Optional[str] = None
            best_ln_d: Optional[str] = None

            for d_frac in (F(1, 4096), F(1, 2048), F(1, 1024), F(1, 512), F(1, 256)):
                dtag = f"{d_frac.numerator}/{d_frac.denominator}"
                sy_s = harder_loop(
                    pname,
                    controller_kind="shipped",
                    sensor_error=d_frac,
                    actuator_error=act_err,
                    eps_ratio=F(1, 16),
                    name=f"{pname}_me_{d_frac.denominator}_shipped",
                )
                ce_s, t_s, e_s = _try_cuda(sy_s, iterations=70, aggressive_prune=True)
                row_me["shipped"][dtag] = {"certified": ce_s is not None, "dim": sy_s.dim, "time_s": t_s, "error": e_s}
                if ce_s is not None:
                    best_sh_d = dtag
                    certified_pairs[f"p2a_me_{pname}_shipped"] = (sy_s, ce_s)
                    split_keys.add(f"p2a_me_{pname}_shipped")
                else:
                    break

            for d_frac in (F(1, 4096), F(1, 2048), F(1, 1024), F(1, 512), F(1, 256)):
                dtag = f"{d_frac.numerator}/{d_frac.denominator}"
                ce_l, t_l, e_l, k_src, sy_l_win = None, 0.0, None, "none", None
                for k_name, k_cand in (("lqr_opt", lin_fit["k_q20"]), ("shipped_local_k", k_loc)):
                    sy_l = harder_loop(
                        pname,
                        controller_kind="linear",
                        linear_k_q20=k_cand,
                        sensor_error=d_frac,
                        actuator_error=act_err,
                        eps_ratio=F(1, 16),
                        name=f"{pname}_me_{d_frac.denominator}_linear",
                    )
                    ce_try, t_try, e_try = _try_cuda(sy_l, iterations=70, aggressive_prune=True)
                    t_l += t_try
                    if ce_try is not None:
                        ce_l, e_l, k_src, sy_l_win = ce_try, None, k_name, sy_l
                        break
                    e_l = e_try
                    sy_l_win = sy_l
                row_me["linear"][dtag] = {
                    "certified": ce_l is not None,
                    "dim": sy_l_win.dim if sy_l_win else 0,
                    "time_s": round(t_l, 3),
                    "k_source": k_src,
                    "error": e_l,
                }
                if ce_l is not None and sy_l_win is not None:
                    best_ln_d = dtag
                    certified_pairs[f"p2a_me_{pname}_linear"] = (sy_l_win, ce_l)
                    split_keys.add(f"p2a_me_{pname}_linear")
                else:
                    break

            row_me["max_certified_delta_shipped"] = best_sh_d
            row_me["max_certified_delta_linear"] = best_ln_d
            results["p2a_deferred_measurement_error"][pname] = row_me
            sh_val = float(F(best_sh_d)) if best_sh_d else 0.0
            ln_val = float(F(best_ln_d)) if best_ln_d else 0.0
            if sh_val == 0.0 and ln_val == 0.0:
                win = "both_failed"
            elif sh_val > ln_val:
                win = "neural"
            elif ln_val > sh_val:
                win = "linear"
            else:
                win = "tie"
            _add_cmp(
                f"p2a_me_{pname}",
                "p2a_measurement_error",
                pname,
                "adversarial_controller_measurement_error",
                "shipped_relu",
                "best_linear_q20",
                best_sh_d is not None,
                best_ln_d is not None,
                best_sh_d,
                best_ln_d,
                win,
            )
            print(f"[P2A] {pname:<15} shipped={best_sh_d} linear={best_ln_d} winner={win}", flush=True)
        _flush()

    # =========================================================================
    # SECTION P2B: 1-Step Delay (All 6 Plants: Delay-Aware Linear vs Delay-Aware Neural)
    # =========================================================================
    print("=== [P2B] 1-Step Delay (All 6 Plants: Delay-Aware Linear vs Warm-Started Neural) ===", flush=True)
    # Pre-build delay specs and warm-started delay-aware MLPs on CPU before acquiring GPU lock.
    p2b_jobs: List[Dict[str, Any]] = []
    for pname in ALL_SIX_PLANTS:
        b = load_plant_bundle(pname)
        info = build_delayed_lyapunov_and_linear(pname)
        sf_base = plant_step_float(pname, b["params"])
        n_s, m_s = b["n"], b["m"]

        def _delay_step(s_aug: Sequence[float], u_next: Sequence[float], sf=sf_base, ns=n_s) -> List[float]:
            return list(sf(s_aug[:ns], s_aug[ns:])) + list(u_next)

        p_aug_f = [[float(v) for v in r] for r in info["p_aug"]]
        u_cl = [float(u) for u in b["u_clamps"]]
        k_d_f = info["linear_fit"]["k_float"]
        w_d8 = train_warmstart_mlp_controller(
            [_delay_step],
            p_aug_f,
            float(info["c_aug"]),
            k_d_f,
            hidden=8,
            u_clamps=u_cl,
            seed=3001 + n_s,
            steps=180,
            batch=96,
        )
        d_m8 = eval_policy_on_ellipsoid(
            _delay_step, p_aug_f, float(info["c_aug"]), lambda s, w=w_d8: _eval_mlp_q20(w, s), u_cl, samples=400, seed=9
        )
        p2b_jobs.append(
            {
                "plant": pname,
                "info": info,
                "w_d8": w_d8,
                "d_m8": d_m8,
            }
        )

    with _gpu_lock(lock_path):
        for job in p2b_jobs:
            pname = job["plant"]
            info = job["info"]
            w_d8 = job["w_d8"]
            d_m8 = job["d_m8"]
            rho_trials = ((31, 5), (63, 6), (127, 7))
            eps_trials = (F(1, 64), F(1, 16), F(1, 8))

            lin_ok, lin_rho, lin_eps, lin_dim, lin_t, lin_err = False, None, None, 0, 0.0, None
            for rho_d, eps_d in zip(rho_trials, eps_trials):
                sy_l = harder_loop(
                    pname,
                    controller_kind="linear",
                    linear_k_q20=info["linear_fit"]["k_q20"],
                    delay_one_step=True,
                    delay_aware=True,
                    p_override=info["p_aug"],
                    c_override=info["c_aug"],
                    rho=rho_d,
                    eps_ratio=eps_d,
                    name=f"{pname}_delay1_lin_{rho_d[0]}_{1 << rho_d[1]}",
                )
                ce_l, t_l, e_l = _try_cuda(sy_l, iterations=70, aggressive_prune=True)
                lin_t += t_l
                lin_dim = sy_l.dim
                if ce_l is not None:
                    lin_ok = True
                    lin_rho = f"{rho_d[0]}/{1 << rho_d[1]}"
                    lin_eps = f"{eps_d.numerator}/{eps_d.denominator}"
                    lin_err = None
                    certified_pairs[f"p2b_delay1_{pname}_linear"] = (sy_l, ce_l)
                    if sy_l.dim >= 25:
                        split_keys.add(f"p2b_delay1_{pname}_linear")
                    break
                lin_err = e_l

            nn_ok, nn_rho, nn_eps, nn_dim, nn_t, nn_err = False, None, None, 0, 0.0, None
            for rho_d, eps_d in zip(rho_trials, eps_trials):
                sy_n = harder_loop(
                    pname,
                    controller_kind="mlp",
                    mlp_weights=w_d8,
                    delay_one_step=True,
                    delay_aware=True,
                    p_override=info["p_aug"],
                    c_override=info["c_aug"],
                    rho=rho_d,
                    eps_ratio=eps_d,
                    name=f"{pname}_delay1_mlp8_{rho_d[0]}_{1 << rho_d[1]}",
                )
                ce_n, t_n, e_n = _try_cuda(sy_n, iterations=70, aggressive_prune=True)
                nn_t += t_n
                nn_dim = sy_n.dim
                if ce_n is not None:
                    nn_ok = True
                    nn_rho = f"{rho_d[0]}/{1 << rho_d[1]}"
                    nn_eps = f"{eps_d.numerator}/{eps_d.denominator}"
                    nn_err = None
                    certified_pairs[f"p2b_delay1_{pname}_mlp8"] = (sy_n, ce_n)
                    if sy_n.dim >= 25:
                        split_keys.add(f"p2b_delay1_{pname}_mlp8")
                    break
                nn_err = e_n

            # Also test previously deferred plaquette4q8d combined delay + 1/1024 sensor noise!
            comb_me = None
            if pname == "plaquette4q8d":
                sy_c = harder_loop(
                    pname,
                    controller_kind="linear",
                    linear_k_q20=info["linear_fit"]["k_q20"],
                    delay_one_step=True,
                    delay_aware=True,
                    sensor_error=F(1, 1024),
                    p_override=info["p_aug"],
                    c_override=info["c_aug"],
                    rho=(31, 5),
                    eps_ratio=F(1, 16),
                    name="plaquette4q8d_delay1_me_linear",
                )
                ce_c, t_c, e_c = _try_cuda(sy_c, iterations=70, aggressive_prune=True)
                comb_me = {"certified": ce_c is not None, "dim": sy_c.dim, "time_s": t_c, "error": e_c}
                if ce_c is not None:
                    certified_pairs["p2b_delay1_me_plaquette4q8d_linear"] = (sy_c, ce_c)
                    split_keys.add("p2b_delay1_me_plaquette4q8d_linear")

            results["p2b_one_step_delay"][pname] = {
                "shipped_delayed_spectral_radius": info["shipped_delayed_spectral_radius"],
                "linear_delay_aware": {
                    "certified": lin_ok,
                    "rho": lin_rho,
                    "eps_ratio": lin_eps,
                    "dim": lin_dim,
                    "time_s": round(lin_t, 3),
                    "worst_ratio": info["linear_fit"]["worst_ratio"],
                    "error": lin_err,
                },
                "mlp8_delay_aware": {
                    "certified": nn_ok,
                    "rho": nn_rho,
                    "eps_ratio": nn_eps,
                    "dim": nn_dim,
                    "time_s": round(nn_t, 3),
                    "worst_ratio": d_m8["worst_ratio"],
                    "error": nn_err,
                },
            }
            if comb_me is not None:
                results["p2b_one_step_delay"][pname]["linear_delay_aware_plus_me_1024"] = comb_me

            if not lin_ok and not nn_ok:
                win = "both_failed"
            elif lin_ok and not nn_ok:
                win = "linear"
            elif nn_ok and not lin_ok:
                win = "neural"
            else:
                r_l = float(F(lin_rho)) if lin_rho else 1.0
                r_n = float(F(nn_rho)) if nn_rho else 1.0
                if r_n < r_l - 1e-9:
                    win = "neural"
                elif r_l < r_n - 1e-9:
                    win = "linear"
                elif d_m8["worst_ratio"] < info["linear_fit"]["worst_ratio"] - 1e-4:
                    win = "neural"
                elif info["linear_fit"]["worst_ratio"] < d_m8["worst_ratio"] - 1e-4:
                    win = "linear"
                else:
                    win = "tie"
            _add_cmp(
                f"p2b_delay1_{pname}",
                "p2b_one_step_delay",
                pname,
                "1_step_delay_same_P_delay",
                "warmstart_8relu_delay_aware",
                "delay_aware_linear_q20",
                nn_ok,
                lin_ok,
                {"rho": nn_rho, "worst_ratio": d_m8["worst_ratio"]},
                {"rho": lin_rho, "worst_ratio": info["linear_fit"]["worst_ratio"]},
                win,
            )
            print(
                f"[P2B] {pname:<15} lin={lin_ok}({lin_rho}, wr={info['linear_fit']['worst_ratio']:.3f}) "
                f"mlp8={nn_ok}({nn_rho}, wr={d_m8['worst_ratio']:.3f}) win={win}",
                flush=True,
            )
        _flush()

    # =========================================================================
    # SECTION P3: Unknown Mass & Length (Same P_robust: Linear vs Robust Neural!)
    # =========================================================================
    print("=== [P3] Unknown Mass & Length (CartPole + Quadrotor6D, Same P_robust) ===", flush=True)
    cp_ml_specs = [
        ("pm10", CartPoleMassLengthRange(1.0, 1.0, 0.09, 0.11, 0.45, 0.55), (31, 5), 0.95, F(1, 64), F(1)),
        ("pm20", CartPoleMassLengthRange(1.0, 1.0, 0.08, 0.12, 0.40, 0.60), (63, 6), 0.975, F(1, 64), F(1)),
        ("pm25", CartPoleMassLengthRange(1.0, 1.0, 0.075, 0.125, 0.375, 0.625), (127, 7), 0.985, F(1, 64), F(1)),
        ("pm30", CartPoleMassLengthRange(1.0, 1.0, 0.07, 0.13, 0.35, 0.65), (127, 7), 0.99, F(1, 32), F(1)),
        ("all3_pm05", CartPoleMassLengthRange(0.95, 1.05, 0.095, 0.105, 0.475, 0.525), (63, 6), 0.97, F(1, 32), F(1)),
        ("all3_pm10", CartPoleMassLengthRange(0.9, 1.1, 0.09, 0.11, 0.45, 0.55), (127, 7), 0.985, F(1, 16), F(1)),
    ]
    cp_p3_jobs = []
    for tag, ml, rho_ml, rho_lmi, eps_r, lv_f in cp_ml_specs:
        corners_phys = [
            (mc, mp, lv)
            for mc in sorted({ml.m_cart_lo, ml.m_cart_hi})
            for mp in (ml.m_pole_lo, ml.m_pole_hi)
            for lv in (ml.length_lo, ml.length_hi)
        ]
        corner_fns = [
            (lambda s, u, mc=mc, mp=mp, lv=lv: list(cartpole_exact_physics_step(s, u[0], m_cart=mc, m_pole=mp, length=lv)))
            for mc, mp, lv in corners_phys
        ]
        corners_ab = [linearise(fn, 4, 1) for fn in corner_fns]
        res_lmi = solve_robust_lmi(corners_ab, rho=rho_lmi)
        if res_lmi is None:
            results["p3_mass_length"]["cartpole4d"][tag] = {"lmi_feasible": False}
            continue
        p_rob, k_rob, t_lmi = res_lmi
        inv_p = spd_inverse(cholesky(p_rob) or [])
        pk = [sum(inv_p[i][j] * k_rob[0][j] for j in range(4)) for i in range(4)]
        lv_s = min((0.18 ** 2) / inv_p[2][2], (3.4 ** 2) / max(1e-12, sum(k_rob[0][i] * pk[i] for i in range(4))))
        p_int = [[int(round(v / lv_s * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(4)] for i in range(4)]
        p_int_f = [[float(v) for v in r] for r in p_int]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]
        w_r8 = train_warmstart_mlp_controller(
            corner_fns, p_int_f, 4096.0 * float(lv_f), k_rob, hidden=8, u_clamps=[4.0], seed=4100 + len(tag), steps=180, batch=96
        )
        cp_p3_jobs.append((tag, ml, rho_ml, eps_r, lv_f, t_lmi, p_int, k_q20, w_r8))

    # Quadrotor6D uncertain (mass, arm_length)
    q6_b = load_plant_bundle("quadrotor6d")
    q6_pf = {k: float(v) for k, v in q6_b["params"].items()}
    q6_p3_jobs = []
    for pct, rho_ml, rho_lmi, eps_r, lv_f in (
        (0.05, (63, 6), 0.96, F(1, 16), F(1)),
        (0.10, (127, 7), 0.975, F(1, 16), F(1)),
        (0.15, (127, 7), 0.985, F(1, 8), F(1, 2)),
        (0.20, (127, 7), 0.99, F(1, 8), F(1, 2)),
    ):
        tag = f"pm{int(pct * 100):02d}"
        corners_dm_dl = [(1.0 - pct, 1.0 - pct), (1.0 - pct, 1.0 + pct), (1.0 + pct, 1.0 - pct), (1.0 + pct, 1.0 + pct)]
        corner_fns = [(lambda s, u, dm=dm, dl=dl: _q6_step_ml(q6_pf, s, u, dm, dl)) for dm, dl in corners_dm_dl]
        corners_ab = [linearise(fn, 6, 2) for fn in corner_fns]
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
        p_int_f = [[float(v) for v in r] for r in p_int]
        k_q20 = [[int(round(v * (1 << 20))) for v in r] for r in k_rob]
        w_r8 = train_warmstart_mlp_controller(
            corner_fns, p_int_f, 4096.0 * float(lv_f), k_rob, hidden=8, u_clamps=[4.0, 4.0], seed=4200 + int(pct * 100), steps=180, batch=96
        )
        q6_p3_jobs.append((tag, pct, rho_ml, eps_r, lv_f, t_lmi, p_int, k_q20, w_r8))

    with _gpu_lock(lock_path):
        for tag, ml, rho_ml, eps_r, lv_f, t_lmi, p_int, k_q20, w_r8 in cp_p3_jobs:
            sy_l = cartpole_uncertain_mass_length_loop(
                ml, controller_kind="linear", linear_k_q20=k_q20, p_override=p_int, c_override=4096,
                level=lv_f, rho=rho_ml, eps_ratio=eps_r, use_clamp=False, name=f"cp_ml_{tag}_lin",
            )
            ce_l, t_l, e_l = _try_cuda(sy_l, iterations=75, aggressive_prune=True)
            if ce_l is not None:
                certified_pairs[f"p3_cp_ml_{tag}_linear"] = (sy_l, ce_l)

            sy_n = cartpole_uncertain_mass_length_loop(
                ml, controller_kind="mlp", mlp_weights=w_r8, p_override=p_int, c_override=4096,
                level=lv_f, rho=rho_ml, eps_ratio=eps_r, use_clamp=False, name=f"cp_ml_{tag}_mlp8",
            )
            ce_n, t_n, e_n = _try_cuda(sy_n, iterations=75, aggressive_prune=True)
            if ce_n is not None:
                certified_pairs[f"p3_cp_ml_{tag}_mlp8"] = (sy_n, ce_n)
                split_keys.add(f"p3_cp_ml_{tag}_mlp8")

            results["p3_mass_length"]["cartpole4d"][tag] = {
                "lmi_feasible": True,
                "lmi_margin": round(t_lmi, 6),
                "rho": f"{rho_ml[0]}/{1 << rho_ml[1]}",
                "eps_ratio": f"{eps_r.numerator}/{eps_r.denominator}",
                "linear": {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": t_l, "error": e_l},
                "mlp8_same_P_robust": {"certified": ce_n is not None, "dim": sy_n.dim, "time_s": t_n, "error": e_n},
            }
            win = (
                "both_failed"
                if (ce_l is None and ce_n is None)
                else ("linear" if ce_n is None else ("neural" if ce_l is None else "tie"))
            )
            _add_cmp(
                f"p3_cp_ml_{tag}",
                "p3_mass_length",
                "cartpole4d",
                f"unknown_mass_length_{tag}_same_P_robust",
                "warmstart_robust_8relu",
                "robust_lmi_linear_q20",
                ce_n is not None,
                ce_l is not None,
                {"dim": sy_n.dim},
                {"dim": sy_l.dim},
                win,
            )
            print(f"[P3-CP] {tag:<10} lin={ce_l is not None} mlp8_sameP={ce_n is not None} win={win}", flush=True)

        for tag, pct, rho_ml, eps_r, lv_f, t_lmi, p_int, k_q20, w_r8 in q6_p3_jobs:
            # Try level=lv_f first; if linear fails and lv_f == 1, also record exact outcome cleanly.
            sy_l = quadrotor6d_uncertain_mass_length_loop(
                mass_rel_err=pct, length_rel_err=pct, controller_kind="linear", linear_k_q20=k_q20,
                p_override=p_int, c_override=4096, level=lv_f, rho=rho_ml, eps_ratio=eps_r, name=f"q6_ml_{tag}_lin",
            )
            ce_l, t_l, e_l = _try_cuda(sy_l, iterations=75, aggressive_prune=True)
            if ce_l is not None:
                certified_pairs[f"p3_q6_ml_{tag}_linear"] = (sy_l, ce_l)

            sy_n = quadrotor6d_uncertain_mass_length_loop(
                mass_rel_err=pct, length_rel_err=pct, controller_kind="mlp", mlp_weights=w_r8,
                p_override=p_int, c_override=4096, level=lv_f, rho=rho_ml, eps_ratio=eps_r, name=f"q6_ml_{tag}_mlp8",
            )
            ce_n, t_n, e_n = _try_cuda(sy_n, iterations=75, aggressive_prune=True)
            if ce_n is not None:
                certified_pairs[f"p3_q6_ml_{tag}_mlp8"] = (sy_n, ce_n)
                split_keys.add(f"p3_q6_ml_{tag}_mlp8")

            results["p3_mass_length"]["quadrotor6d"][tag] = {
                "lmi_feasible": True,
                "lmi_margin": round(t_lmi, 6),
                "rho": f"{rho_ml[0]}/{1 << rho_ml[1]}",
                "eps_ratio": f"{eps_r.numerator}/{eps_r.denominator}",
                "level_scale": float(lv_f),
                "linear": {"certified": ce_l is not None, "dim": sy_l.dim, "time_s": t_l, "error": e_l},
                "mlp8_same_P_robust": {"certified": ce_n is not None, "dim": sy_n.dim, "time_s": t_n, "error": e_n},
            }
            win = (
                "both_failed"
                if (ce_l is None and ce_n is None)
                else ("linear" if ce_n is None else ("neural" if ce_l is None else "tie"))
            )
            _add_cmp(
                f"p3_q6_ml_{tag}",
                "p3_mass_length",
                "quadrotor6d",
                f"unknown_mass_length_{tag}_same_P_robust",
                "warmstart_robust_8relu",
                "robust_lmi_linear_q20",
                ce_n is not None,
                ce_l is not None,
                {"dim": sy_n.dim},
                {"dim": sy_l.dim},
                win,
            )
            print(f"[P3-Q6] {tag:<10} lin={ce_l is not None} mlp8_sameP={ce_n is not None} win={win}", flush=True)
        _flush()

    # =========================================================================
    # SECTION P4A: CartPole Width Scaling (H = 8, 16, 24, 32, 48, 64 ReLU) & Browser Cliff
    # =========================================================================
    print("=== [P4A] CartPole Width Scaling H=8,16,24,32,48,64 ReLU & Browser 3-Axis Cliff ===", flush=True)
    cp_b = load_plant_bundle("cartpole4d")
    cp_sf = plant_step_float("cartpole4d", cp_b["params"])
    cp_pf = [[float(v) for v in r] for r in cp_b["p"]]
    cp_u_cl = [float(u) for u in cp_b["u_clamps"]]
    cp_lin = fit_best_linear_controller(cp_sf, 4, 1, cp_pf, float(cp_b["c"]), cp_u_cl, quantize_q411=False)

    width_models: List[Tuple[int, Any, Dict[str, Any]]] = []
    for H in (8, 16, 24, 32, 48, 64):
        w_h = train_warmstart_mlp_controller(
            [cp_sf], cp_pf, float(cp_b["c"]), cp_lin["k_float"], hidden=H, u_clamps=cp_u_cl, seed=5000 + H, steps=180, batch=96
        )
        diag_h = eval_policy_on_ellipsoid(
            cp_sf, cp_pf, float(cp_b["c"]), lambda s, w=w_h: _eval_mlp_q20(w, s), cp_u_cl, samples=500, seed=11
        )
        width_models.append((H, w_h, diag_h))

    with _gpu_lock(lock_path):
        # Also include linear baseline on exact same CartPole spec for direct table reference.
        sy_cp_lin = cartpole4d_loop(
            linear_k_q20=cp_lin["k_q20"], rho=(31, 5), eps=1073,
            actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d_width0_linear",
        )
        ce_cp_lin, t_cp_lin, e_cp_lin = _try_cuda(sy_cp_lin, iterations=70, aggressive_prune=True)
        if ce_cp_lin is not None:
            certified_pairs["p4a_width_0_linear"] = (sy_cp_lin, ce_cp_lin)
            split_keys.add("p4a_width_0_linear")
        results["p4a_cartpole_width_scaling"]["linear_baseline"] = {
            "hidden": 0,
            "dim": sy_cp_lin.dim,
            "certified_31_32": ce_cp_lin is not None,
            "search_s": t_cp_lin,
            "worst_ratio": cp_lin["worst_ratio"],
            "sharpest_certified_rho": "30/32",
            "error": e_cp_lin,
        }

        for H, w_h, diag_h in width_models:
            sy_h = cartpole4d_loop(
                mlp_weights=w_h, rho=(31, 5), eps=1073,
                actuator_error=F(1, 1024), use_clamp=True, name=f"cartpole4d_relu{H}",
            )
            ce_h, t_h, e_h = _try_cuda(sy_h, iterations=75, aggressive_prune=True)
            key_h = f"p4a_width_H{H}"
            if ce_h is not None:
                certified_pairs[key_h] = (sy_h, ce_h)
                split_keys.add(key_h)
            # For H = 32, also test sharper rho = 30/32 and 29/32 against linear's 30/32 ceiling!
            rho30_ok, rho29_ok = None, None
            if H == 32 and ce_h is not None:
                sy30 = cartpole4d_loop(
                    mlp_weights=w_h, rho=(30, 5), eps=1073,
                    actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d_relu32_30_32",
                )
                ce30, _, _ = _try_cuda(sy30, iterations=75, aggressive_prune=True)
                rho30_ok = ce30 is not None
                if ce30 is not None:
                    certified_pairs["p4a_width_H32_30_32"] = (sy30, ce30)
                    split_keys.add("p4a_width_H32_30_32")
                sy29 = cartpole4d_loop(
                    mlp_weights=w_h, rho=(29, 5), eps=1073,
                    actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d_relu32_29_32",
                )
                ce29, _, _ = _try_cuda(sy29, iterations=75, aggressive_prune=True)
                rho29_ok = ce29 is not None
                if ce29 is not None:
                    certified_pairs["p4a_width_H32_29_32"] = (sy29, ce29)

            results["p4a_cartpole_width_scaling"][f"H{H}"] = {
                "hidden": H,
                "dim": sy_h.dim,
                "n_relu_total": sum(1 for op in sy_h.ops if op.kind == "relu"),
                "certified_31_32": ce_h is not None,
                "certified_30_32": rho30_ok,
                "certified_29_32": rho29_ok,
                "search_s": t_h,
                "worst_ratio": diag_h["worst_ratio"],
                "main_terms": len(ce_h.main.terms) if ce_h is not None else None,
                "error": e_h,
            }
            if ce_h is None:
                win = "linear" if ce_cp_lin is not None else "both_failed"
            elif H == 32 and rho29_ok:
                win = "neural"
            elif diag_h["worst_ratio"] < cp_lin["worst_ratio"] - 1e-4:
                win = "neural"
            elif cp_lin["worst_ratio"] < diag_h["worst_ratio"] - 1e-4:
                win = "linear"
            else:
                win = "tie"
            _add_cmp(
                f"p4a_cartpole_H{H}_vs_linear",
                "p4a_width_scaling",
                "cartpole4d",
                f"nominal_cartpole_H{H}_relu_vs_linear",
                f"warmstart_{H}relu",
                "best_linear_q20",
                ce_h is not None,
                ce_cp_lin is not None,
                {"worst_ratio": diag_h["worst_ratio"], "rho_30_32": rho30_ok, "rho_29_32": rho29_ok},
                {"worst_ratio": cp_lin["worst_ratio"], "rho_30_32": True, "rho_29_32": False},
                win,
            )
            print(
                f"[P4A] H={H:2d} dim={sy_h.dim:2d} cert31={ce_h is not None} ({t_h:.2f}s) "
                f"wr={diag_h['worst_ratio']:.4f} vs lin={cp_lin['worst_ratio']:.4f} "
                f"rho30={rho30_ok} rho29={rho29_ok} win={win}",
                flush=True,
            )
        _flush()

    # =========================================================================
    # SECTION P4B: Larger Nonlinear Regions (Warm-Started 16/32-ReLU vs Best Linear)
    # =========================================================================
    print("=== [P4B] Larger Nonlinear Regions (Warm-Started 16/32-ReLU vs Best Linear) ===", flush=True)
    p4b_targets = [
        ("cartpole4d", F(3), (31, 5), F(1, 64), (16, 32)),
        ("cartpole4d", F(4), (63, 6), F(1, 32), (16, 32)),
        ("symplectic4d", F(8), (63, 6), F(1, 32), (16, 32)),
        ("symplectic4d", F(16), (63, 6), F(1, 32), (16, 32)),
        ("lindblad2q4d", F(1), (31, 5), F(1, 64), (16,)),
        ("lindblad2q4d", F(2), (63, 6), F(1, 32), (16,)),
        ("quadrotor6d", F(1), (127, 7), F(1, 8), (16,)),
        ("quadrotor6d", F(2), (127, 7), F(1, 8), (16,)),
    ]
    p4b_jobs = []
    for pname, lv, rho_r, eps_r, widths in p4b_targets:
        b = load_plant_bundle(pname)
        sf = plant_step_float(pname, b["params"])
        pf = [[float(v) for v in r] for r in b["p"]]
        u_cl = [float(u) for u in b["u_clamps"]]
        c_lv = float(b["c"]) * float(lv)
        if pname == "quadrotor6d":
            k_loc_q20 = shipped_local_linear_k(pname)
            k_f = [[w / float(1 << 20) for w in row] for row in k_loc_q20]
            d_lin = eval_policy_on_ellipsoid(
                sf, pf, c_lv, lambda s, kf=k_f: [sum(wi * si for wi, si in zip(r, s)) for r in kf], u_cl, samples=400, seed=7
            )
            lin_info = {"k_q20": k_loc_q20, "k_float": k_f, **d_lin}
        else:
            lin_info = fit_best_linear_controller(sf, b["n"], b["m"], pf, c_lv, u_cl, quantize_q411=False)
        w_dict = {}
        for H in widths:
            w_h = train_warmstart_mlp_controller(
                [sf], pf, c_lv, lin_info["k_float"], hidden=H, u_clamps=u_cl, seed=6000 + int(lv) * 100 + H, steps=220, batch=96
            )
            d_h = eval_policy_on_ellipsoid(
                sf, pf, c_lv, lambda s, w=w_h: _eval_mlp_q20(w, s), u_cl, samples=400, seed=7
            )
            w_dict[H] = (w_h, d_h)
        p4b_jobs.append((pname, lv, rho_r, eps_r, lin_info, w_dict))

    with _gpu_lock(lock_path):
        for pname, lv, rho_r, eps_r, lin_info, w_dict in p4b_jobs:
            key_p = f"{pname}_x{int(lv)}"
            use_cl_lin = lin_info["max_u_clamp_frac"] >= 0.95
            sy_l = harder_loop(
                pname, controller_kind="linear", linear_k_q20=lin_info["k_q20"], level=lv,
                rho=rho_r, eps_ratio=eps_r, use_clamp=use_cl_lin, name=f"p4b_{key_p}_lin",
            )
            ce_l, t_l, e_l = _try_cuda(sy_l, iterations=75, aggressive_prune=True)
            if ce_l is not None:
                certified_pairs[f"p4b_{key_p}_linear"] = (sy_l, ce_l)
            row_r: Dict[str, Any] = {
                "plant": pname,
                "level_scale": int(lv),
                "rho": f"{rho_r[0]}/{1 << rho_r[1]}",
                "eps_ratio": f"{eps_r.numerator}/{eps_r.denominator}",
                "linear": {
                    "certified": ce_l is not None,
                    "dim": sy_l.dim,
                    "time_s": t_l,
                    "worst_ratio": lin_info["worst_ratio"],
                    "nonlin_frac": lin_info["max_nonlin_frac"],
                    "error": e_l,
                },
                "mlps": {},
            }
            for H, (w_h, d_h) in w_dict.items():
                use_cl_n = d_h["max_u_clamp_frac"] >= 0.95
                sy_n = harder_loop(
                    pname, controller_kind="mlp", mlp_weights=w_h, level=lv,
                    rho=rho_r, eps_ratio=eps_r, use_clamp=use_cl_n, name=f"p4b_{key_p}_mlp{H}",
                )
                ce_n, t_n, e_n = _try_cuda(sy_n, iterations=75, aggressive_prune=True)
                if ce_n is not None:
                    certified_pairs[f"p4b_{key_p}_mlp{H}"] = (sy_n, ce_n)
                    if sy_n.dim >= 25:
                        split_keys.add(f"p4b_{key_p}_mlp{H}")
                row_r["mlps"][f"H{H}"] = {
                    "certified": ce_n is not None,
                    "dim": sy_n.dim,
                    "time_s": t_n,
                    "worst_ratio": d_h["worst_ratio"],
                    "nonlin_frac": d_h["max_nonlin_frac"],
                    "error": e_n,
                }
                if ce_l is None and ce_n is None:
                    win = "both_failed"
                elif ce_l is not None and ce_n is None:
                    win = "linear"
                elif ce_n is not None and ce_l is None:
                    win = "neural"
                elif d_h["worst_ratio"] < lin_info["worst_ratio"] - 1e-4:
                    win = "neural"
                elif lin_info["worst_ratio"] < d_h["worst_ratio"] - 1e-4:
                    win = "linear"
                else:
                    win = "tie"
                _add_cmp(
                    f"p4b_{key_p}_H{H}_vs_linear",
                    "p4b_larger_regions",
                    pname,
                    f"region_x{int(lv)}_H{H}_vs_linear",
                    f"warmstart_{H}relu",
                    "best_linear_q20",
                    ce_n is not None,
                    ce_l is not None,
                    {"worst_ratio": d_h["worst_ratio"], "nonlin_frac": d_h["max_nonlin_frac"]},
                    {"worst_ratio": lin_info["worst_ratio"], "nonlin_frac": lin_info["max_nonlin_frac"]},
                    win,
                )
                print(
                    f"[P4B] {key_p:<16} lin={ce_l is not None}({lin_info['worst_ratio']:.3f}) "
                    f"H{H}={ce_n is not None}({d_h['worst_ratio']:.3f}) nl={lin_info['max_nonlin_frac']:.3f} win={win}",
                    flush=True,
                )
            results["p4b_larger_regions"][key_p] = row_r
        _flush()

    # Save lossless exact certificates off-repo if requested.
    if certs_out_json is not None:
        certs_out_json.parent.mkdir(parents=True, exist_ok=True)
        certs_out_json.write_text(
            json.dumps({k: {"system": serialize_system(s), "cert": serialize_certificate(c)} for k, (s, c) in certified_pairs.items()}),
            encoding="utf-8",
        )

    # =========================================================================
    # DUAL-KERNEL VERIFICATION (Outside GPU Lock: nanoda_lib mono+split + Lean v4.37.0)
    # =========================================================================
    if verify_kernels and certified_pairs:
        print(f"=== [VERIFY] Dual-kernel verifying {len(certified_pairs)} exact certificates (split on {len(split_keys)}) ===", flush=True)
        with tempfile.TemporaryDirectory(prefix="pp-gpu2-local-lean-") as td:
            runner = LeanRunner(locate_lean(), Path(td))
            for k_name, (sy, ce) in sorted(certified_pairs.items()):
                do_sp = k_name in split_keys
                to_s = 240 if sy.dim >= 45 else 120
                krec = _verify_cert_dual_kernel_safe(sy, ce, verify_split=do_sp, lean_runner=runner, timeout_s=to_s)
                results["kernel_verifications"][k_name] = krec
                m_ms = krec["monolithic_nanoda"].get("wasm_elapsed_ms", "FAIL")
                m_mb = krec["monolithic_nanoda"].get("wasm_linear_mem_mb", "FAIL")
                sp_info = ""
                if "split_nanoda" in krec:
                    sp = krec["split_nanoda"]
                    sp_info = f" | split({sp.get('identity_count')}): {sp.get('max_file_wasm_ms')}ms/{sp.get('max_file_wasm_mem_mb')}MB ok3={sp.get('browser_3axis_ok')}"
                print(
                    f"[VERIFY] {k_name:<34} dim={sy.dim:2d} dual_ok={krec['dual_kernel_zero_axiom_ok']} "
                    f"mono={m_ms}ms/{m_mb}MB lean={krec.get('lean_v437', {}).get('kernel_ms')}ms{sp_info}",
                    flush=True,
                )
                _flush()

    results["verified_certificate_count"] = sum(
        1 for r in results["kernel_verifications"].values() if r.get("dual_kernel_zero_axiom_ok")
    )
    results["pairwise_comparison_count"] = len(results["pairwise_comparisons"])
    results["pairwise_summary"] = {
        w: sum(1 for c in results["pairwise_comparisons"] if c["winner"] == w)
        for w in ("linear", "tie", "neural", "both_failed")
    }
    results["wall_s"] = round(time.perf_counter() - t_start, 2)
    assert_local_gpu_receipt_valid(results)
    _flush()
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GPU-2 Local RTX 5090 FP64 PTX Pilot & Campaign CLI (0.00 CU)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pil = sub.add_parser("pilot", help="Run the 4 pre-registered local RTX 5090 pilot checks")
    p_pil.add_argument("--lock", type=Path, default=None, help="Optional flock path to serialize local GPU access")
    p_pil.add_argument("--out", type=Path, required=True, help="Output JSON receipt path")
    p_pil.add_argument("--no-kernel-verify", action="store_true")

    p_cam = sub.add_parser("campaign", help="Run full P2-P4 local RTX 5090 campaign")
    p_cam.add_argument("--lock", type=Path, default=None, help="Optional flock path to serialize local GPU access")
    p_cam.add_argument("--out", type=Path, required=True, help="Output JSON receipt path")
    p_cam.add_argument("--certs-out", type=Path, default=None, help="Optional exact integer certificate dump JSON")
    p_cam.add_argument("--no-kernel-verify", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "pilot":
        rep = run_local_rtx5090_pilot(
            lock_path=args.lock,
            out_json=args.out,
            verify_kernels=not args.no_kernel_verify,
        )
        print(
            f"PILOT COMPLETE: verdict={rep['pilot_verdict']} ({rep['pilot_go_checks_passed']}/4), "
            f"verified_certs={rep['verified_certificate_count']}, wall={rep['wall_s']}s",
            flush=True,
        )
        return 0 if rep["pilot_verdict"] == "GO" else 1
    if args.cmd == "campaign":
        rep = run_local_rtx5090_campaign(
            lock_path=args.lock,
            out_json=args.out,
            certs_out_json=args.certs_out,
            verify_kernels=not args.no_kernel_verify,
        )
        print(
            f"CAMPAIGN COMPLETE: verified_certs={rep['verified_certificate_count']}, "
            f"pairwise_comparisons={rep['pairwise_comparison_count']} ({rep['pairwise_summary']}), "
            f"wall={rep['wall_s']}s",
            flush=True,
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
