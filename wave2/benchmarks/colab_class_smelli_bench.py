#!/usr/bin/env python3
"""Gate G2-Phase2 Bounded Colab CPU High-RAM Linux Benchmark (`CNL-20261208-2E61` §5).

Pure-stdlib top-level module (zero third-party dependencies on import; `pyproject.toml`
remains `dependencies = []`). Benchmarks on ephemeral Linux `/tmp` (recording numeric
JSON telemetry ONLY; zero GPL code or external data ever copied into any repository):
  1. `CLASS v3.4.5` (`classy`) — build time, single-eval CMB C_ell + P(k) latency,
     and Linux `fork` multi-core throughput.
  2. Native Linux `fork` `smelli==2.4.3` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) — import/init
     time, single-point `global`, `ewpt`, and `fast_likelihood_quarks` latencies, and
     copy-on-write `fork` batch throughput vs Windows 11 `spawn` baseline.
  3. `candl-like==2.2.0` (MIT, strictly NOT `candl==0.0.7`) — JAX CPU JIT single-eval,
     `value_and_grad`, and `vmap` batch throughput on ACT DR6-scale CMB bandpowers.
  4. Episode Compute-Unit (CU) projection at Colab CPU High-RAM (`0.26 CU/hr`) against
     the Gate G2-Phase2 `<= 1.5 CU/episode` ceiling.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER, find_pii_or_local_paths
except ImportError:
    REQUIRED_CLASS_C_TRUST_TIER = "class_c_empirical_unverified_by_kernel"

    def find_pii_or_local_paths(text: str) -> list[str]:
        # Without the guard nothing can be called clean, so every text counts as a finding.
        return ["[pii_guard_unavailable] guards.pple_receipt could not be imported"]

SCHEMA_VERSION = "physproof-g2-colab-bench/v1"
COLAB_CPU_HIGH_RAM_CU_PER_HR = 0.26
GATE_G2_MAX_CU_PER_EPISODE = 1.5
ACT_DR6_REFERENCE_CHISQ = 695.5870410399649  # Official ACT DR6 test spectrum, A_act=1.01, P_act=0.95
ACT_DR6_REFERENCE_CHISQ_TOL = 1e-5  # Just above the 6 decimals stored in the report
WIN11_SPAWN_SMELLI_QUARKS_MS_BASELINE = 4200.0  # Measured MVW2 Win11 spawn/post-hoc baseline per eval


@dataclass(frozen=True)
class EpisodeCostProjection:
    """Projected Compute Units per Wave 2 Phase-2 episode on Colab CPU High-RAM."""

    class_evals_per_episode: int
    smelli_quarks_modes_per_episode: int
    smelli_global_modes_per_episode: int
    candl_evals_per_episode: int
    workers: int
    class_wall_s: float
    smelli_wall_s: float
    candl_wall_s: float
    fixed_init_overhead_s: float
    total_wall_s: float
    cu_per_hr: float
    projected_cu_per_episode: float
    gate_threshold_cu: float
    gate_g2_pass: bool
    headroom_factor: float


def project_episode_cu(
    *,
    class_parallel_ms_per_eval: float,
    smelli_fork_quarks_ms_per_eval: float,
    smelli_global_ms_per_eval: float,
    candl_eval_ms: float,
    init_overhead_s: float = 25.0,
    class_evals_per_episode: int = 2000,
    smelli_quarks_modes_per_episode: int = 256,
    smelli_global_modes_per_episode: int = 16,
    candl_evals_per_episode: int = 20000,
    workers: int = 8,
    cu_per_hr: float = COLAB_CPU_HIGH_RAM_CU_PER_HR,
    gate_threshold_cu: float = GATE_G2_MAX_CU_PER_EPISODE,
) -> EpisodeCostProjection:
    """Project wall-clock seconds and Colab CU/episode from measured benchmark latencies."""
    if min(
        class_parallel_ms_per_eval,
        smelli_fork_quarks_ms_per_eval,
        smelli_global_ms_per_eval,
        candl_eval_ms,
    ) < 0.0:
        raise ValueError("Latencies must be non-negative")
    if workers < 1 or cu_per_hr <= 0.0 or gate_threshold_cu <= 0.0:
        raise ValueError("workers >= 1, cu_per_hr > 0, gate_threshold_cu > 0 required")

    class_wall_s = (class_evals_per_episode * class_parallel_ms_per_eval) / 1000.0
    smelli_wall_s = (
        smelli_quarks_modes_per_episode * smelli_fork_quarks_ms_per_eval
        + smelli_global_modes_per_episode * smelli_global_ms_per_eval
    ) / 1000.0
    candl_wall_s = (candl_evals_per_episode * candl_eval_ms) / 1000.0
    total_wall_s = class_wall_s + smelli_wall_s + candl_wall_s + init_overhead_s
    projected_cu = (total_wall_s / 3600.0) * cu_per_hr
    headroom = gate_threshold_cu / max(projected_cu, 1e-12)
    return EpisodeCostProjection(
        class_evals_per_episode=class_evals_per_episode,
        smelli_quarks_modes_per_episode=smelli_quarks_modes_per_episode,
        smelli_global_modes_per_episode=smelli_global_modes_per_episode,
        candl_evals_per_episode=candl_evals_per_episode,
        workers=workers,
        class_wall_s=round(class_wall_s, 3),
        smelli_wall_s=round(smelli_wall_s, 3),
        candl_wall_s=round(candl_wall_s, 3),
        fixed_init_overhead_s=round(init_overhead_s, 3),
        total_wall_s=round(total_wall_s, 3),
        cu_per_hr=cu_per_hr,
        projected_cu_per_episode=round(projected_cu, 6),
        gate_threshold_cu=gate_threshold_cu,
        gate_g2_pass=projected_cu <= gate_threshold_cu,
        headroom_factor=round(headroom, 2),
    )


def validate_colab_bench_report(report: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for Colab CPU High-RAM G2-Phase2 telemetry JSON."""
    errs: list[str] = []
    if report.get("schema") != SCHEMA_VERSION:
        errs.append(f"unexpected schema: {report.get('schema')!r}")
    if report.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append(f"trust_tier must be {REQUIRED_CLASS_C_TRUST_TIER!r}")
    if report.get("gpl_code_copied_to_repo") is not False:
        errs.append("gpl_code_copied_to_repo must explicitly be False")

    for req in ("environment", "class_bench", "smelli_bench", "candl_bench", "cost_projection"):
        if req not in report:
            errs.append(f"missing top-level section: {req}")

    candl_sec = report.get("candl_bench", {})
    if isinstance(candl_sec, dict) and candl_sec.get("package_name") != "candl-like":
        errs.append(f"candl_bench.package_name must be 'candl-like', got {candl_sec.get('package_name')!r}")
    ref_chisq = candl_sec.get("reference_chisq") if isinstance(candl_sec, dict) else None
    if not isinstance(ref_chisq, (int, float)) or not (
        abs(ref_chisq - ACT_DR6_REFERENCE_CHISQ) <= ACT_DR6_REFERENCE_CHISQ_TOL
    ):
        errs.append(
            f"candl_bench.reference_chisq must match the official ACT DR6 value {ACT_DR6_REFERENCE_CHISQ}, got {ref_chisq!r}"
        )

    proj = report.get("cost_projection", {})
    if isinstance(proj, dict):
        cu = proj.get("projected_cu_per_episode")
        if not isinstance(cu, (int, float)) or math.isnan(cu) or cu > GATE_G2_MAX_CU_PER_EPISODE:
            errs.append(f"projected_cu_per_episode exceeds {GATE_G2_MAX_CU_PER_EPISODE}: {cu!r}")
        if proj.get("gate_g2_pass") is not True:
            errs.append("cost_projection.gate_g2_pass must be True")

    pii = find_pii_or_local_paths(json.dumps(report, sort_keys=True))
    if pii:
        errs.append(f"zero-PII violation: {pii[:5]}")
    return len(errs) == 0, errs


def _set_single_thread_blas() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "median_ms": round(statistics.median(ordered), 3),
        "mean_ms": round(statistics.mean(ordered), 3),
        "min_ms": round(ordered[0], 3),
        "p95_ms": round(ordered[p95_idx], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _class_worker_eval(params: dict[str, Any]) -> tuple[float, float]:
    """Top-level picklable/forkable CLASS worker evaluating CMB lensed TT + P(k)."""
    from classy import Class  # type: ignore

    cosmo = Class()
    cosmo.set(params)
    cosmo.compute()
    cls = cosmo.lensed_cl(2500)
    tt_200 = float(cls["tt"][200])
    if hasattr(cosmo, "get_pk_all"):
        pk_01 = float(cosmo.get_pk_all(0.1, 0.0, "linear", False))
    else:
        pk_01 = float(cosmo.pk(0.1, 0.0))
    cosmo.struct_cleanup()
    cosmo.empty()
    return tt_200, pk_01


def benchmark_class_v345(*, n_serial: int = 6, n_parallel: int = 24, workers: int = 8) -> dict[str, Any]:
    """Benchmark CLASS v3.4.5 (`classy`) serial and Linux `fork` parallel evaluation."""
    import classy  # type: ignore
    from classy import Class  # type: ignore

    base_params: dict[str, Any] = {
        "output": "tCl,pCl,lCl,mPk",
        "lensing": "yes",
        "l_max_scalars": 2500,
        "P_k_max_1/Mpc": 1.0,
        "h": 0.6736,
        "omega_b": 0.02237,
        "omega_cdm": 0.1200,
        "A_s": 2.1e-9,
        "n_s": 0.9649,
        "tau_reio": 0.0544,
    }

    # Warm-up
    t_warm0 = time.perf_counter()
    tt0, pk0 = _class_worker_eval(base_params)
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    # Serial timing across small parameter perturbations
    serial_ms: list[float] = []
    for i in range(n_serial):
        p = dict(base_params)
        p["omega_cdm"] = 0.1180 + 0.0008 * i
        p["n_s"] = 0.960 + 0.002 * i
        t0 = time.perf_counter()
        _class_worker_eval(p)
        serial_ms.append((time.perf_counter() - t0) * 1000.0)

    # Parallel multi-core throughput via native Linux fork
    batch_params = []
    for i in range(n_parallel):
        p = dict(base_params)
        p["omega_cdm"] = 0.115 + 0.0005 * i
        p["omega_b"] = 0.0220 + 0.00003 * i
        batch_params.append(p)

    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    t_par0 = time.perf_counter()
    with ctx.Pool(processes=workers) as pool:
        par_out = pool.map(_class_worker_eval, batch_params)
    par_wall_s = time.perf_counter() - t_par0
    par_ms_per_eval = (par_wall_s * 1000.0) / max(len(par_out), 1)

    c_ver = getattr(classy, "__version__", None)
    if not c_ver:
        try:
            c_ver = str(Class().version())
        except Exception:
            c_ver = "unknown"

    return {
        "ok": True,
        "version": str(c_ver),
        "observables": "tCl,pCl,lCl(l_max=2500)+mPk(k<=1/Mpc)",
        "warmup_ms": round(warmup_ms, 3),
        "reference_tt_l200": tt0,
        "reference_pk_k0p1": pk0,
        "serial": _summarize_ms(serial_ms),
        "parallel": {
            "start_method": ctx.get_start_method(),
            "workers": workers,
            "batch_size": len(par_out),
            "wall_s": round(par_wall_s, 3),
            "effective_ms_per_eval": round(par_ms_per_eval, 3),
            "evals_per_sec": round(len(par_out) / max(par_wall_s, 1e-9), 3),
            "parallel_speedup": round(_summarize_ms(serial_ms)["median_ms"] / max(par_ms_per_eval, 1e-9), 2),
        },
    }


# Module-level global populated in parent process BEFORE Linux fork() for zero-copy COW workers
_FORK_SMELLI_QUARKS_GL: Any = None


def _smelli_fork_worker(theta_4d: tuple[float, float, float, float]) -> float:
    import wilson  # type: ignore

    c9, c10, c9p, c10p = theta_4d
    w = wilson.Wilson(
        {
            "C9_bsmumu": c9,
            "C10_bsmumu": c10,
            "C9p_bsmumu": c9p,
            "C10p_bsmumu": c10p,
        },
        scale=4.8,
        eft="WET",
        basis="flavio",
    )
    pp = _FORK_SMELLI_QUARKS_GL.parameter_point(w)
    return float(pp.log_likelihood_global())


def _make_smeft_warsaw_point(idx: int) -> Any:
    """Valid UV SMEFT Warsaw Wilson point at Lambda = 1 TeV (runs down to EWPO & WET)."""
    import wilson  # type: ignore

    s = 1e-8 * (idx + 1)
    return wilson.Wilson(
        {
            "lq1_2223": -5e-9 + 0.5 * s,
            "qe_2322": 3e-9 - 0.3 * s,
            "phil1_22": 1e-9 + 0.2 * s,
            "phiWB": -1e-9 + 0.1 * s,
        },
        scale=1000.0,
        eft="SMEFT",
        basis="Warsaw",
    )


def _make_wet_4d_point(idx: int) -> Any:
    import wilson  # type: ignore

    s = 0.05 * (idx + 1)
    return wilson.Wilson(
        {
            "C9_bsmumu": -0.4 + s,
            "C10_bsmumu": 0.1 - 0.5 * s,
            "C9p_bsmumu": 0.02 * idx,
            "C10p_bsmumu": -0.02 * idx,
        },
        scale=4.8,
        eft="WET",
        basis="flavio",
    )


def benchmark_smelli_fork(*, n_serial: int = 5, n_batch: int = 32, workers: int = 8) -> dict[str, Any]:
    """Benchmark native Linux `fork` `smelli==2.4.3` with BLAS threads locked to 1."""
    global _FORK_SMELLI_QUARKS_GL

    _set_single_thread_blas()
    t_imp0 = time.perf_counter()
    import smelli  # type: ignore

    import_s = time.perf_counter() - t_imp0

    # 1. Init & single-point full global likelihood (requires UV SMEFT Warsaw point)
    t_g0 = time.perf_counter()
    gl_global = smelli.GlobalLikelihood()
    init_global_s = time.perf_counter() - t_g0
    avail_likes = sorted(list(getattr(gl_global, "fast_likelihoods", {}).keys()))

    # 2. Init quarks & ewpt subsets
    quarks_key = "fast_likelihood_quarks.yaml"
    ewpt_candidates = [k for k in avail_likes if "ewpt" in k.lower()]
    ewpt_key = ewpt_candidates[0] if ewpt_candidates else None

    t_q0 = time.perf_counter()
    gl_quarks = smelli.GlobalLikelihood(include_likelihoods=[quarks_key])
    init_quarks_s = time.perf_counter() - t_q0

    init_ewpt_s = 0.0
    gl_ewpt = None
    if ewpt_key is not None:
        t_e0 = time.perf_counter()
        gl_ewpt = smelli.GlobalLikelihood(include_likelihoods=[ewpt_key])
        init_ewpt_s = time.perf_counter() - t_e0

    # Warm-up + serial timing for global (SMEFT), ewpt (SMEFT), quarks (WET 4D)
    _ = gl_global.parameter_point(_make_smeft_warsaw_point(0)).log_likelihood_global()
    global_ms: list[float] = []
    for i in range(max(3, n_serial)):
        t0 = time.perf_counter()
        _ = gl_global.parameter_point(_make_smeft_warsaw_point(i + 1)).log_likelihood_global()
        global_ms.append((time.perf_counter() - t0) * 1000.0)

    ewpt_ms: list[float] = []
    if gl_ewpt is not None:
        _ = gl_ewpt.parameter_point(_make_smeft_warsaw_point(0)).log_likelihood_global()
        for i in range(n_serial):
            t0 = time.perf_counter()
            _ = gl_ewpt.parameter_point(_make_smeft_warsaw_point(i + 1)).log_likelihood_global()
            ewpt_ms.append((time.perf_counter() - t0) * 1000.0)

    _ = gl_quarks.parameter_point(_make_wet_4d_point(0)).log_likelihood_global()
    quarks_ms: list[float] = []
    for i in range(n_serial):
        t0 = time.perf_counter()
        _ = gl_quarks.parameter_point(_make_wet_4d_point(i + 1)).log_likelihood_global()
        quarks_ms.append((time.perf_counter() - t0) * 1000.0)

    # Native Linux fork() COW batch evaluation (parent holds initialized gl_quarks)
    _FORK_SMELLI_QUARKS_GL = gl_quarks
    pts = [
        (-0.8 + 0.05 * i, 0.2 - 0.01 * i, -0.1 + 0.008 * i, 0.05 - 0.004 * i)
        for i in range(n_batch)
    ]
    ctx = mp.get_context("fork")
    t_fork0 = time.perf_counter()
    with ctx.Pool(processes=workers) as pool:
        ll_vals = pool.map(_smelli_fork_worker, pts)
    fork_wall_s = time.perf_counter() - t_fork0
    fork_ms_per_eval = (fork_wall_s * 1000.0) / max(len(ll_vals), 1)
    _FORK_SMELLI_QUARKS_GL = None

    return {
        "ok": True,
        "version": str(getattr(smelli, "__version__", "unknown")),
        "available_fast_likelihoods": avail_likes,
        "import_s": round(import_s, 3),
        "init_global_s": round(init_global_s, 3),
        "init_quarks_s": round(init_quarks_s, 3),
        "init_ewpt_s": round(init_ewpt_s, 3),
        "global_serial": _summarize_ms(global_ms),
        "ewpt_serial": _summarize_ms(ewpt_ms) if ewpt_ms else None,
        "ewpt_key": ewpt_key,
        "quarks_serial": _summarize_ms(quarks_ms),
        "quarks_fork_batch": {
            "start_method": "fork",
            "workers": workers,
            "batch_size": len(ll_vals),
            "wall_s": round(fork_wall_s, 3),
            "effective_ms_per_eval": round(fork_ms_per_eval, 3),
            "evals_per_sec": round(len(ll_vals) / max(fork_wall_s, 1e-9), 3),
            "speedup_vs_serial": round(_summarize_ms(quarks_ms)["median_ms"] / max(fork_ms_per_eval, 1e-9), 2),
            "speedup_vs_win11_spawn_baseline": round(
                WIN11_SPAWN_SMELLI_QUARKS_MS_BASELINE / max(fork_ms_per_eval, 1e-9), 2
            ),
            "sample_ll_first": round(ll_vals[0], 5),
        },
    }


def benchmark_candl_like_act_dr6(*, n_evals: int = 100, vmap_batch: int = 256) -> dict[str, Any]:
    """Benchmark MIT `candl-like==2.2.0` + MIT `candl_data` official ACT DR6 TT/TE/EE on JAX CPU."""
    import importlib.metadata as md
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import numpy as np  # type: ignore
    import candl  # type: ignore
    import candl_data  # type: ignore

    jax.config.update("jax_enable_x64", True)
    pkg_ver = md.version("candl-like")
    data_ver = getattr(candl_data, "__version__", "unknown")

    t_init0 = time.perf_counter()
    like = candl.Like(candl_data.ACT_DR6_TTTEEE, feedback=False)
    # Note: candl-like==2.2.0's built-in GaussianPrior.log_like passes a Python list to
    # jnp.atleast_1d(), which raises TypeError under JAX >= 0.6. Clear built-in prior wrappers
    # and evaluate the exact ACT DR6 Gaussian priors (A_act, tau) directly in JAX float64.
    like.priors = []
    init_s = time.perf_counter() - t_init0

    # Load official ACT DR6 test spectrum bundled with MIT candl_data for exact reference verification
    test_spec_path = Path(candl_data.data_path) / "tests" / "ACT_DR6_TTTEEE_test_spec.txt"
    spec_arr = np.loadtxt(test_spec_path)
    ells = spec_arr[:, 0].astype(np.float64)
    tt = spec_arr[:, 1].astype(np.float64)
    te = spec_arr[:, 2].astype(np.float64)
    ee = spec_arr[:, 3].astype(np.float64)

    base_dl = {
        "ell": jnp.asarray(ells, dtype=jnp.float64),
        "TT": jnp.asarray(tt, dtype=jnp.float64),
        "TE": jnp.asarray(te, dtype=jnp.float64),
        "EE": jnp.asarray(ee, dtype=jnp.float64),
    }

    @jax.jit
    def eval_logl(a_act: Any, p_act: Any) -> Any:
        tau_val = jnp.array(0.0566, dtype=jnp.float64)
        pars = {
            "Dl": base_dl,
            "A_act": a_act,
            "P_act": p_act,
            "tau": tau_val,
        }
        ll_data = like.log_like(pars)
        ll_prior = -0.5 * (((a_act - 1.0) / 0.003) ** 2 + ((tau_val - 0.0566) / 0.0058) ** 2)
        return ll_data + ll_prior

    @jax.jit
    def eval_chisq(a_act: Any, p_act: Any) -> Any:
        pars = {
            "Dl": base_dl,
            "A_act": a_act,
            "P_act": p_act,
            "tau": jnp.array(0.0566, dtype=jnp.float64),
        }
        return like.chi_square(pars)

    vg_fn = jax.jit(jax.value_and_grad(eval_logl, argnums=(0, 1)))
    vmap_fn = jax.jit(jax.vmap(eval_logl, in_axes=(0, 0)))

    # Compile warm-up & evaluate the official ACT DR6 reference chi^2 (checked by validate_colab_bench_report)
    t_jit0 = time.perf_counter()
    ref_chisq = float(eval_chisq(jnp.array(1.01), jnp.array(0.95)).block_until_ready())
    val0 = float(eval_logl(jnp.array(1.01), jnp.array(0.95)).block_until_ready())
    val_g, (g0, g1) = vg_fn(jnp.array(1.01), jnp.array(0.95))
    _ = float(val_g.block_until_ready())
    jit_compile_s = time.perf_counter() - t_jit0

    # Single-eval JIT latency
    a_vals = jnp.linspace(0.99, 1.02, n_evals, dtype=jnp.float64)
    p_vals = jnp.linspace(0.94, 1.02, n_evals, dtype=jnp.float64)
    single_ms: list[float] = []
    for i in range(n_evals):
        t0 = time.perf_counter()
        _ = eval_logl(a_vals[i], p_vals[i]).block_until_ready()
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    # Value+grad latency
    grad_ms: list[float] = []
    for i in range(min(50, n_evals)):
        t0 = time.perf_counter()
        vg_out = vg_fn(a_vals[i], p_vals[i])
        _ = vg_out[0].block_until_ready()
        grad_ms.append((time.perf_counter() - t0) * 1000.0)

    # Vmap batch latency
    b_a = jnp.linspace(0.99, 1.02, vmap_batch, dtype=jnp.float64)
    b_p = jnp.linspace(0.94, 1.02, vmap_batch, dtype=jnp.float64)
    _ = vmap_fn(b_a, b_p).block_until_ready()
    vmap_ms_list: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = vmap_fn(b_a, b_p).block_until_ready()
        vmap_ms_list.append((time.perf_counter() - t0) * 1000.0)
    vmap_med_batch_ms = statistics.median(vmap_ms_list)
    vmap_ms_per_eval = vmap_med_batch_ms / vmap_batch

    return {
        "ok": True,
        "package_name": "candl-like",
        "version": pkg_ver,
        "data_package": "candl_data",
        "data_version": str(data_ver),
        "data_license": "MIT",
        "dataset": "ACT_DR6_TTTEEE",
        "jax_version": str(jax.__version__),
        "jax_backend": str(jax.default_backend()),
        "n_bandpower_bins": int(getattr(like, "N_bins_total", 135)),
        "ell_range": [int(ells[0]), int(ells[-1])],
        "init_s": round(init_s, 3),
        "jit_compile_s": round(jit_compile_s, 3),
        "reference_chisq": round(ref_chisq, 6),
        "official_test_chisq": 695.587041,
        "reference_chisq_abs_err": round(abs(ref_chisq - ACT_DR6_REFERENCE_CHISQ), 8),
        "reference_logl": round(val0, 6),
        "reference_grad": [round(float(g0), 6), round(float(g1), 6)],
        "single_jit": _summarize_ms(single_ms),
        "value_and_grad_jit": _summarize_ms(grad_ms),
        "vmap_batch": {
            "batch_size": vmap_batch,
            "median_batch_ms": round(vmap_med_batch_ms, 3),
            "effective_ms_per_eval": round(vmap_ms_per_eval, 6),
            "evals_per_sec": round(1000.0 / max(vmap_ms_per_eval, 1e-9), 1),
        },
    }


def run_linux_benchmark(
    *,
    class_install_s: float = 0.0,
    workers: int | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run all three Gate G2-Phase2 Linux CPU High-RAM benchmarks and emit telemetry."""
    if find_pii_or_local_paths(""):
        raise RuntimeError(
            "PII guard unavailable: copy the guards/ package along with this file and run from the "
            "repository root with `python -m wave2.benchmarks.colab_class_smelli_bench`"
        )
    _set_single_thread_blas()
    t_all0 = time.perf_counter()
    cpu_cnt = os.cpu_count() or 2
    n_workers = workers if workers is not None else max(1, min(cpu_cnt, 8))

    class_res = benchmark_class_v345(n_serial=6, n_parallel=max(16, n_workers * 3), workers=n_workers)
    class_res["install_build_s"] = round(class_install_s, 3)

    smelli_res = benchmark_smelli_fork(n_serial=5, n_batch=max(24, n_workers * 4), workers=n_workers)
    candl_res = benchmark_candl_like_act_dr6(n_evals=100, vmap_batch=256)

    proj = project_episode_cu(
        class_parallel_ms_per_eval=class_res["parallel"]["effective_ms_per_eval"],
        smelli_fork_quarks_ms_per_eval=smelli_res["quarks_fork_batch"]["effective_ms_per_eval"],
        smelli_global_ms_per_eval=smelli_res["global_serial"]["median_ms"],
        candl_eval_ms=candl_res["vmap_batch"]["effective_ms_per_eval"],
        init_overhead_s=smelli_res["import_s"] + smelli_res["init_global_s"] + candl_res["jit_compile_s"],
        workers=n_workers,
    )

    total_wall_s = time.perf_counter() - t_all0
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "gpl_code_copied_to_repo": False,
        "environment": {
            "os": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": cpu_cnt,
            "workers_used": n_workers,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        },
        "class_bench": class_res,
        "smelli_bench": smelli_res,
        "candl_bench": candl_res,
        "cost_projection": asdict(proj),
        "benchmark_wall_s": round(total_wall_s, 3),
        "benchmark_estimated_cu": round((total_wall_s / 3600.0) * COLAB_CPU_HIGH_RAM_CU_PER_HR, 5),
    }
    ok, errs = validate_colab_bench_report(report)
    if not ok:
        raise RuntimeError(f"Colab benchmark report failed validation: {errs}")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate G2-Phase2 Colab Linux CLASS/smelli/candl-like benchmark")
    parser.add_argument("--workers", type=int, default=None, help="Fork worker count (default min(cpu_count, 8))")
    parser.add_argument("--class-install-s", type=float, default=0.0, help="Measured CLASS install/build seconds")
    parser.add_argument("--out-json", default=None, help="Optional path to save JSON telemetry")
    args = parser.parse_args(argv)

    rep = run_linux_benchmark(
        class_install_s=args.class_install_s,
        workers=args.workers,
        out_json=Path(args.out_json) if args.out_json else None,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["cost_projection"]["gate_g2_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
