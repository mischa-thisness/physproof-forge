#!/usr/bin/env python3
"""Round 9 RING (RING-BEFORE): Day-1 First Measurement CLI (`RING-PLAN.md` Sec. 9).

Runnable on Colab L4/A100/CPU via `colab_gpu.py` (or locally on CPU for lightweight checks).
Zero top-level third-party imports; all verified permissive packages (`numpy`, `jax`,
`gwsurrogate`, `jaxNRSur`, `flowMC`, `numpyro`, `blackjax`) remain strictly lazy/optional.

Performs three Day-1 measurement gates and emits compliant `[WATCH|ring|...]` lines plus an
atomic zero-PII JSON receipt into `--out-dir`:
  1. Trap 6 precision audit (`verify_fp32_vs_fp64_likelihood`) across 20 planted signals,
     comparing FP64 CPU vs pure-FP32 and hybrid FP64-whitening + FP32-waveform evaluation
     against the `max_abs_delta_lnL < 0.01` threshold.
  2. Short checkpoint-interrupt-resume test (`SHARED.md` Sec. 4): splits a deterministic chain
     across an atomic checkpoint (`tmp -> fsync -> os.replace`), reloads via `resume=True`, and
     verifies bit-exact continuation against an uninterrupted reference chain.
  3. Timed pre-merger inference over `N` planted BBH signals (default `N=1`), measuring wall
     seconds per signal and likelihood evaluations/s to produce updated Stage 1/2/3 compute-unit
     projections for L4 (`2.33 CU/hr`) and A100 (`11.77 CU/hr`) cards.

Epistemic note: all timings, precision deltas, and CU projections are computed measurements
(`class_c_empirical_unverified_by_kernel`, `kernel_authority == 0`), never formal kernel proofs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Sequence

from campaigns.r9_ring.inspiral import (
    CalibrationPrior,
    InspiralParams,
    PRECISION_MODE_FP64,
    PRECISION_MODE_HYBRID,
    PreMergerSamplerConfig,
    RING_BEFORE_SCHEMA_VERSION,
    RING_BEFORE_TRUST_TIER,
    RingWatchEmitter,
    SKY_MODE_FIXED_CATALOG,
    SKY_MODE_FREE_PREMERGER,
    TRAP6_DELTA_LNL_THRESHOLD,
    TRAP6_MIN_PLANTED_SIGNALS,
    atomic_write_json,
    optional_dependencies_status,
    plant_premerger_signal,
    remnant_predict,
    run_checkpointed_premerger_sampler,
    verify_fp32_vs_fp64_likelihood,
)

BENCHMARK_SCHEMA_VERSION = "physproof-r9-ring-before-benchmark-v1"
DEFAULT_L4_CU_PER_HR: float = 2.33
DEFAULT_A100_CU_PER_HR: float = 11.77
_PLAN_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _detect_runtime_profile(device: str) -> dict[str, Any]:
    """Safely report optional package availability without touching local GPU unless requested."""
    deps = optional_dependencies_status()
    profile: dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "requested_device": device,
        "optional_packages": deps,
        "active_accelerator": "cpu",
    }
    if device != "cpu" and deps.get("jax", False):
        try:
            import importlib

            jax = importlib.import_module("jax")
            devs = jax.devices()
            if devs:
                profile["active_accelerator"] = str(getattr(devs[0], "platform", "cpu"))
                profile["device_kind"] = str(getattr(devs[0], "device_kind", "unknown"))
                profile["device_count"] = len(devs)
        except Exception as exc:
            profile["jax_probe_note"] = f"fallback_cpu:{type(exc).__name__}"
    return profile


def run_short_checkpoint_resume_test(
    *,
    work_dir: Path,
    backend: str = "pn_inspiral",
    precision_mode: str = PRECISION_MODE_HYBRID,
    sky_mode: str = SKY_MODE_FIXED_CATALOG,
    split_step: int = 30,
    total_steps: int = 60,
    burn_in: int = 10,
    seed: int = 20270199,
    prefer_numpy: bool = True,
) -> dict[str, Any]:
    """Verify atomic checkpoint save + `--resume` reload continuity against an uninterrupted run."""
    true_p = InspiralParams(
        m1_det=36.0,
        m2_det=29.0,
        chi1z=0.15,
        chi2z=-0.05,
        d_l_mpc=410.0,
        iota=0.45,
        phi_ref=1.1,
        psi=0.7,
        t_c_geo=1126259462.423,
        ra=1.95,
        dec=-1.27,
    )
    bundles, _acfs = plant_premerger_signal(
        true_p,
        detectors=("H1", "L1"),
        sample_rate_hz=512.0,
        window_duration_s=0.15,
        t_cut_offset_m=-10.0,
        seed=seed,
        backend=backend,
        inject_noise=True,
        prefer_numpy=prefer_numpy,
    )
    cfg = PreMergerSamplerConfig(
        run_id="ring-ckpt-test",
        plan_commit="ed9ef04",
        backend=backend,
        sampler="adaptive_mcmc",
        precision_mode=precision_mode,
        sky_mode=sky_mode,
        sample_calibration=True,
        n_chains=2,
        n_steps=total_steps,
        burn_in=burn_in,
        thin=2,
        seed=seed,
        ckpt_minutes=0.01,
        ckpt_every_steps=max(5, split_step // 2),
    )

    ref_res = run_checkpointed_premerger_sampler(bundles, true_p, cfg)

    ckpt_path = work_dir / "short_resume_test_ckpt.json"
    t0 = time.perf_counter()
    part1 = run_checkpointed_premerger_sampler(
        bundles,
        true_p,
        cfg,
        checkpoint_path=ckpt_path,
        resume=False,
        stop_after_step=split_step,
    )
    part2 = run_checkpointed_premerger_sampler(
        bundles,
        true_p,
        cfg,
        checkpoint_path=ckpt_path,
        resume=True,
    )
    elapsed_s = time.perf_counter() - t0

    same_len = len(ref_res.posterior_samples) == len(part2.posterior_samples)
    max_diff = 0.0
    if same_len:
        for r_row, p_row in zip(ref_res.posterior_samples, part2.posterior_samples):
            for k, rv in r_row.items():
                diff = abs(float(rv) - float(p_row[k]))
                if diff > max_diff:
                    max_diff = diff
    else:
        max_diff = math.inf

    bit_exact = same_len and max_diff == 0.0 and part1.steps_completed == split_step and part2.resumed_from_step == split_step
    ckpt_bytes = ckpt_path.stat().st_size if ckpt_path.is_file() else 0
    return {
        "split_step": split_step,
        "total_steps": total_steps,
        "part1_steps_completed": part1.steps_completed,
        "part2_resumed_from_step": part2.resumed_from_step,
        "part2_steps_completed": part2.steps_completed,
        "checkpoint_saves": part1.checkpoint_saves + part2.checkpoint_saves,
        "checkpoint_bytes": ckpt_bytes,
        "reference_draw_count": len(ref_res.posterior_samples),
        "resumed_draw_count": len(part2.posterior_samples),
        "max_abs_sample_diff": max_diff if math.isfinite(max_diff) else None,
        "resume_bit_exact": bit_exact,
        "elapsed_seconds": round(elapsed_s, 4),
    }


def compute_stage_cu_projections(
    seconds_per_signal: float,
    *,
    l4_cu_per_hr: float = DEFAULT_L4_CU_PER_HR,
    a100_cu_per_hr: float = DEFAULT_A100_CU_PER_HR,
    card_cu_per_hr: float | None = None,
) -> dict[str, Any]:
    """Compute Stage 1/2/3 wall-hour and CU projections from measured `seconds_per_signal`."""
    counts = {
        "stage_1_planted_30": 30,
        "stage_2_planted_600": 600,  # 300 R2 + 300 R3
        "stage_3_events_27": 27,
        "stage_3_free_sky_top3": 3,
        "total_660_runs": 660,
    }
    hrs = {k: round((n * seconds_per_signal) / 3600.0, 4) for k, n in counts.items()}
    proj: dict[str, Any] = {
        "note": "computed_projection_from_measured_wall_time_not_proved",
        "measured_seconds_per_signal": round(seconds_per_signal, 4),
        "projected_hours": hrs,
        "projected_cu_at_l4_rate": {k: round(h * l4_cu_per_hr, 2) for k, h in hrs.items()},
        "projected_cu_at_a100_rate": {k: round(h * a100_cu_per_hr, 2) for k, h in hrs.items()},
        "rates_cu_per_hr": {"l4": l4_cu_per_hr, "a100": a100_cu_per_hr},
    }
    if card_cu_per_hr is not None:
        proj["rates_cu_per_hr"]["active_card"] = card_cu_per_hr
        proj["projected_cu_at_active_card_rate"] = {
            k: round(h * card_cu_per_hr, 2) for k, h in hrs.items()
        }
    return proj


def run_benchmark(
    *,
    out_dir: Path,
    run_id: str = "ring-bench-01",
    plan_commit: str = "ed9ef04",
    backend: str = "pn_inspiral",
    sampler: str = "adaptive_mcmc",
    device: str = "cpu",
    n_signals: int = 1,
    n_trap6_signals: int = TRAP6_MIN_PLANTED_SIGNALS,
    n_steps: int = 300,
    burn_in: int = 100,
    n_chains: int = 2,
    sample_rate_hz: float = 512.0,
    window_duration_s: float = 0.20,
    white_floor_frac: float = 3.0e-5,
    sky_mode: str = SKY_MODE_FIXED_CATALOG,
    seed: int = 20270101,
    ckpt_minutes: float = 30.0,
    card_cu_per_hr: float | None = None,
    emit_watch: bool = True,
    prefer_numpy: bool = True,
    watch_out: Any = None,
) -> dict[str, Any]:
    """Execute the full Day-1 RING-BEFORE benchmark and write atomic JSON receipt to `out_dir`."""
    if not _PLAN_HEX_RE.match(plan_commit):
        raise ValueError(f"plan_commit must be 7-40 lowercase hex chars, got {plan_commit!r}")
    if n_signals < 1:
        raise ValueError("n_signals must be >= 1")
    out_dir.mkdir(parents=True, exist_ok=True)

    watch = RingWatchEmitter(
        run=run_id,
        plan=plan_commit,
        job="ring",
        out=watch_out,
        enabled=emit_watch,
    )
    runtime_profile = _detect_runtime_profile(device)

    # 1. Trap 6 FP32-vs-FP64 (and hybrid) precision check
    t_trap6_0 = time.perf_counter()
    trap6 = verify_fp32_vs_fp64_likelihood(
        n_signals=n_trap6_signals,
        threshold=TRAP6_DELTA_LNL_THRESHOLD,
        sample_rate_hz=sample_rate_hz,
        window_duration_s=window_duration_s,
        white_floor_frac=white_floor_frac,
        seed=seed + 600,
        backend=backend,
        strict_min_signals=(n_trap6_signals >= TRAP6_MIN_PLANTED_SIGNALS),
        prefer_numpy=prefer_numpy,
    )
    trap6_wall_s = time.perf_counter() - t_trap6_0
    watch.tick(
        "trap6 precision check",
        n_trap6_signals,
        n_trap6_signals,
        num={
            "max_d_fp32": round(trap6.max_abs_delta_pure_fp32, 6)
            if trap6.max_abs_delta_pure_fp32 is not None
            else -1.0,
            "max_d_hyb": round(trap6.max_abs_delta_hybrid, 6)
            if trap6.max_abs_delta_hybrid is not None
            else -1.0,
            "mode": trap6.selected_mode,
            "wall_s": round(trap6_wall_s, 3),
        },
        force=True,
    )

    # 2. Short checkpoint-interrupt-resume test (`SHARED.md` Sec. 4)
    active_precision = trap6.selected_mode if trap6.gate_ok else PRECISION_MODE_FP64
    with tempfile.TemporaryDirectory(prefix="r9_ring_ckpt_") as tmp_dir_str:
        ckpt_test = run_short_checkpoint_resume_test(
            work_dir=Path(tmp_dir_str),
            backend=backend,
            precision_mode=active_precision,
            sky_mode=sky_mode,
            split_step=min(30, max(10, n_steps // 6)),
            total_steps=min(60, max(20, n_steps // 3)),
            burn_in=min(10, max(4, n_steps // 15)),
            seed=seed + 900,
            prefer_numpy=prefer_numpy,
        )
    watch.tick(
        "checkpoint resume check",
        1,
        1,
        num={
            "bit_exact": 1 if ckpt_test["resume_bit_exact"] else 0,
            "ckpt_bytes": int(ckpt_test["checkpoint_bytes"]),
            "wall_s": ckpt_test["elapsed_seconds"],
        },
        force=True,
    )

    # 3. Timed pre-merger inference on N planted signals
    rng = random.Random(seed)
    per_signal_results: list[dict[str, Any]] = []
    planted_series_rows: list[list[float]] = []
    total_infer_wall_s = 0.0
    total_evals = 0

    for sig_idx in range(n_signals):
        m1 = rng.uniform(28.0, 48.0)
        m2 = m1 * rng.uniform(0.65, 0.98)
        chi1z = rng.uniform(-0.35, 0.45)
        chi2z = rng.uniform(-0.35, 0.45)
        true_p = InspiralParams(
            m1_det=m1,
            m2_det=m2,
            chi1z=chi1z,
            chi2z=chi2z,
            d_l_mpc=rng.uniform(300.0, 550.0),
            iota=rng.uniform(0.25, 1.2),
            phi_ref=rng.uniform(0.0, 2.0 * math.pi),
            psi=rng.uniform(0.0, math.pi),
            t_c_geo=1126259462.423 + sig_idx * 100.0,
            ra=1.95,
            dec=-1.27,
        )
        true_rem = remnant_predict(m1, m2, chi1z, chi2z, backend="uib2016")
        bundles, _acfs = plant_premerger_signal(
            true_p,
            detectors=("H1", "L1"),
            sample_rate_hz=sample_rate_hz,
            window_duration_s=window_duration_s,
            t_cut_offset_m=-10.0,
            white_floor_frac=white_floor_frac,
            seed=seed + 2000 + sig_idx,
            backend=backend,
            inject_noise=True,
            prefer_numpy=prefer_numpy,
        )
        cfg = PreMergerSamplerConfig(
            run_id=run_id,
            plan_commit=plan_commit,
            backend=backend,
            sampler=sampler,
            precision_mode=active_precision,
            sky_mode=sky_mode,
            sample_calibration=True,
            n_chains=n_chains,
            n_steps=n_steps,
            burn_in=burn_in,
            thin=2,
            seed=seed + 3000 + sig_idx,
            ckpt_minutes=ckpt_minutes,
        )
        ckpt_file = out_dir / f"ckpt_signal_{sig_idx:03d}.json"
        res = run_checkpointed_premerger_sampler(
            bundles,
            true_p,
            cfg,
            cal_priors={
                "H1": CalibrationPrior(detector="H1"),
                "L1": CalibrationPrior(detector="L1"),
            },
            checkpoint_path=ckpt_file,
            resume=False,
            watch=None,
        )
        total_infer_wall_s += res.wall_seconds
        total_evals += res.likelihood_evals
        ap_sum = res.remnant_summary["A_pred_geom"]
        ab_sum = res.remnant_summary["A_before_geom"]
        # Row format [truth, q05, q50, q95] for A_pred_geom / A_before_geom ratio (<= 4 numbers)
        true_ratio = true_rem.a_pred_geom / true_rem.a_before_geom
        med_ratio = ap_sum["q50"] / max(1e-9, ab_sum["q50"])
        lo_ratio = ap_sum["q05"] / max(1e-9, ab_sum["q95"])
        hi_ratio = ap_sum["q95"] / max(1e-9, ab_sum["q05"])
        planted_series_rows.append(
            [round(true_ratio, 3), round(lo_ratio, 3), round(med_ratio, 3), round(hi_ratio, 3)]
        )
        per_signal_results.append(
            {
                "signal_index": sig_idx,
                "sampler_used": res.sampler_used,
                "precision_mode": res.precision_mode,
                "wall_seconds": round(res.wall_seconds, 4),
                "likelihood_evals": res.likelihood_evals,
                "evals_per_second": round(res.likelihood_evals / max(1e-6, res.wall_seconds), 2),
                "acceptance_rate": round(res.acceptance_rate, 4),
                "true_m1_det": round(m1, 3),
                "true_m2_det": round(m2, 3),
                "true_a_before_geom": round(true_rem.a_before_geom, 3),
                "true_a_pred_geom": round(true_rem.a_pred_geom, 3),
                "inferred_a_before_geom": {k: round(v, 3) for k, v in ab_sum.items()},
                "inferred_a_pred_geom": {k: round(v, 3) for k, v in ap_sum.items()},
            }
        )
        watch.tick(
            "planted benchmark",
            sig_idx + 1,
            n_signals,
            num={
                "s_per_sig": round(total_infer_wall_s / (sig_idx + 1), 3),
                "evals_s": round(total_evals / max(1e-6, total_infer_wall_s), 1),
                "acc": round(res.acceptance_rate, 4),
            },
            force=True,
        )

    sec_per_signal = total_infer_wall_s / float(n_signals)
    cu_proj = compute_stage_cu_projections(sec_per_signal, card_cu_per_hr=card_cu_per_hr)

    watch.state(
        "benchmark complete",
        n_signals,
        n_signals,
        num={
            "s_per_sig": round(sec_per_signal, 3),
            "l4_stage2_cu": cu_proj["projected_cu_at_l4_rate"]["stage_2_planted_600"],
            "l4_total_cu": cu_proj["projected_cu_at_l4_rate"]["total_660_runs"],
            "trap6_hyb_d": round(trap6.max_abs_delta_hybrid, 6)
            if trap6.max_abs_delta_hybrid is not None
            else -1.0,
            "resume_ok": 1 if ckpt_test["resume_bit_exact"] else 0,
        },
        series={"planted_area_ratio": planted_series_rows},
        note="computed timing benchmark only",
        now=True,
    )

    ok_overall = bool(trap6.gate_ok and ckpt_test["resume_bit_exact"])
    watch.end(
        "done" if ok_overall else "failed",
        part="benchmark",
        done=n_signals,
        of=n_signals,
        num={"s_per_sig": round(sec_per_signal, 3)},
    )

    receipt: dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "core_schema_version": RING_BEFORE_SCHEMA_VERSION,
        "trust_tier": RING_BEFORE_TRUST_TIER,
        "epistemic_grade": "E0",
        "kernel_authority": 0,
        "run_id": run_id,
        "plan_commit": plan_commit,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_profile": runtime_profile,
        "settings": {
            "backend": backend,
            "sampler": sampler,
            "sky_mode": sky_mode,
            "n_signals": n_signals,
            "n_trap6_signals": n_trap6_signals,
            "n_steps": n_steps,
            "burn_in": burn_in,
            "n_chains": n_chains,
            "sample_rate_hz": sample_rate_hz,
            "window_duration_s": window_duration_s,
            "white_floor_frac": white_floor_frac,
            "ckpt_minutes": ckpt_minutes,
        },
        "trap6_precision_audit": {
            "n_signals": trap6.n_signals,
            "threshold": trap6.threshold,
            "max_abs_delta_pure_fp32": trap6.max_abs_delta_pure_fp32,
            "pure_fp32_ok": trap6.pure_fp32_ok,
            "pure_fp32_failure_reason": trap6.pure_fp32_failure_reason,
            "max_abs_delta_hybrid": trap6.max_abs_delta_hybrid,
            "hybrid_ok": trap6.hybrid_ok,
            "hybrid_failure_reason": trap6.hybrid_failure_reason,
            "selected_mode": trap6.selected_mode,
            "gate_ok": trap6.gate_ok,
            "wall_seconds": round(trap6_wall_s, 4),
        },
        "checkpoint_resume_test": ckpt_test,
        "timed_inference": {
            "n_signals": n_signals,
            "total_wall_seconds": round(total_infer_wall_s, 4),
            "seconds_per_signal": round(sec_per_signal, 4),
            "total_likelihood_evals": total_evals,
            "evals_per_second": round(total_evals / max(1e-6, total_infer_wall_s), 2),
            "per_signal": per_signal_results,
        },
        "cu_projections": cu_proj,
        "watch_lines_emitted": len(watch.emitted_lines),
        "watch_lines_left_out": watch.left_out,
        "benchmark_checks_ok": ok_overall,
    }
    atomic_write_json(out_dir / "ring_before_benchmark_receipt.json", receipt, scrub_pii=True)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Round 9 RING (RING-BEFORE) Day-1 GPU/CPU timing, Trap 6 precision, and checkpoint-resume benchmark"
    )
    ap.add_argument("--out-dir", type=Path, default=Path("r9_ring_before_bench"))
    ap.add_argument("--run-id", default="ring-bench-01")
    ap.add_argument("--plan", default="ed9ef04", help="7-40 char lowercase hex commit id of the plan")
    ap.add_argument("--backend", choices=("pn_inspiral", "nrsur7dq4", "jaxnrsur"), default="pn_inspiral")
    ap.add_argument("--sampler", choices=("auto", "adaptive_mcmc", "jax_nuts", "blackjax"), default="adaptive_mcmc")
    ap.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    ap.add_argument("--n-signals", type=int, default=1)
    ap.add_argument("--n-trap6-signals", type=int, default=TRAP6_MIN_PLANTED_SIGNALS)
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--burn-in", type=int, default=100)
    ap.add_argument("--n-chains", type=int, default=2)
    ap.add_argument("--sample-rate-hz", type=float, default=512.0)
    ap.add_argument("--window-duration-s", type=float, default=0.20)
    ap.add_argument("--white-floor-frac", type=float, default=3.0e-5)
    ap.add_argument("--sky-mode", choices=(SKY_MODE_FIXED_CATALOG, SKY_MODE_FREE_PREMERGER), default=SKY_MODE_FIXED_CATALOG)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--ckpt-minutes", type=float, default=30.0)
    ap.add_argument("--card-cu-per-hr", type=float, default=None)
    ap.add_argument("--no-watch", action="store_true")
    ap.add_argument("--pure-stdlib", action="store_true", help="Force pure-stdlib execution without NumPy")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.device == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    receipt = run_benchmark(
        out_dir=args.out_dir,
        run_id=args.run_id,
        plan_commit=args.plan,
        backend=args.backend,
        sampler=args.sampler,
        device=args.device,
        n_signals=args.n_signals,
        n_trap6_signals=args.n_trap6_signals,
        n_steps=args.n_steps,
        burn_in=args.burn_in,
        n_chains=args.n_chains,
        sample_rate_hz=args.sample_rate_hz,
        window_duration_s=args.window_duration_s,
        white_floor_frac=args.white_floor_frac,
        sky_mode=args.sky_mode,
        seed=args.seed,
        ckpt_minutes=args.ckpt_minutes,
        card_cu_per_hr=args.card_cu_per_hr,
        emit_watch=not args.no_watch,
        prefer_numpy=not args.pure_stdlib,
    )
    print(
        json.dumps(
            {
                "selected_mode": receipt["trap6_precision_audit"]["selected_mode"],
                "trap6_gate_ok": receipt["trap6_precision_audit"]["gate_ok"],
                "resume_bit_exact": receipt["checkpoint_resume_test"]["resume_bit_exact"],
                "seconds_per_signal": receipt["timed_inference"]["seconds_per_signal"],
                "l4_total_cu_proj": receipt["cu_projections"]["projected_cu_at_l4_rate"]["total_660_runs"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if receipt["benchmark_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
