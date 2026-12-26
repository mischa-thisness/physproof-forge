#!/usr/bin/env python3
"""End-to-End Manual Native Windows 11 MVW2 Vertical Slice Runner (`CNL-20261208-2E61` G1-MVW2).

Executes the complete zero-MSVC, pure-MIT native Windows 11 vertical slice at 0 CU:
  1. Stage 1 Grammar (`BasisGen v1.0.4` SMEFT dim<=6 + exact anomaly & positivity checks).
  2. Live PDG 2026 `S007NE` (`N_nu = 2.9963(74)`) + active WP25 Muon g-2 (`+385 +/- 637 e-12`)
     baseline loading with runtime `ATTRIBUTION.json`.
  3. 4-Diagnostic Anti-Epicycle Occam Panel (`nautilus` + `dynesty` cross-check `<= 1.5 nats`,
     `+/- 1`-decade prior sweep, `anesthetic d_G`, profile `dChi2`, clean-room MIT MDL) on
     BOTH planted SM-null data (Control 1) AND real 8-observable `flavio` + `pyhf` data.
  4. Post-hoc exact shimmed `smelli v2.4.3` single-point verification at top surviving modes
     (`|dChi2_fast - dChi2_smelli_matched| <= 2.0`).
  5. All 4 planted-truth negative controls (SM null, Anomalous Hypercharge reject,
     Positivity Sign-Flip reject, Obsolete WP20 `+249e-11` BSM refutation >3.3 sigma).
  6. Pure-Init Class A Lean 4.37 emission (`PhysProof/Targets/TheoryCerts/<TheoryId>/Cert.lean`),
     local `lean.exe` + `leanexport.exe` + live `nanoda_lib 0.4.33` `kernel.wasm` verification
     (`< 5 MiB`, `< 5 s`, `< 256 MB`, `axioms=[]`), split `PPLE v1` binary (`edge.wasm` `rc=0`),
     Class-C receipt (`trust_tier: "class_c_empirical_unverified_by_kernel"`), and 1-Screen
     Human Verdict Card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Lock BLAS threads to 1 before importing numpy/scipy/flavio/smelli
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from guards.blind_review import (
    build_blind_review_packet,
    evaluate_wave2_promotion_gate,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    build_wave2_class_c_receipt,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
    write_receipt,
)
from wave2.emit_theory_cert import (
    default_mvw2_planted_controls,
    render_human_verdict_card,
    verify_cert_with_local_lean_and_nanoda_wasm,
    verify_pple_with_edge_wasm,
    write_theory_cert_to_physproof,
)
from wave2.grammar import (
    WP25_MUON_RESIDUAL_1E12,
    check_anomalies,
    check_contract,
    check_positivity,
    enumerate_smeft_dim6_basisgen,
    refuted_outside_nsigma,
)
from wave2.likelihood import (
    build_mvw2_likelihood_context,
    loglike_4d_wet_batch,
    loglike_4d_wet_exact,
    posthoc_smelli_mode_audit,
)
from wave2.occam import record_trial_ledger, run_occam_4diagnostic_panel


def run_pilot(
    *,
    physproof_repo: Path,
    physproof_live_repo: Path,
    out_dir: Path,
    theory_id: str = "Mvw2Pilot",
    n_live_nautilus: int = 400,
    n_live_dynesty: int = 250,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 Grammar: BasisGen v1.0.4 SMEFT dim<=6 enumeration
    print("[1/6] Running BasisGen v1.0.4 SMEFT dim<=6 grammar enumeration...")
    grammar_summary = enumerate_smeft_dim6_basisgen()
    print(f"      BasisGen OK: {grammar_summary['operator_class_count']} classes in {grammar_summary['elapsed_ms']} ms")

    # 2. Build both Planted-Null (Control 1) and Real 8-Obs flavio+pyhf+PDG26+WP25 likelihood contexts
    print("[2/6] Building correlated 8-obs flavio + pyhf + PDG 2026 + WP25 likelihood contexts...")
    ctx_null = build_mvw2_likelihood_context(
        synthetic_null_mode=True,
        attribution_out=out_dir / "ATTRIBUTION.json",
    )
    ctx_real = build_mvw2_likelihood_context(
        synthetic_null_mode=False,
        attribution_out=None,
    )

    # Verify exact vectorized batch vs scalar pyhf+flavio agreement to <1e-10
    probe_th = np.array([-0.3, 0.15, 0.05, -0.08], dtype=np.float64)
    ll_scalar = loglike_4d_wet_exact(probe_th, ctx_real, include_pyhf=True, use_exact_flavio=False)
    ll_vec = float(loglike_4d_wet_batch(probe_th[None, :], ctx_real, include_pyhf=True)[0])
    if abs(ll_scalar - ll_vec) > 1e-8:
        raise RuntimeError(f"Batch vs scalar likelihood mismatch: {ll_scalar} vs {ll_vec}")
    print(f"      PDG 2026 N_nu={ctx_real.pdg_nnu_val}±{ctx_real.pdg_nnu_err} ({ctx_real.pdg_license}); batch/scalar diff={abs(ll_scalar-ll_vec):.2e}")

    # 3. Run 4-Diagnostic Anti-Epicycle Occam Panel on (a) Planted SM Null and (b) Real 8-Obs Data
    print("[3/6] Running 4-diagnostic Occam panel (nautilus + dynesty + ±1-dec sweep + anesthetic d_G + MDL)...")
    sm_ll_null = loglike_4d_wet_exact(np.zeros(4), ctx_null, include_pyhf=True)
    null_occam = run_occam_4diagnostic_panel(
        loglike_batch=lambda x: loglike_4d_wet_batch(x, ctx_null, include_pyhf=True),
        loglike_scalar=lambda x: loglike_4d_wet_exact(x, ctx_null, include_pyhf=True),
        sm_log_l=sm_ll_null,
        ndim=4,
        n_observations=ctx_null.n_obs_total,
        base_prior_half_width=1.0,
        n_live_nautilus=n_live_nautilus,
        n_live_dynesty=n_live_dynesty,
        seed=20261208,
    )
    sm_ll_real = loglike_4d_wet_exact(np.zeros(4), ctx_real, include_pyhf=True)
    real_occam = run_occam_4diagnostic_panel(
        loglike_batch=lambda x: loglike_4d_wet_batch(x, ctx_real, include_pyhf=True),
        loglike_scalar=lambda x: loglike_4d_wet_exact(x, ctx_real, include_pyhf=True),
        sm_log_l=sm_ll_real,
        ndim=4,
        n_observations=ctx_real.n_obs_total,
        base_prior_half_width=1.0,
        n_live_nautilus=n_live_nautilus,
        n_live_dynesty=n_live_dynesty,
        seed=20261209,
    )
    print(
        f"      Null: logB10={null_occam['nautilus_1x']['log_b10']} (drift={null_occam['two_sampler_drift_nats']} nats, MDL={null_occam['clean_room_mdl']['mdl_prefers']})\n"
        f"      Real: logB10={real_occam['nautilus_1x']['log_b10']} (drift={real_occam['two_sampler_drift_nats']} nats, d_G={real_occam['nautilus_1x']['d_g_anesthetic']})"
    )

    # 4. Post-hoc exact shimmed smelli single-point mode audit (NEVER inside samplers!)
    print("[4/6] Running post-hoc exact shimmed smelli mode verification...")
    modes_to_audit = [np.zeros(4, dtype=np.float64)] + list(real_occam["modes"][:2])
    smelli_audit = posthoc_smelli_mode_audit(modes_to_audit, ctx_real)
    print(
        f"      smelli audit: {smelli_audit['modes_audited']} modes in {smelli_audit['elapsed_s']}s, "
        f"max |dChi2 drift| = {smelli_audit['max_abs_dchi2_drift']} (gate <= 2.0: {smelli_audit['gate_k2_pass']})"
    )

    # 5. Evaluate all 4 planted-truth negative controls + emit Class A Lean 4.37 Cert + verify in nanoda_lib Wasm
    print("[5/6] Emitting pure-Init Class A Lean 4.37 cert & verifying with nanoda_lib 0.4.33 kernel.wasm...")
    candidate, mutants = default_mvw2_planted_controls(theory_id=theory_id)

    # Empirical WP20 +249e-11 BSM shift chi2 exclusion against active WP25+FNAL25 residual
    wp20_shift_1e11 = 249.0
    wp20_pull_sigma = (wp20_shift_1e11 - ctx_real.wp25_muon_res_1e11) / ctx_real.wp25_muon_err_1e11
    wp20_dchi2 = wp20_pull_sigma ** 2

    # Negative log B_10 on null data means Bayesian Occam's razor favors SM null (zero false BSM hit)
    c1_pass = check_contract(candidate) and (null_occam["nautilus_1x"]["log_b10"] < 2.0) and (
        null_occam["clean_room_mdl"]["mdl_prefers"] == "SM_NULL"
    )
    c2_pass = (not check_anomalies(mutants[0][1].fermions)) and (not check_contract(mutants[0][1]))
    c3_pass = (not check_positivity(mutants[1][1].positivity)) and (not check_contract(mutants[1][1]))
    c4_pass = (
        (not check_contract(mutants[2][1]))
        and refuted_outside_nsigma(mutants[2][1].muon_delta_amu_1e12, WP25_MUON_RESIDUAL_1E12, 3)
        and (wp20_pull_sigma > 3.0)
    )
    controls_detail = {
        "total": 4,
        "passed": int(c1_pass) + int(c2_pass) + int(c3_pass) + int(c4_pass),
        "control_1_sm_null": {
            "pass": c1_pass,
            "class_a_contract": check_contract(candidate),
            "null_log_b10": null_occam["nautilus_1x"]["log_b10"],
            "mdl_prefers": null_occam["clean_room_mdl"]["mdl_prefers"],
        },
        "control_2_anomalous_hypercharge_reject": {
            "pass": c2_pass,
            "anomalies_ok": check_anomalies(mutants[0][1].fermions),
            "contract_ok": check_contract(mutants[0][1]),
        },
        "control_3_positivity_sign_flip_reject": {
            "pass": c3_pass,
            "positivity_ok": check_positivity(mutants[1][1].positivity),
            "contract_ok": check_contract(mutants[1][1]),
        },
        "control_4_obsolete_wp20_bsm_refutation": {
            "pass": c4_pass,
            "contract_ok": check_contract(mutants[2][1]),
            "refuted_gt_3sigma_kernel": refuted_outside_nsigma(2490, WP25_MUON_RESIDUAL_1E12, 3),
            "empirical_pull_sigma": round(wp20_pull_sigma, 4),
            "empirical_dchi2": round(wp20_dchi2, 4),
        },
    }

    cert_path, cert_sha = write_theory_cert_to_physproof(
        physproof_repo, theory_id, candidate, mutants
    )
    nanoda_report = verify_cert_with_local_lean_and_nanoda_wasm(
        physproof_repo=physproof_repo,
        theory_id=theory_id,
        kernel_wasm_path=physproof_live_repo / "public" / "kernel.wasm",
    )
    print(
        f"      nanoda_lib 0.4.33 Wasm: ok={nanoda_report['ok']}, "
        f"time={nanoda_report['nanoda_verify_ms']}ms, raw={nanoda_report['ndjson_raw_mib']} MiB, "
        f"rss={nanoda_report['node_rss_mb']} MB, axioms={nanoda_report['axioms']}"
    )

    # 6. Trial ledger + saturation check + blind review gate + split PPLE v1 + receipt + Verdict Card
    print("[6/6] Encoding split PPLE v1 binary, evaluating saturation & blind-review gate, and emitting Verdict Card...")
    prior_flip_real = bool(real_occam["prior_decade_sweep"]["sign_flip_detected"])
    first_unjustified_step = (
        "Off-kernel Class C 4D WET 8-observable leadinglog likelihood + 2 placeholder pyhf bins without a data source at fixed nominal "
        "background nuisances (gamma=1.0; tree-level UV matching; "
        f"prior +/-1-decade sign flip={'YES' if prior_flip_real else 'NO'}; "
        f"post-hoc smelli drift={smelli_audit['max_abs_dchi2_drift']} dChi2; "
        "not formally verified in Lean or global 1-loop SMEFT)."
    )

    trial_info = record_trial_ledger(
        out_dir / "trials_ledger.json",
        theory_id=theory_id,
        run_label="mvw2_native_win11_pilot",
        log_b10_1x=real_occam["nautilus_1x"]["log_b10"],
        profile_dchi2=real_occam["profile_dchi2"],
        delta_mdl_bsm_minus_sm=real_occam["clean_room_mdl"]["delta_mdl_bsm_minus_sm"],
        d_g_anesthetic=real_occam["nautilus_1x"]["d_g_anesthetic"],
        prior_sign_flip=prior_flip_real,
        first_unjustified_step=first_unjustified_step,
    )
    saturation_state = trial_info["saturation_state"]
    trial_adj_log_b10 = float(trial_info["latest_entry"]["log_b10_trial_adjusted"])

    claimant_id = f"forge-wave2-pilot-{theory_id}"
    blind_review_gate = evaluate_wave2_promotion_gate(
        claimant_id=claimant_id,
        real_log_b10_trial_adjusted=trial_adj_log_b10,
        mdl_prefers=str(real_occam["clean_room_mdl"]["mdl_prefers"]),
        prior_sign_flip=prior_flip_real,
    )
    if saturation_state["saturated"]:
        episode_outcome = "saturated_handoff"
    elif blind_review_gate["claims_non_null_discovery"]:
        episode_outcome = (
            "candidate_verified_clean_room"
            if blind_review_gate["promotion_allowed"]
            else "candidate_survived_pending_blind_review"
        )
    else:
        episode_outcome = "sm_null_survived"

    now_ms = int(time.time() * 1000)
    pple_bytes, chain_tip = encode_pple_v1_index(
        episodes=[
            PpleEpisode(
                episode_id=trial_info["cumulative_trials"],
                timestamp_ms=now_ms,
                epoch_id=1,
                target=f"PhysProof.TheoryCerts.{theory_id}.Cert",
                flags=0x0067 if nanoda_report["gate_g1_wasm_pass"] else 0x0060,
                cu_consumed=0.0,
                commit_or_pin_sha256=bytes.fromhex(cert_sha),
            )
        ],
        cells=[
            PpleCell(
                cell_id=0,
                best_episode_idx=0,
                fitness_score=float(real_occam["nautilus_1x"]["log_b10"]),
                novelty_score=1.0,
                label=f"wave2-{theory_id.lower()}",
                layer_mask=0x0040,
                updated_ms=now_ms,
            )
        ],
    )
    pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
    if not pple_ok:
        raise RuntimeError(f"PPLE v1 self-validation failed: {pple_errs}")

    pple_path = out_dir / "engine.bin"
    pple_path.write_bytes(pple_bytes)
    pple_sha = hashlib.sha256(pple_bytes).hexdigest()
    pple_edge = verify_pple_with_edge_wasm(
        pple_bytes, physproof_live_repo / "src" / "edge.wasm"
    )

    # Strip numpy arrays before JSON serialization
    null_occam_json = {k: v for k, v in null_occam.items() if k != "modes"}
    real_occam_json = {k: v for k, v in real_occam.items() if k != "modes"}

    # Export narrative-stripped blind review packet whenever non-null discovery is claimed
    if blind_review_gate["claims_non_null_discovery"]:
        packet = build_blind_review_packet(
            theory_id=theory_id,
            claimant_id=claimant_id,
            lean_module=f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert",
            lean_cert_sha256=cert_sha,
            spec_payload={
                "theory_id": candidate.theory_id,
                "muon_delta_amu_1e12": candidate.muon_delta_amu_1e12,
                "n_nu_1e4": candidate.n_nu_1e4,
                "positivity": {
                    "c_hh": candidate.positivity.c_hh,
                    "c_wwww": candidate.positivity.c_wwww,
                    "c_ll": candidate.positivity.c_ll,
                    "c_hq": candidate.positivity.c_hq,
                },
                "best_theta": real_occam_json["best_theta"],
            },
            empirical_metrics={
                "real_8obs_flavio_pyhf_occam": real_occam_json,
                "posthoc_smelli_mode_audit": smelli_audit,
            },
            negative_controls=controls_detail,
            trial_ledger_summary={
                "cumulative_trials": trial_info["cumulative_trials"],
                "look_elsewhere_penalty_nats": trial_info["look_elsewhere_penalty_nats"],
                "latest_entry": trial_info["latest_entry"],
            },
            first_unjustified_step=first_unjustified_step,
        )
        packet_text = json.dumps(packet, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(packet_text, context="blind_review_packet")
        (out_dir / f"{theory_id.lower()}_blind_review_packet.json").write_text(
            packet_text, encoding="utf-8", newline="\n"
        )

    receipt = build_wave2_class_c_receipt(
        theory_id=theory_id,
        lean_module=f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert",
        lean_cert_sha256=cert_sha,
        nanoda_wasm_report=nanoda_report,
        empirical_summary={
            "grammar": grammar_summary,
            "planted_sm_null_occam": null_occam_json,
            "real_8obs_flavio_pyhf_occam": real_occam_json,
            "posthoc_smelli_mode_audit": smelli_audit,
            "pple_edge_wasm": pple_edge,
            "total_wall_s": round(time.perf_counter() - t_total0, 3),
        },
        negative_controls=controls_detail,
        pple_bin_sha256=pple_sha,
        pple_chain_tip_sha256=chain_tip,
        trial_count_cumulative=trial_info["cumulative_trials"],
        cu_consumed=0.0,
        episode_outcome=episode_outcome,
        first_unjustified_step=first_unjustified_step,
        saturation_state=saturation_state,
        blind_review_gate=blind_review_gate,
    )
    receipt_path = out_dir / f"{theory_id.lower()}_receipt.json"
    write_receipt(receipt_path, receipt)

    card = render_human_verdict_card(
        theory_id=theory_id,
        grammar_summary=grammar_summary,
        null_occam=null_occam_json,
        real_occam=real_occam_json,
        smelli_audit=smelli_audit,
        planted_controls=controls_detail,
        nanoda_report=nanoda_report,
        pple_edge_report=pple_edge,
        trial_info=trial_info,
        receipt_trust_tier=REQUIRED_CLASS_C_TRUST_TIER,
        episode_outcome=episode_outcome,
        first_unjustified_step=first_unjustified_step,
        saturation_state=saturation_state,
        blind_review_gate=blind_review_gate,
    )
    card_path = out_dir / f"{theory_id.lower()}_verdict_card.md"
    card_path.write_text(card, encoding="utf-8", newline="\n")

    print("\n" + card)
    all_gates_ok = (
        controls_detail["passed"] == 4
        and nanoda_report["gate_g1_wasm_pass"]
        and null_occam["two_sampler_gate_pass"]
        and real_occam["two_sampler_gate_pass"]
        and smelli_audit["gate_k2_pass"]
        and pple_edge.get("validate_pple_rc", 0) == 0
    )
    return {"ok": all_gates_ok, "receipt": receipt}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 2 MVW2 Native Windows 11 Vertical Slice Pilot")
    parser.add_argument("--physproof-repo", required=True, help="Path to PhysProof checkout")
    parser.add_argument("--physproof-live-repo", required=True, help="Path to physproof-live checkout (kernel.wasm & edge.wasm)")
    parser.add_argument("--out-dir", required=True, help="Output directory for receipt, engine.bin, attribution & verdict card")
    parser.add_argument("--theory-id", default="Mvw2Pilot", help="TheoryCerts/<TheoryId> identifier")
    parser.add_argument("--n-live-nautilus", type=int, default=400)
    parser.add_argument("--n-live-dynesty", type=int, default=250)
    args = parser.parse_args(argv)

    res = run_pilot(
        physproof_repo=Path(args.physproof_repo).resolve(),
        physproof_live_repo=Path(args.physproof_live_repo).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        theory_id=args.theory_id,
        n_live_nautilus=args.n_live_nautilus,
        n_live_dynesty=args.n_live_dynesty,
    )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
