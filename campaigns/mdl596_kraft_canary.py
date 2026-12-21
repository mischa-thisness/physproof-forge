#!/usr/bin/env python3
"""Live Empirical Canary Mirror for U1 MDL-596 (#lab/sweep) & PP-0241 / PP-0247.

Pure-stdlib off-kernel harness (`dependencies = []`, `kernel_authority = 0`,
`trust_tier = "class_c_empirical_unverified_by_kernel"`). Directly invokes
`wave2/occam.py` to empirically mirror three formally proved Lean 4 results:

1. PP-0241 `jensen_log_marginal_kraft_counterexample` & PP-0247
   `jensen_eq10_breaks_savi_supermartingale`:
   Contrasts Kraft-valid non-degenerate PDF Eq. (9) ELBO (data-dependent
   posteriors with `max_step_e1 > 1.0`, strict Kraft sum <= 1, null E[E_1] <= 1,
   Ville Type-I <= 0.05), apples-to-apples PP-0241 Dirac Eq. (9) ELBO, and exact
   Bayes martingale against refuted Shaw et al. PDF Eq. (10) at
   alpha=(1/2,1/2), beta_0=(4/5,1/5), beta_1=(1/5,4/5) (exact Kraft sum
   2^(2/5) = 1.31950791 > 1, deterministic exponential wealth blowup, 100% false
   Ville alarms).
2. GUT-AUDIT-06 (`M=2, N=2` & `M=3, N=3` discrete codebook Kraft separation):
   Exhaustively verifies all M^N sequences: unheadered empirical N*H_b(p) gives
   Kraft sum > 1 (and uniform-null SAVI expectation > 1), whereas both the exact
   fixed-(M,N) type-class slice header `emp_bits + log2(comb(N+M-1, M-1))` and
   the self-delimiting L^Psi header restore strict Kraft sum <= 1 and valid SAVI
   null expectation <= 1.
3. Fail-closed `wave2/occam.py` SAVI & Kraft guards:
   Verifies rejection of harmonic-divergent `vocab_size=None`, unverified raw
   `prefix_code_bits`, legacy `operator_grammar_depth` under `require_kraft_valid=True`,
   `savi_evalue_eligible=False` quarantine on k > 0 asymptotic BIC, and valid
   `savi_log2_evalue_bound` on proper Bayesian evidence with discrete codebook.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guards.pple_receipt import assert_zero_pii  # noqa: E402
from wave2.occam import (  # noqa: E402
    compute_clean_room_mdl,
    exact_discrete_codebook_entropy_bits,
    kraft_valid_codebook_code_bits,
    prefix_free_bdag_code_bits,
    verify_kraft_sum,
)

KERNEL_AUTHORITY = 0
TRUST_TIER = "class_c_empirical_unverified_by_kernel"
ALPHA_VILLE = 0.05
VILLE_THRESHOLD = 1.0 / ALPHA_VILLE  # 20.0
ALLOWED_LIVE_HOST = "physproof.thisness.us"


def _finite_float(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"non_numeric_field:{field}={val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"non_finite_field:{field}={val!r}")
    return out


def _strict_bool(val: Any, field: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"non_bool_field:{field}={val!r}")
    return val


def validate_live_origin(origin: str, *, allow_custom_origin: bool = False) -> str:
    """Fail closed before touching 1Password tokens if origin is not the exact trusted HTTPS host."""
    parsed = urllib.parse.urlparse(origin.strip())
    if parsed.scheme != "https":
        raise ValueError(f"untrusted_origin_scheme: expected https, got {parsed.scheme!r}")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("untrusted_origin_components: userinfo/query/fragment forbidden")
    if parsed.path not in ("", "/"):
        raise ValueError(f"untrusted_origin_path: expected root origin, got {parsed.path!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("untrusted_origin_host: empty hostname")
    if not allow_custom_origin and host != ALLOWED_LIVE_HOST:
        raise ValueError(
            f"untrusted_origin_host: {host!r} != {ALLOWED_LIVE_HOST!r} (pass allow_custom_origin=True to override)"
        )
    return origin.strip().rstrip("/")


def _kl_bits(q: tuple[float, ...], p: tuple[float, ...]) -> float:
    total = 0.0
    for qi, pi in zip(q, p):
        if qi > 0.0:
            if pi <= 0.0:
                return math.inf
            total += qi * math.log2(qi / pi)
    return total


def evaluate_eq9_vs_eq10_fin2(
    *,
    trials: int = 25000,
    steps: int = 32,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Exact + Monte Carlo mirror of PP-0241 & PP-0247 on Fin 2."""
    if trials < 1 or steps < 11:
        raise ValueError("trials must be >= 1 and steps must be >= 11 for Ville threshold > 20")

    # 1. Exact PP-0241 Dirac likelihood model:
    #    alpha = (1/2, 1/2), p(y=0|h) = (1, 0), p(y=1|h) = (0, 1).
    alpha_dirac = (0.5, 0.5)
    beta_eq10_y0 = (0.8, 0.2)
    beta_eq10_y1 = (0.2, 0.8)
    l_eq10_y0 = _kl_bits(beta_eq10_y0, alpha_dirac) - math.log2(beta_eq10_y0[0] * 1.0 + beta_eq10_y0[1] * 0.0)
    l_eq10_y1 = _kl_bits(beta_eq10_y1, alpha_dirac) - math.log2(beta_eq10_y1[0] * 0.0 + beta_eq10_y1[1] * 1.0)
    eq10_kraft_valid, eq10_kraft_sum = verify_kraft_sum([l_eq10_y0, l_eq10_y1])
    e10_step_y0 = (2.0 ** (-l_eq10_y0)) / 0.5
    e10_step_y1 = (2.0 ** (-l_eq10_y1)) / 0.5
    eq10_expected_e1 = 0.5 * e10_step_y0 + 0.5 * e10_step_y1
    eq10_exact_final_wealth = eq10_expected_e1 ** steps

    # Apples-to-apples PDF Eq. (9) ELBO on the exact same PP-0241 Dirac likelihood
    # with exact posteriors beta_dirac_y0=(1, 0), beta_dirac_y1=(0, 1):
    # KL((1,0)||(1/2,1/2)) = 1 bit, E[-log2 p] = 0 bits -> L_eq9_dirac = (1.0, 1.0), Kraft = 1.0!
    l_eq9_dirac_y0 = _kl_bits((1.0, 0.0), alpha_dirac) + 0.0
    l_eq9_dirac_y1 = _kl_bits((0.0, 1.0), alpha_dirac) + 0.0
    eq9_dirac_kraft_valid, eq9_dirac_kraft_sum = verify_kraft_sum([l_eq9_dirac_y0, l_eq9_dirac_y1])

    # 2. Non-degenerate fluctuating PDF Eq. (9) ELBO with data-dependent posteriors:
    #    Asymmetric prior alpha_eq9 = (0.75, 0.25), smoothed likelihoods (0.8, 0.2) / (0.2, 0.8),
    #    data-dependent posteriors q_y0 = (0.9, 0.1), q_y1 = (0.4, 0.6) vs uniform null P_0 = (0.5, 0.5).
    #    Yields eq9_e1_y0 > 1.25, eq9_e1_y1 < 0.75, strict Kraft < 1.0, E[E_1] < 1.0, and genuine
    #    upward wealth fluctuations tested against Ville's inequality!
    alpha_eq9 = (0.75, 0.25)
    q_y0 = (0.9, 0.1)
    q_y1 = (0.4, 0.6)
    l_eq9_y0 = _kl_bits(q_y0, alpha_eq9) + q_y0[0] * (-math.log2(0.8)) + q_y0[1] * (-math.log2(0.2))
    l_eq9_y1 = _kl_bits(q_y1, alpha_eq9) + q_y1[0] * (-math.log2(0.2)) + q_y1[1] * (-math.log2(0.8))
    eq9_kraft_valid, eq9_kraft_sum = verify_kraft_sum([l_eq9_y0, l_eq9_y1])
    eq9_e1_y0 = (2.0 ** (-l_eq9_y0)) / 0.5
    eq9_e1_y1 = (2.0 ** (-l_eq9_y1)) / 0.5
    eq9_expected_e1 = 0.5 * eq9_e1_y0 + 0.5 * eq9_e1_y1

    # 3. Exact Bayes predictive martingale on non-uniform predictive mixture (0.65, 0.35) vs P_0=(0.5, 0.5):
    bayes_e1_y0 = 0.65 / 0.5
    bayes_e1_y1 = 0.35 / 0.5
    bayes_expected_e1 = 0.5 * bayes_e1_y0 + 0.5 * bayes_e1_y1

    rng = random.Random(seed)
    eq9_breaches = 0
    bayes_breaches = 0
    eq10_breaches = 0
    eq9_final_sum = 0.0
    bayes_final_sum = 0.0
    eq10_final_log2_sum = 0.0

    for _ in range(trials):
        w9 = 1.0
        wb = 1.0
        w10 = 1.0
        b9 = False
        bb = False
        b10 = False
        bits = rng.getrandbits(steps)
        for s in range(steps):
            if (bits >> s) & 1:
                w9 *= eq9_e1_y1
                wb *= bayes_e1_y1
                w10 *= e10_step_y1
            else:
                w9 *= eq9_e1_y0
                wb *= bayes_e1_y0
                w10 *= e10_step_y0
            if w9 >= VILLE_THRESHOLD:
                b9 = True
            if wb >= VILLE_THRESHOLD:
                bb = True
            if w10 >= VILLE_THRESHOLD:
                b10 = True
        if b9:
            eq9_breaches += 1
        if bb:
            bayes_breaches += 1
        if b10:
            eq10_breaches += 1
        eq9_final_sum += w9
        bayes_final_sum += wb
        eq10_final_log2_sum += math.log2(max(w10, 1e-300))

    return {
        "trials": trials,
        "steps": steps,
        "seed": seed,
        "ville_threshold": VILLE_THRESHOLD,
        "eq9_dirac_apples_to_apples": {
            "codelengths_bits": [round(l_eq9_dirac_y0, 8), round(l_eq9_dirac_y1, 8)],
            "kraft_sum": round(eq9_dirac_kraft_sum, 8),
            "kraft_valid": bool(eq9_dirac_kraft_valid),
        },
        "eq9_elbo": {
            "codelengths_bits": [round(l_eq9_y0, 8), round(l_eq9_y1, 8)],
            "step_e1_values": [round(eq9_e1_y0, 8), round(eq9_e1_y1, 8)],
            "max_step_e1": round(max(eq9_e1_y0, eq9_e1_y1), 8),
            "kraft_sum": round(eq9_kraft_sum, 8),
            "kraft_valid": bool(eq9_kraft_valid),
            "exact_expected_e1": round(eq9_expected_e1, 8),
            "empirical_mean_final_wealth": round(eq9_final_sum / trials, 6),
            "empirical_ville_fpr": round(eq9_breaches / trials, 6),
        },
        "bayes_martingale": {
            "step_e1_values": [round(bayes_e1_y0, 8), round(bayes_e1_y1, 8)],
            "max_step_e1": round(max(bayes_e1_y0, bayes_e1_y1), 8),
            "exact_expected_e1": round(bayes_expected_e1, 8),
            "empirical_mean_final_wealth": round(bayes_final_sum / trials, 6),
            "empirical_ville_fpr": round(bayes_breaches / trials, 6),
        },
        "eq10_refuted": {
            "codelengths_bits": [round(l_eq10_y0, 8), round(l_eq10_y1, 8)],
            "kraft_sum": round(eq10_kraft_sum, 8),
            "kraft_valid": bool(eq10_kraft_valid),
            "exact_expected_e1": round(eq10_expected_e1, 8),
            "exact_final_step_wealth": round(eq10_exact_final_wealth, 4),
            "empirical_mean_log2_final_wealth": round(eq10_final_log2_sum / trials, 4),
            "empirical_ville_fpr": round(eq10_breaches / trials, 6),
        },
    }


def evaluate_lpsi_codebook_kraft_mirror(alphabet_size: int = 2, length: int = 2) -> dict[str, Any]:
    """Exhaustive Kraft + uniform-null SAVI verification over all M^N sequences (GUT-AUDIT-06 mirror)."""
    if alphabet_size < 2 or length < 1:
        raise ValueError("alphabet_size >= 2 and length >= 1 required")
    if alphabet_size ** length > 4096:
        raise ValueError("Exhaustive enumeration capped at 4096 sequences")

    type_class_header_bits = math.log2(math.comb(length + alphabet_size - 1, alphabet_size - 1))
    unheadered_lengths: list[float] = []
    fixed_slice_lengths: list[float] = []
    lpsi_lengths: list[float] = []
    for seq in itertools.product(range(alphabet_size), repeat=length):
        counts = [seq.count(sym) for sym in range(alphabet_size)]
        emp_bits, _, _ = exact_discrete_codebook_entropy_bits(counts)
        tot_bits, _, _, _, _ = kraft_valid_codebook_code_bits(counts)
        unheadered_lengths.append(emp_bits)
        fixed_slice_lengths.append(emp_bits + type_class_header_bits)
        lpsi_lengths.append(tot_bits)

    raw_valid, raw_sum = verify_kraft_sum(unheadered_lengths)
    slice_valid, slice_sum = verify_kraft_sum(fixed_slice_lengths)
    lpsi_valid, lpsi_sum = verify_kraft_sum(lpsi_lengths)
    # Under uniform null P_0(x) = M^{-N}, E_{P_0}[2^{-L(x)} / M^{-N}] = sum_{x in [M]^N} 2^{-L(x)}.
    p0 = 1.0 / (alphabet_size ** length)
    raw_savi_e = sum(p0 * ((2.0 ** (-bits)) / p0) for bits in unheadered_lengths)
    slice_savi_e = sum(p0 * ((2.0 ** (-bits)) / p0) for bits in fixed_slice_lengths)
    lpsi_savi_e = sum(p0 * ((2.0 ** (-bits)) / p0) for bits in lpsi_lengths)
    return {
        "alphabet_size": alphabet_size,
        "sequence_length": length,
        "num_sequences": len(unheadered_lengths),
        "unheadered_kraft_sum": round(raw_sum, 8),
        "unheadered_kraft_valid": bool(raw_valid),
        "unheadered_savi_expected_e": round(raw_savi_e, 8),
        "fixed_mn_slice_kraft_sum": round(slice_sum, 8),
        "fixed_mn_slice_kraft_valid": bool(slice_valid),
        "fixed_mn_slice_savi_expected_e": round(slice_savi_e, 8),
        "lpsi_kraft_sum": round(lpsi_sum, 8),
        "lpsi_kraft_valid": bool(lpsi_valid),
        "lpsi_savi_expected_e": round(lpsi_savi_e, 8),
    }


def evaluate_occam_fail_closed_controls() -> dict[str, Any]:
    """Verify all 5 fail-closed Kraft & SAVI BIC quarantine controls in wave2/occam.py."""
    controls: dict[str, bool] = {}

    try:
        prefix_free_bdag_code_bits(ast_tokens=[1, 2, 3], vocab_size=None)
        controls["vocab_size_none_rejected"] = False
    except ValueError:
        controls["vocab_size_none_rejected"] = True

    try:
        compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=0,
            n_observations=100,
            prefix_code_bits=0.0,
            require_kraft_valid=True,
        )
        controls["raw_prefix_bits_rejected"] = False
    except ValueError:
        controls["raw_prefix_bits_rejected"] = True

    try:
        compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=0,
            n_observations=100,
            operator_grammar_depth=4,
            require_kraft_valid=True,
        )
        controls["legacy_depth_rejected"] = False
    except ValueError:
        controls["legacy_depth_rejected"] = True

    res_bic = compute_clean_room_mdl(
        max_log_likelihood=-10.0,
        n_free_params=3,
        n_observations=100,
        null_log_likelihood=-30.0,
        ast_tokens=[1, 2, 3, 4],
        ast_vocab_size=64,
        codebook_counts=[6, 4],
        require_kraft_valid=True,
    )
    controls["bic_k_gt_zero_quarantined"] = (
        res_bic.get("savi_evalue_eligible") is False
        and res_bic.get("savi_log2_evalue_bound") is None
        and res_bic.get("trust_tier") == TRUST_TIER
        and float(res_bic.get("codebook_total_bits", 0.0)) > float(res_bic.get("codebook_entropy_bits", 0.0))
    )

    res_bayes = compute_clean_room_mdl(
        max_log_likelihood=-10.0,
        n_free_params=3,
        n_observations=100,
        null_log_likelihood=-30.0,
        log_marginal_evidence=-14.2,
        ast_tokens=[1, 2, 3, 4],
        ast_vocab_size=64,
        codebook_counts=[6, 4],
        require_kraft_valid=True,
    )
    bound_val = res_bayes.get("savi_log2_evalue_bound")
    controls["proper_bayes_savi_eligible"] = (
        res_bayes.get("savi_evalue_eligible") is True
        and res_bayes.get("kraft_valid") is True
        and isinstance(bound_val, (int, float))
        and not isinstance(bound_val, bool)
        and math.isfinite(float(bound_val))
        and res_bayes.get("trust_tier") == TRUST_TIER
    )

    return {
        "all_passed": all(controls.values()),
        "controls": controls,
    }


def enforce_eq9_kraft_supermartingale_gate(eq9_eq10_report: dict[str, Any]) -> None:
    """Fail closed if Eq. (9) ELBO or Bayes martingale violates non-degeneracy, Kraft <= 1, E[E_1] <= 1, or Ville."""
    eq9 = eq9_eq10_report["eq9_elbo"]
    eq9_valid = _strict_bool(eq9["kraft_valid"], "eq9.kraft_valid")
    eq9_kraft = _finite_float(eq9["kraft_sum"], "eq9.kraft_sum")
    eq9_e1 = _finite_float(eq9["exact_expected_e1"], "eq9.exact_expected_e1")
    eq9_max_e1 = _finite_float(eq9["max_step_e1"], "eq9.max_step_e1")
    eq9_fpr = _finite_float(eq9["empirical_ville_fpr"], "eq9.empirical_ville_fpr")

    if not eq9_valid or eq9_kraft > 1.0 + 1e-9:
        raise ValueError(f"eq9_kraft_violation: kraft_sum={eq9_kraft}")
    if eq9_max_e1 <= 1.0:
        raise ValueError(f"eq9_degenerate_constant_or_decaying_step: max_step_e1={eq9_max_e1}")
    if eq9_e1 > 1.0 + 1e-9:
        raise ValueError(f"eq9_supermartingale_violation: E[E_1]={eq9_e1}")
    if eq9_fpr > ALPHA_VILLE + 0.005:
        raise ValueError(f"eq9_ville_fpr_breach: fpr={eq9_fpr}")

    bayes = eq9_eq10_report["bayes_martingale"]
    bayes_e1 = _finite_float(bayes["exact_expected_e1"], "bayes.exact_expected_e1")
    bayes_max_e1 = _finite_float(bayes["max_step_e1"], "bayes.max_step_e1")
    bayes_fpr = _finite_float(bayes["empirical_ville_fpr"], "bayes.empirical_ville_fpr")
    if bayes_max_e1 <= 1.0 or bayes_e1 > 1.0 + 1e-9:
        raise ValueError(f"bayes_martingale_violation: max={bayes_max_e1}, E[E_1]={bayes_e1}")
    if bayes_fpr > ALPHA_VILLE + 0.005:
        raise ValueError(f"bayes_ville_fpr_breach: fpr={bayes_fpr}")


def enforce_eq10_blowup_detected(eq9_eq10_report: dict[str, Any]) -> None:
    """Fail closed if the planted Eq. (10) counterexample fails to violate Kraft > 1 & Ville."""
    eq10 = eq9_eq10_report["eq10_refuted"]
    eq10_valid = _strict_bool(eq10["kraft_valid"], "eq10.kraft_valid")
    eq10_kraft = _finite_float(eq10["kraft_sum"], "eq10.kraft_sum")
    eq10_fpr = _finite_float(eq10["empirical_ville_fpr"], "eq10.empirical_ville_fpr")
    if eq10_valid or eq10_kraft <= 1.30:
        raise ValueError(f"eq10_counterexample_not_caught: kraft_sum={eq10_kraft}")
    if eq10_fpr < 0.95:
        raise ValueError(f"eq10_blowup_not_detected: fpr={eq10_fpr}")


def enforce_lpsi_codebook_kraft_separation(lpsi_report: dict[str, Any]) -> None:
    """Fail closed if unheadered codebook passes Kraft or fixed-slice / L^Psi headers fail Kraft."""
    raw_valid = _strict_bool(lpsi_report["unheadered_kraft_valid"], "lpsi.unheadered_kraft_valid")
    raw_sum = _finite_float(lpsi_report["unheadered_kraft_sum"], "lpsi.unheadered_kraft_sum")
    slice_valid = _strict_bool(lpsi_report["fixed_mn_slice_kraft_valid"], "lpsi.fixed_mn_slice_kraft_valid")
    slice_sum = _finite_float(lpsi_report["fixed_mn_slice_kraft_sum"], "lpsi.fixed_mn_slice_kraft_sum")
    lpsi_valid = _strict_bool(lpsi_report["lpsi_kraft_valid"], "lpsi.lpsi_kraft_valid")
    lpsi_sum = _finite_float(lpsi_report["lpsi_kraft_sum"], "lpsi.lpsi_kraft_sum")

    if raw_valid or raw_sum <= 1.0:
        raise ValueError(f"unheadered_codebook_kraft_not_violated: sum={raw_sum}")
    if not slice_valid or slice_sum > 1.0 + 1e-9:
        raise ValueError(f"fixed_mn_slice_kraft_failed: sum={slice_sum}")
    if not lpsi_valid or lpsi_sum > 1.0 + 1e-9:
        raise ValueError(f"lpsi_codebook_kraft_failed: sum={lpsi_sum}")


def enforce_occam_controls_gate(ctrl_rep: dict[str, Any]) -> None:
    """Fail closed if any of the 5 wave2/occam.py Kraft or SAVI BIC quarantine controls fail."""
    all_passed = _strict_bool(ctrl_rep.get("all_passed"), "occam.all_passed")
    if not all_passed:
        raise ValueError(f"occam_fail_closed_controls_failed: {ctrl_rep.get('controls')}")


def run_mdl596_kraft_canary_suite(
    *,
    trials: int = 25000,
    steps: int = 32,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Execute the full deterministic MDL-596 Kraft & SAVI canary mirror and enforce all gates."""
    t0 = time.perf_counter()
    eq_rep = evaluate_eq9_vs_eq10_fin2(trials=trials, steps=steps, seed=seed)
    lpsi_m2n2 = evaluate_lpsi_codebook_kraft_mirror(alphabet_size=2, length=2)
    lpsi_m3n3 = evaluate_lpsi_codebook_kraft_mirror(alphabet_size=3, length=3)
    ctrl_rep = evaluate_occam_fail_closed_controls()

    enforce_eq9_kraft_supermartingale_gate(eq_rep)
    enforce_eq10_blowup_detected(eq_rep)
    enforce_lpsi_codebook_kraft_separation(lpsi_m2n2)
    enforce_lpsi_codebook_kraft_separation(lpsi_m3n3)
    enforce_occam_controls_gate(ctrl_rep)

    canaries = [
        {
            "id": "mdl596_eq9_vs_eq10_kraft_canary",
            "lane": "MDL",
            "name": "pp0241_eq9_elbo_vs_refuted_eq10_kraft_canary",
            "verdict": "KILLED",
            "detail": (
                f"Eq.9 ELBO Kraft={eq_rep['eq9_elbo']['kraft_sum']:.4f}<=1 "
                f"(max E_1={eq_rep['eq9_elbo']['max_step_e1']:.3f}, E[E_1]={eq_rep['eq9_elbo']['exact_expected_e1']:.4f}, "
                f"Ville FPR={eq_rep['eq9_elbo']['empirical_ville_fpr']:.4f}<=0.05) "
                f"vs refuted Eq.10 Fin2 Kraft=2^(2/5)={eq_rep['eq10_refuted']['kraft_sum']:.4f}>1 "
                f"({eq_rep['steps']}-step E={eq_rep['eq10_refuted']['exact_final_step_wealth']:.1f}x, "
                f"FPR={eq_rep['eq10_refuted']['empirical_ville_fpr']:.4f} KILLED)"
            ),
        },
        {
            "id": "mdl596_lpsi_codebook_canary",
            "lane": "MDL",
            "name": "gut_audit06_m2n2_m3n3_unheadered_vs_lpsi_codebook_canary",
            "verdict": "KILLED",
            "detail": (
                f"Exhaustive M=2,N=2 & M=3,N=3 codebook mirror: unheadered N*H_b(p) Kraft="
                f"{lpsi_m2n2['unheadered_kraft_sum']:.4f}/{lpsi_m3n3['unheadered_kraft_sum']:.4f}>1 (KILLED) "
                f"vs fixed-(M,N) slice {lpsi_m2n2['fixed_mn_slice_kraft_sum']:.4f}/{lpsi_m3n3['fixed_mn_slice_kraft_sum']:.4f}<=1 "
                f"& L^Psi header {lpsi_m2n2['lpsi_kraft_sum']:.4f}/{lpsi_m3n3['lpsi_kraft_sum']:.4f}<=1 (PASS)"
            ),
        },
        {
            "id": "mdl596_bic_savi_quarantine_canary",
            "lane": "MDL",
            "name": "occam_bic_k_gt0_and_vocab_none_savi_quarantine",
            "verdict": "KILLED",
            "detail": "wave2/occam.py fail-closed 5/5 controls PASS: vocab_size=None, raw prefix_code_bits, legacy AST depth rejected; k>0 BIC quarantined savi_evalue_eligible=False",
        },
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "schema": "physproof-mdl596-kraft-canary-v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_ms": elapsed_ms,
        "ok": True,
        "eq9_vs_eq10": eq_rep,
        "lpsi_codebook": lpsi_m2n2,
        "lpsi_codebook_m3n3": lpsi_m3n3,
        "occam_controls": ctrl_rep,
        "canaries": canaries,
    }


def _resolve_op_secret(field_label: str) -> str:
    env_v = (os.environ.get(field_label) or os.environ.get(f"PHYSPROOF_{field_label}") or "").strip()
    if env_v:
        return env_v
    p = subprocess.run(
        ["op", "item", "get", "PhysProof Live Secrets (physproof.thisness.us)", "--vault", "Bot", "--fields", field_label, "--reveal"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout.strip()
    raise RuntimeError(f"Unable to resolve {field_label} from environment or 1Password Bot vault")


def publish_canary_to_live_sweep(
    report: dict[str, Any],
    origin: str = "https://physproof.thisness.us",
    *,
    allow_custom_origin: bool = False,
) -> dict[str, Any]:
    """Merge the verified MDL-596 Kraft canaries into live /lab-sweep.json without clobbering existing U1/U2/U3 data."""
    safe_origin = validate_live_origin(origin, allow_custom_origin=allow_custom_origin)
    sync_tok = _resolve_op_secret("SYNC_TOKEN")
    ingest_tok = _resolve_op_secret("LIVE_INGEST_TOKEN")

    eq9 = report["eq9_vs_eq10"]["eq9_elbo"]
    eq10 = report["eq9_vs_eq10"]["eq10_refuted"]
    steps = int(report["eq9_vs_eq10"]["steps"])
    lpsi = report["lpsi_codebook"]

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    frame = {
        "id": f"u1-mdl596-kraft-canary-{int(time.time())}",
        "ts_utc": now_utc,
        "lane": "MDL",
        "kind": "canary_mirror",
        "summary": (
            f"PP-0241/PP-0247 Empirical Canary Mirror PASS (class_c, kernel_authority=0): "
            f"Eq.9 ELBO Kraft={eq9['kraft_sum']:.4f} (max E_1={eq9['max_step_e1']:.3f}, FPR={eq9['empirical_ville_fpr']:.4f}) "
            f"vs refuted Eq.10 Kraft={eq10['kraft_sum']:.4f} ({steps}-step {eq10['exact_final_step_wealth']:.1f}x, "
            f"FPR={eq10['empirical_ville_fpr']:.4f} KILLED); "
            f"M=2,N=2 Kraft {lpsi['unheadered_kraft_sum']:.2f} -> slice {lpsi['fixed_mn_slice_kraft_sum']:.4f} / L^Psi {lpsi['lpsi_kraft_sum']:.4f}."
        ),
    }

    put_resp_json: dict[str, Any] = {}
    for attempt in range(4):
        with urllib.request.urlopen(f"{safe_origin}/lab-sweep.json", timeout=20) as resp:
            cur = json.loads(resp.read().decode("utf-8"))

        mdl_block = dict(cur.get("mdl") or {})
        mdl_block["kraft_canary_mirror"] = {
            "schema": report["schema"],
            "kernel_authority": KERNEL_AUTHORITY,
            "trust_tier": report["trust_tier"],
            "generated_at_utc": report["generated_at_utc"],
            "steps": steps,
            "eq9_kraft_sum": eq9["kraft_sum"],
            "eq9_max_step_e1": eq9["max_step_e1"],
            "eq9_ville_fpr": eq9["empirical_ville_fpr"],
            "eq10_kraft_sum": eq10["kraft_sum"],
            "eq10_final_step_wealth": eq10["exact_final_step_wealth"],
            "eq10_ville_fpr": eq10["empirical_ville_fpr"],
            "lpsi_unheadered_kraft": lpsi["unheadered_kraft_sum"],
            "lpsi_fixed_mn_slice_kraft": lpsi["fixed_mn_slice_kraft_sum"],
            "lpsi_headered_kraft": lpsi["lpsi_kraft_sum"],
            "occam_controls_all_passed": report["occam_controls"]["all_passed"],
        }

        payload = {
            "schema": "ppl-lab-sweep-v1",
            "merge_lane": "u1_mdl",
            "run_id": str(cur.get("run_id") or "wave2-gpu-20261221"),
            "status": str(cur.get("status") or "COMPLETED"),
            "updated_at_utc": now_utc,
            "mdl": mdl_block,
            "append_canaries": report["canaries"],
            "append_frames": [frame],
        }
        body_text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        assert_zero_pii(body_text, context="lab_sweep_mdl596_payload")

        req = urllib.request.Request(
            f"{safe_origin}/?file=lab-sweep.json",
            data=body_text.encode("utf-8"),
            method="PUT",
            headers={
                "Authorization": f"Bearer {sync_tok}",
                "Content-Type": "application/json; charset=utf-8",
                "X-PhysProof-File": "lab-sweep.json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                put_resp_json = json.loads(r.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as exc:
            if exc.code == 409 and attempt < 3:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise

    ws_payload = {
        "session_id": "mdl596-kraft-canary-mirror",
        "active": False,
        "active_module": "PhysProof.Foundations.InformationTheory.VariationalMDLCode",
        "model": "Forge MDL-596 Canary",
        "events": [
            {
                "kind": "status",
                "module": "PhysProof.Foundations.InformationTheory.VariationalMDLCode",
                "text": (
                    "[SWEEP|canary] lane=MDL | status=KILLED_3_OF_3 | trust_tier=class_c | kernel_authority=0 | "
                    f"eq9_kraft={eq9['kraft_sum']:.4f} | "
                    f"eq10_kraft={eq10['kraft_sum']:.4f} | "
                    f"eq10_fpr={eq10['empirical_ville_fpr']:.4f} | "
                    f"lpsi_kraft={lpsi['lpsi_kraft_sum']:.4f} | "
                    f"summary=PP-0241/PP-0247 & GUT-AUDIT-06 ({steps}-step) empirical canary mirror verified 3/3 KILLED against wave2/occam.py."
                ),
            }
        ],
    }
    ws_text = json.dumps(ws_payload, allow_nan=False)
    assert_zero_pii(ws_text, context="room_lab_mdl596_ingest")
    ws_req = urllib.request.Request(
        f"{safe_origin}/?log=ingest&room=lab",
        data=ws_text.encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {ingest_tok}",
            "Content-Type": "application/json; charset=utf-8",
            "X-PhysProof-Op": "ingest&room=lab",
        },
    )
    with urllib.request.urlopen(ws_req, timeout=15) as wr:
        ws_status = wr.status
    if ws_status < 200 or ws_status >= 300:
        raise RuntimeError(f"room=lab ingest failed with HTTP {ws_status}")

    return {"put_response": put_resp_json, "room_lab_status": ws_status}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run PP-0241/PP-0247 MDL-596 empirical Kraft canary mirror.")
    ap.add_argument("--trials", type=int, default=25000)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--publish-live", action="store_true")
    ap.add_argument("--origin", default="https://physproof.thisness.us")
    ap.add_argument("--allow-custom-origin", action="store_true")
    args = ap.parse_args()

    rep = run_mdl596_kraft_canary_suite(trials=args.trials, steps=args.steps, seed=args.seed)
    out: dict[str, Any] = {"report": rep}
    if args.publish_live:
        out["live_publish"] = publish_canary_to_live_sweep(
            rep,
            origin=args.origin,
            allow_custom_origin=args.allow_custom_origin,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
