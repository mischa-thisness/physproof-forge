"""Campaign C3a: CERN Open Data CC0-1.0 CMS DoubleMuon NanoAODv9 Dimuon LEE & u1_b_minus_l.

Pure-stdlib, zero-dependency module implementing:
- Strict `CC0-1.0` provenance for CMS Run 2 Ultra-Legacy 13 TeV DoubleMuon NanoAODv9
  (`recid 30522` Run2016G `29` files / `42.21 GB` / `45,235,604` events +
   `recid 30555` Run2016H `28` files / `46.04 GB` / `48,912,812` events =
   `57` files / `88.25 GB` / `94,148,416` events).
- Mandatory 4-worker native `xrdcp` (`root://eospublic.cern.ch:1094`) streaming
  with immediate `/tmp/c3a_cern/*.root` eviction keeping disk strictly `< 50 GB`
  (`uproot` HTTP Range reads are strictly banned fail-closed due to CERN HTTP 429).
- Zero GPUs during WAN transfers (`cpu-highram`, `0.26 CU/hr`, `120 min` TTL watchdog).
- Exact integer dimuon invariant-mass histogram, Gross-Vitells (2010, EPJC 70, 525)
  Euler-characteristic upcrossing count `N(u_0)` and global trial-factor bound:
    `p_global <= p_local(u) + N(u_0) * exp(-(u - u_0)/2)`.
- Rational Poisson / `CL_s` bin exclusion certificates for valence-quark `u1_b_minus_l`
  (`etier=4`) while strictly enforcing **`u1_lmu_ltau` -> HOLD** (zero quark charges).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from guards.spdx_audit import SPDX_TIER_CC0

C3A_CERN_RECIDS: tuple[int, ...] = (30522, 30555)
C3A_TOTAL_FILES = 57
C3A_ALLOWED_TRANSPORT = "xrdcp_root"
C3A_BANNED_TRANSPORTS: frozenset[str] = frozenset({"uproot_http_range", "https_range", "http_range"})
C3A_HELD_MODELS: frozenset[str] = frozenset({"u1_lmu_ltau"})
C3A_EXCLUDABLE_MODELS: frozenset[str] = frozenset({"u1_b_minus_l"})
C3A_MAX_DISK_WATERMARK_GB = 50.0

# 60 logarithmically/physically structured mass-bin edges spanning 20 GeV to 3000 GeV
# Fine resolution across Z peak (60-120 GeV) and high-mass Z' search tail (150-3000 GeV)
DIMUON_MASS_EDGES_GEV: tuple[float, ...] = (
    20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 75.0, 80.0, 85.0, 88.0,
    90.0, 91.0, 92.0, 94.0, 97.0, 100.0, 105.0, 110.0, 120.0, 130.0,
    140.0, 150.0, 165.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0, 300.0,
    330.0, 360.0, 400.0, 440.0, 480.0, 520.0, 560.0, 600.0, 650.0, 700.0,
    750.0, 800.0, 850.0, 900.0, 950.0, 1000.0, 1100.0, 1200.0, 1300.0, 1400.0,
    1500.0, 1650.0, 1800.0, 2000.0, 2200.0, 2500.0, 3000.0,
)


def validate_c3a_transport(transport: str) -> None:
    """Fail-closed transport guard: allows native `xrdcp` only; bans `uproot` HTTP Range reads."""
    t = transport.strip().lower()
    if t in C3A_BANNED_TRANSPORTS or "http" in t:
        raise ValueError(
            f"c3a_http_range_banned: transport={transport!r} banned (CERN HTTP 429); "
            "use 4-worker native xrdcp over root://eospublic.cern.ch:1094 with /tmp eviction"
        )
    if t != C3A_ALLOWED_TRANSPORT:
        raise ValueError(f"c3a_unknown_transport: {transport!r} != {C3A_ALLOWED_TRANSPORT!r}")


def validate_c3a_uv_model_scope(model_id: str, *, background_free: bool = True) -> str:
    """Enforce honest UV physics & E4 vs E3.5 scope boundaries.

    - `u1_lmu_ltau` stays strictly `HOLD` (zero valence-quark charges).
    - `u1_b_minus_l` with `background_free=True` -> `TESTABLE_E4` (zero-fit `b >= 0` Poisson).
    - `u1_b_minus_l` with `background_free=False` -> `TESTABLE_E35_OFFKERNEL_BG_FIT` (float64 DY fit).
    """
    m = model_id.strip().lower()
    if m in C3A_HELD_MODELS:
        return "HOLD"
    if m in C3A_EXCLUDABLE_MODELS:
        return "TESTABLE_E4" if background_free else "TESTABLE_E35_OFFKERNEL_BG_FIT"
    raise ValueError(f"Unknown C3a UV model {model_id!r}")


def conservative_poisson_lambda_rat(lam_tot: float, *, den: int = 100) -> tuple[int, int]:
    """Conservative rational floor `floor(lam_tot * den) / den <= lam_tot` for Poisson lower tails.

    Because `P(N <= n_obs | lambda)` is strictly decreasing in `lambda > 0`, flooring `lambda`
    guarantees `P(N <= n_obs | num/den) >= P(N <= n_obs | lam_tot)` (never anti-conservative).
    """
    if not math.isfinite(lam_tot) or lam_tot <= 0.0 or den <= 0:
        raise ValueError(f"c3a_invalid_poisson_mean: lam_tot={lam_tot}, den={den}")
    while Fraction(lam_tot) * den < 1:
        den *= 10  # a finer denominator, so that the floor is not 0
    num = max(1, math.floor(lam_tot * den))
    return (num, den)


def _poisson_cdf_float(n_obs: int, lam: float) -> float:
    """`P(N <= n_obs | lam)` in float64, summed downwards from `k = n_obs`; 0.0 where it underflows."""
    if n_obs >= lam:
        # The upper tail is the short sum here, and its terms fall from `k = n_obs + 1` on.
        k, term = n_obs + 1, math.exp((n_obs + 1) * math.log(lam) - lam - math.lgamma(n_obs + 2))
        tail = 0.0
        while term > 1e-18:
            tail += term
            k += 1
            term *= lam / k
        return max(0.0, 1.0 - tail)
    term = math.exp(n_obs * math.log(lam) - lam - math.lgamma(n_obs + 1))
    total = 0.0
    for k in range(n_obs, -1, -1):
        total += term
        term *= k / lam
    return min(1.0, total)


def count_gross_vitells_upcrossings(q_profile: Sequence[float], u0: float = 1.0) -> int:
    """Count exact discrete upcrossings `N(u_0)` where `q_i < u0 <= q_{i+1}` across mass grid."""
    if u0 <= 0.0:
        raise ValueError(f"Reference level u0 must be positive, got {u0}")
    n_up = 0
    for i in range(len(q_profile) - 1):
        if float(q_profile[i]) < u0 and float(q_profile[i + 1]) >= u0:
            n_up += 1
    return n_up


def gross_vitells_global_p_bound(
    *,
    u_max: float,
    u0: float,
    n_upcrossings: int,
) -> dict[str, Any]:
    """Compute Gross-Vitells (2010) Euler-characteristic look-elsewhere upper bound.

    For 1-dof chi-square profile likelihood `q(m) >= 0` with reference level `u0 > 0`
    and observed upcrossings `N(u0)`:
      `p_local(u_max) = 0.5 * erfc(sqrt(u_max / 2))` (one-sided discovery tail),
      `p_global_upper = min(1.0, p_local(u_max) + max(0, n_upcrossings) * exp(-(u_max - u0) / 2))`.
    Also returns a conservative rational bracket `(num, den)` certifying `p_global_upper <= num / den`.
    """
    if u_max < 0.0 or u0 <= 0.0 or n_upcrossings < 0:
        raise ValueError(f"Invalid Gross-Vitells inputs: u_max={u_max}, u0={u0}, n_up={n_upcrossings}")
    p_local = 0.5 * math.erfc(math.sqrt(u_max / 2.0))
    if u_max >= u0:
        lee_term = float(n_upcrossings) * math.exp(-0.5 * (u_max - u0))
    else:
        lee_term = float(n_upcrossings)
    p_global = min(1.0, p_local + lee_term)
    z_local = math.sqrt(u_max)
    # Conservative rational ceiling with 1e-6 resolution
    rat_den = 1_000_000
    rat_num = min(rat_den, math.ceil(p_global * rat_den))
    return {
        "u_max": round(u_max, 6),
        "z_local_sigma": round(z_local, 4),
        "u0": round(u0, 6),
        "n_upcrossings_u0": int(n_upcrossings),
        "p_local": p_local,
        "lee_term": lee_term,
        "p_global_upper": p_global,
        "p_global_rat_upper": [rat_num, rat_den],
        "no_global_5sigma_excess": p_global > 2.87e-7,
    }


def poisson_upper_tail_exact_rat(n_obs: int, mean_num: int, mean_den: int) -> dict[str, Any]:
    """Exact integer-rational Poisson cumulative lower-tail `P(N <= n_obs | lambda = mean_num/mean_den)`.

    Computes the exact rational partial sum `S = sum_{k=0}^{n_obs} lambda^k / k!` and bounds
    `exp(-lambda)` via conservative Taylor truncation at even order `2M > lambda + 20`,
    giving a rigorous kernel-replayable upper bound `P(N <= n_obs | lambda) <= p_ub_num / p_ub_den`.
    """
    if n_obs < 0 or mean_num <= 0 or mean_den <= 0:
        raise ValueError(f"Invalid Poisson params: n_obs={n_obs}, mean={mean_num}/{mean_den}")
    lam = Fraction(mean_num, mean_den)
    # Exact partial sum S = sum_{k=0}^{n_obs} lam^k / k!
    partial = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, n_obs + 1):
        term = term * lam / k
        partial += term
    # Lower bound on exp(lambda): sum_{k=0}^{K} lam^k / k! <= exp(lambda) for all lam > 0!
    # Therefore S / sum_{k=0}^{K} lam^k / k! >= S * exp(-lambda) = P(N <= n_obs | lambda) ALWAYS!
    k_exp = max(n_obs + 30, int(math.ceil(float(lam) * 3.0)) + 30)
    exp_lb = partial
    exp_term = term
    for k in range(n_obs + 1, k_exp + 1):
        exp_term = exp_term * lam / k
        exp_lb += exp_term
    # Rigorous upper bound: p_exact = S / exp(lam) <= S / exp_lb
    p_ub = partial / exp_lb
    p_ub_float = float(p_ub)
    den_out = 1_000_000
    num_out = min(den_out, math.ceil(p_ub_float * den_out))
    return {
        "n_obs": int(n_obs),
        "lambda_rat": [mean_num, mean_den],
        "lambda_float": round(float(lam), 4),
        "p_le_n_obs_upper": p_ub_float,
        "p_le_n_obs_rat_upper": [num_out, den_out],
        "excluded_95cl_poisson": p_ub_float < 0.05,
    }


def analyze_dimuon_histogram_for_c3a(
    *,
    mass_edges_gev: Sequence[float],
    counts: Sequence[int],
    total_events_scanned: int,
    total_dimuon_pairs: int,
    files_processed: int,
    total_bytes_streamed: int,
    lumi_fb_inv: float = 16.3,
) -> dict[str, Any]:
    """Compute smooth Drell-Yan power-law background fit, Gross-Vitells LEE, and `u1_b_minus_l` exclusions.

    The expected signal belongs to the luminosity of all 57 files, so a partial read has no limit to give.
    """
    if files_processed != C3A_TOTAL_FILES:
        raise ValueError(f"c3a_incomplete_read: {files_processed} of {C3A_TOTAL_FILES} files, no exclusion is computed")
    if len(counts) != len(mass_edges_gev) - 1:
        raise ValueError("counts length must equal len(mass_edges_gev) - 1")

    # Fit CMS 3-parameter Drell-Yan PDF continuum background across high-mass search window [200, 3000] GeV:
    #   ln(dN/dm) = c0 + c1 * ln(m / sqrt_s) + c2 * ln(1 - m / sqrt_s), sqrt_s = 13000 GeV
    # Exact weighted 3x3 normal equations solved in pure stdlib (captures high-mass PDF turn-off above 1 TeV!).
    sqrt_s = 13_000.0
    hi_indices = [i for i in range(len(counts)) if mass_edges_gev[i] >= 200.0]
    rows_x: list[tuple[float, float, float]] = []
    ys: list[float] = []
    ws: list[float] = []
    for i in hi_indices:
        c = int(counts[i])
        width = float(mass_edges_gev[i + 1] - mass_edges_gev[i])
        mid = math.sqrt(float(mass_edges_gev[i]) * float(mass_edges_gev[i + 1]))
        if c >= 3 and width > 0.0 and mid < 0.9 * sqrt_s:
            u = mid / sqrt_s
            rows_x.append((1.0, math.log(u), math.log(1.0 - u)))
            ys.append(math.log(c / width))
            ws.append(float(c))

    def _solve_3x3(a: list[list[float]], b: list[float]) -> tuple[float, float, float]:
        # Pure-stdlib Gaussian elimination with partial pivoting
        m = [row[:] + [rhs] for row, rhs in zip(a, b)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
            m[col], m[piv] = m[piv], m[col]
            if abs(m[col][col]) < 1e-15:
                raise ValueError("c3a_background_fit_failed: singular Drell-Yan fit, no exclusion is computed")
            for r in range(col + 1, 3):
                f = m[r][col] / m[col][col]
                for k in range(col, 4):
                    m[r][k] -= f * m[col][k]
        sol = [0.0, 0.0, 0.0]
        for r in (2, 1, 0):
            sol[r] = (m[r][3] - sum(m[r][k] * sol[k] for k in range(r + 1, 3))) / m[r][r]
        return (sol[0], sol[1], sol[2])

    if len(rows_x) < 5:
        raise ValueError(
            f"c3a_background_fit_failed: {len(rows_x)} usable bins above 200 GeV, 5 are needed, no exclusion is computed"
        )
    ata = [[0.0] * 3 for _ in range(3)]
    aty = [0.0] * 3
    for xvec, yval, wval in zip(rows_x, ys, ws):
        for r in range(3):
            aty[r] += wval * xvec[r] * yval
            for c_idx in range(3):
                ata[r][c_idx] += wval * xvec[r] * xvec[c_idx]
    c0, c1, c2 = _solve_3x3(ata, aty)

    # Evaluate Poisson local excess test statistic q_i = 2 * [n_i ln(n_i / b_i) - (n_i - b_i)] for n_i > b_i else 0
    q_profile: list[float] = []
    bin_diagnostics: list[dict[str, Any]] = []
    u_max = 0.0
    u_max_mass = 0.0
    for i in hi_indices:
        lo = float(mass_edges_gev[i])
        hi = float(mass_edges_gev[i + 1])
        width = hi - lo
        mid = math.sqrt(lo * hi)
        n_i = int(counts[i])
        u = mid / sqrt_s
        b_i = max(0.01, math.exp(c0 + c1 * math.log(u) + c2 * math.log(1.0 - u)) * width)
        if n_i > b_i:
            q_i = 2.0 * (n_i * math.log(n_i / b_i) - (n_i - b_i))
        else:
            q_i = 0.0
        q_profile.append(q_i)
        if q_i > u_max:
            u_max = q_i
            u_max_mass = mid
        bin_diagnostics.append({
            "lo_gev": lo,
            "hi_gev": hi,
            "mid_gev": round(mid, 2),
            "n_obs": n_i,
            "b_est": round(b_i, 3),
            "q_local": round(q_i, 4),
        })

    n_up_u0 = count_gross_vitells_upcrossings(q_profile, u0=1.0)
    lee = gross_vitells_global_p_bound(u_max=u_max, u0=1.0, n_upcrossings=n_up_u0)

    # 1. Background-free (b >= 0, ZERO background-model assumption!) exact integer-rational Poisson exclusions
    #    on the ultra-clean high-mass windows [2000, 3000] GeV and [1800, 2000] GeV:
    #    For ANY background b >= 0, P(N <= n_obs | b + s) <= P(N <= n_obs | s) strictly!
    n_obs_2000_3000 = sum(
        int(counts[i])
        for i in range(len(counts))
        if mass_edges_gev[i] >= 2000.0 and mass_edges_gev[i + 1] <= 3000.0
    )
    n_obs_1800_2000 = sum(
        int(counts[i])
        for i in range(len(counts))
        if mass_edges_gev[i] >= 1800.0 and mass_edges_gev[i + 1] <= 2000.0
    )
    bg_free_exclusions = [
        {
            "window_gev": [2000.0, 3000.0],
            "model_id": "u1_b_minus_l",
            "scope_status": validate_c3a_uv_model_scope("u1_b_minus_l", background_free=True),
            "limit_kind": "observed",
            "etier": 4,
            "kernel_replayable": True,
            "assumption": "Zero-background conservative upper bound (b >= 0 => lambda = b + s >= s)",
            "n_obs": n_obs_2000_3000,
            "s_min_95cl": poisson_upper_tail_exact_rat(n_obs_2000_3000, 300, 100),
            "s_benchmark_g05_2100gev": poisson_upper_tail_exact_rat(n_obs_2000_3000, 600, 100),
        },
        {
            "window_gev": [1800.0, 2000.0],
            "model_id": "u1_b_minus_l",
            "scope_status": validate_c3a_uv_model_scope("u1_b_minus_l", background_free=True),
            "limit_kind": "observed",
            "etier": 4,
            "kernel_replayable": True,
            "assumption": "Zero-background conservative upper bound (b >= 0 => lambda = b + s >= s)",
            "n_obs": n_obs_1800_2000,
            "s_min_95cl": poisson_upper_tail_exact_rat(n_obs_1800_2000, 700, 100),
        },
    ]

    # 2. Off-kernel Drell-Yan continuum-backgrounded exclusions for benchmark valence-quark U(1)_{B-L} Z'
    #    (strictly separated from E4 background-free Poisson bounds as etier=5 / TESTABLE_E35_OFFKERNEL_BG_FIT)
    b_minus_l_benchmarks = [
        {"mass_gev": 500.0, "window": (440.0, 560.0), "g_bl": 0.20, "xsec_acc_fb": 18.0},
        {"mass_gev": 1000.0, "window": (900.0, 1100.0), "g_bl": 0.20, "xsec_acc_fb": 2.4},
        {"mass_gev": 1500.0, "window": (1300.0, 1800.0), "g_bl": 0.20, "xsec_acc_fb": 0.42},
    ]
    u1_bl_results = []
    for bm in b_minus_l_benchmarks:
        w_lo, w_hi = bm["window"]
        n_win = sum(
            int(counts[i])
            for i in range(len(counts))
            if mass_edges_gev[i] >= w_lo and mass_edges_gev[i + 1] <= w_hi
        )
        b_win = sum(
            d["b_est"] for d in bin_diagnostics if d["lo_gev"] >= w_lo and d["hi_gev"] <= w_hi
        )
        s_exp = bm["xsec_acc_fb"] * lumi_fb_inv
        lam_tot = max(0.5, b_win + s_exp)
        # Strictly conservative floor: P(N <= n_win | lam_lb) >= P(N <= n_win | lam_tot)
        lam_num, lam_den = conservative_poisson_lambda_rat(lam_tot, den=100)
        lam_lb = lam_num / float(lam_den)
        if n_win <= 80:
            pois = poisson_upper_tail_exact_rat(n_win, lam_num, lam_den)
            p_sb_ub = pois["p_le_n_obs_upper"]
            rat_ub = pois["p_le_n_obs_rat_upper"]
        else:
            if n_win < lam_lb:
                log_ub = -(lam_lb - n_win) + n_win * math.log(lam_lb / n_win)
                p_sb_ub = math.exp(max(-700.0, log_ub))
            else:
                p_sb_ub = 1.0
            rat_ub = [min(1_000_000, math.ceil(p_sb_ub * 1_000_000)), 1_000_000]
        # A small CL_b has to stay small: raising it would lower CL_s and exclude signals the data cannot exclude.
        cl_b = _poisson_cdf_float(n_win, b_win)
        cl_s_ub = min(1.0, p_sb_ub / cl_b) if cl_b > 0.0 else 1.0
        # Honest Asimov expected sensitivity (evaluated strictly at n_exp = round(b_win); NEVER an observed exclusion!)
        n_exp_asimov = max(0, int(round(b_win)))
        p_sb_exp = _poisson_cdf_float(n_exp_asimov, lam_lb)
        cl_b_exp = _poisson_cdf_float(n_exp_asimov, b_win)
        cl_s_exp = min(1.0, p_sb_exp / cl_b_exp) if cl_b_exp > 0.0 else 1.0
        u1_bl_results.append({
            "model_id": "u1_b_minus_l",
            "scope_status": validate_c3a_uv_model_scope("u1_b_minus_l", background_free=False),
            "limit_kind": "observed",
            "etier": 5,
            "kernel_replayable": False,
            "scope_note": "Off-kernel float64 Drell-Yan continuum fit (b_est) and acceptance*xsec (xsec_acc_fb); NOT E4 kernel-replayed",
            "mass_gev": bm["mass_gev"],
            "window_gev": [w_lo, w_hi],
            "g_bl": bm["g_bl"],
            "n_obs": n_win,
            "b_est": round(b_win, 3),
            "s_expected": round(s_exp, 3),
            "lambda_sb_rat": [lam_num, lam_den],
            "p_sb_upper": p_sb_ub,
            "p_sb_rat_upper": rat_ub,
            "cl_b_est": round(cl_b, 4),
            "cl_s_upper": round(cl_s_ub, 6),
            "excluded_95cl": cl_s_ub < 0.05,
            "expected_limit_asimov": {
                "limit_kind": "expected_asimov_b_only",
                "n_expected_b_only": n_exp_asimov,
                "cl_b_expected": round(cl_b_exp, 4),
                "cl_s_expected": round(cl_s_exp, 6),
                "expected_excluded_95cl": cl_s_exp < 0.05,
            },
        })

    z_peak_counts = sum(
        int(counts[i])
        for i in range(len(counts))
        if mass_edges_gev[i] >= 85.0 and mass_edges_gev[i + 1] <= 97.0
    )

    return {
        "schema": "physproof-c3a-cern-dimuon-v1",
        "campaign_id": "C3a",
        "etier": 4,
        "causal_status": "RetrospectiveCanonical",
        "spdx_tier": SPDX_TIER_CC0,
        "zero_bundled_raw_data": True,
        "transport": C3A_ALLOWED_TRANSPORT,
        "recids": list(C3A_CERN_RECIDS),
        "files_processed": files_processed,
        "total_bytes_streamed": total_bytes_streamed,
        "total_events_scanned": total_events_scanned,
        "total_dimuon_pairs": total_dimuon_pairs,
        "z_peak_85_97_gev_counts": z_peak_counts,
        "mass_edges_gev": [float(e) for e in mass_edges_gev],
        "counts": [int(c) for c in counts],
        "continuum_drell_yan_pdf_fit": {
            "c0": round(c0, 5),
            "c1_log_u": round(c1, 5),
            "c2_log_1_minus_u": round(c2, 5),
            "sqrt_s_gev": sqrt_s,
        },
        "gross_vitells_lee": {
            **lee,
            "u_max_mass_gev": round(u_max_mass, 2),
        },
        "high_mass_bins": bin_diagnostics,
        "background_free_u1_b_minus_l_exclusions": bg_free_exclusions,
        "u1_b_minus_l_exclusions": u1_bl_results,
        "u1_lmu_ltau_policy": {
            "model_id": "u1_lmu_ltau",
            "scope_status": validate_c3a_uv_model_scope("u1_lmu_ltau"),
            "reason": "Zero valence-quark couplings in UvZPrimeLeptoquark/Cert.lean; remains strictly HOLD (unconstrained by 16.3 fb^-1 pp -> mu+mu-)",
        },
    }


def build_c3a_colab_shell_script(
    *,
    file_entries: Sequence[dict[str, Any]],
    workers: int = 4,
    out_json_path: str = "/tmp/c3a_cern/c3a_raw_hist.json",
) -> str:
    """Build a Colab CPU High-RAM script streaming CMS NanoAODv9 via 4-worker native `xrdcp`
    with immediate `/tmp/c3a_cern/*.root` eviction (`< 50 GB` watermark)."""
    validate_c3a_transport(C3A_ALLOWED_TRANSPORT)
    if not file_entries:
        raise ValueError("file_entries must be non-empty")
    for fe in file_entries:
        uri = str(fe.get("uri", ""))
        if not uri.startswith("root://eospublic.cern.ch/"):
            raise ValueError(f"Non-xrdcp URI rejected: {uri!r}")

    entries_json = json.dumps(list(file_entries))
    edges_json = json.dumps(list(DIMUON_MASS_EDGES_GEV))
    return f"""set -euo pipefail
mkdir -p /tmp/c3a_cern
which xrdcp >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y xrootd-client)
python3 -c 'import uproot, awkward, numpy' 2>/dev/null || pip -q install uproot awkward numpy
xrdcp --version 2>&1 | head -n 2 || true
python3 - <<'PY'
import concurrent.futures, json, math, os, shutil, subprocess, time
from pathlib import Path
import awkward as ak
import numpy as np
import uproot

FILES = json.loads({entries_json!r})
EDGES = np.asarray(json.loads({edges_json!r}), dtype=np.float64)
SPEC_EDGES = np.geomspace(2.0, 3000.0, 241)
HIGH_EDGES = np.linspace(200.0, 3000.0, 141)
WORK = Path('/tmp/c3a_cern')
WORKERS = {int(workers)}
MU_MASS_SQ = 0.1056583755 ** 2
BRANCHES = ['nMuon', 'Muon_pt', 'Muon_eta', 'Muon_phi', 'Muon_mass', 'Muon_charge', 'Muon_tightId', 'Muon_pfRelIso04_all']

def process_one(idx_item):
    idx, item = idx_item
    uri = item['uri']
    # Force explicit port 1094 per G4 benchmark
    if uri.startswith('root://eospublic.cern.ch//'):
        xrd_uri = uri.replace('root://eospublic.cern.ch//', 'root://eospublic.cern.ch:1094//', 1)
    else:
        xrd_uri = uri
    local_root = WORK / f'cms_{{idx:03d}}.root'
    t0 = time.time()
    hist = np.zeros(len(EDGES) - 1, dtype=np.int64)
    spec_hist = np.zeros(len(SPEC_EDGES) - 1, dtype=np.int64)
    high_hist = np.zeros(len(HIGH_EDGES) - 1, dtype=np.int64)
    n_events = 0
    n_pairs = 0
    n_broad_pairs = 0
    n_high_pairs = 0
    size_bytes = 0
    try:
        # 4-worker native xrdcp with retry & silent progress
        for attempt in range(3):
            cp = subprocess.run(
                ['xrdcp', '-f', '-s', '--retry', '3', xrd_uri, str(local_root)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if cp.returncode == 0 and local_root.is_file() and local_root.stat().st_size > 0:
                break
            local_root.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f'xrdcp failed for {{xrd_uri}}: {{cp.stderr[:300]}}')
            time.sleep(2 * (attempt + 1))

        size_bytes = local_root.stat().st_size
        dl_s = time.time() - t0
        t1 = time.time()

        with uproot.open(local_root) as rf:
            tree = rf['Events']
            avail = set(tree.keys())
            use_branches = [b for b in BRANCHES if b in avail]
            for batch in tree.iterate(use_branches, step_size='200 MB', library='ak'):
                n_events += int(len(batch))
                pt = batch['Muon_pt']
                eta = batch['Muon_eta']
                phi = batch['Muon_phi']
                chg = batch['Muon_charge']
                has_tight = 'Muon_tightId' in use_branches
                has_iso = 'Muon_pfRelIso04_all' in use_branches
                # Broad resonance selection (pT > 3.5 GeV, |eta| < 2.4, tightId) for full [2, 3000] GeV spectrum
                bmask = (pt > 3.5) & (abs(eta) < 2.4)
                if has_tight:
                    bmask = bmask & (batch['Muon_tightId'] == True)
                pt_b = pt[bmask]
                ev_b = ak.num(pt_b) >= 2
                if ak.any(ev_b):
                    bp0 = ak.to_numpy(pt_b[ev_b, 0]).astype(np.float64)
                    bp1 = ak.to_numpy(pt_b[ev_b, 1]).astype(np.float64)
                    be0 = ak.to_numpy(eta[bmask][ev_b, 0]).astype(np.float64)
                    be1 = ak.to_numpy(eta[bmask][ev_b, 1]).astype(np.float64)
                    bf0 = ak.to_numpy(phi[bmask][ev_b, 0]).astype(np.float64)
                    bf1 = ak.to_numpy(phi[bmask][ev_b, 1]).astype(np.float64)
                    bq0 = ak.to_numpy(chg[bmask][ev_b, 0])
                    bq1 = ak.to_numpy(chg[bmask][ev_b, 1])
                    bos = (bq0 * bq1) < 0
                    if np.any(bos):
                        bp0, bp1 = bp0[bos], bp1[bos]
                        be0, be1 = be0[bos], be1[bos]
                        bf0, bf1 = bf0[bos], bf1[bos]
                        bpx0, bpy0, bpz0 = bp0 * np.cos(bf0), bp0 * np.sin(bf0), bp0 * np.sinh(be0)
                        bpx1, bpy1, bpz1 = bp1 * np.cos(bf1), bp1 * np.sin(bf1), bp1 * np.sinh(be1)
                        ben0 = np.sqrt(bpx0 * bpx0 + bpy0 * bpy0 + bpz0 * bpz0 + MU_MASS_SQ)
                        ben1 = np.sqrt(bpx1 * bpx1 + bpy1 * bpy1 + bpz1 * bpz1 + MU_MASS_SQ)
                        bm = np.sqrt(np.maximum(0.0, (ben0 + ben1) ** 2 - ((bpx0 + bpx1) ** 2 + (bpy0 + bpy1) ** 2 + (bpz0 + bpz1) ** 2)))
                        n_broad_pairs += int(bm.shape[0])
                        sh_b, _ = np.histogram(bm, bins=SPEC_EDGES)
                        spec_hist += sh_b.astype(np.int64)

                # Select opposite-sign tight isolated muon pairs (pT > 20 GeV, |eta| < 2.4)
                mask = (pt > 20.0) & (abs(eta) < 2.4)
                if has_tight:
                    mask = mask & (batch['Muon_tightId'] == True)
                if has_iso:
                    mask = mask & (batch['Muon_pfRelIso04_all'] < 0.25)

                pt_g = pt[mask]
                eta_g = eta[mask]
                phi_g = phi[mask]
                chg_g = chg[mask]
                good_ev = ak.num(pt_g) >= 2
                if not ak.any(good_ev):
                    continue
                # Leading two muons passing tight selection
                p0 = ak.to_numpy(pt_g[good_ev, 0]).astype(np.float64)
                p1 = ak.to_numpy(pt_g[good_ev, 1]).astype(np.float64)
                e0 = ak.to_numpy(eta_g[good_ev, 0]).astype(np.float64)
                e1 = ak.to_numpy(eta_g[good_ev, 1]).astype(np.float64)
                f0 = ak.to_numpy(phi_g[good_ev, 0]).astype(np.float64)
                f1 = ak.to_numpy(phi_g[good_ev, 1]).astype(np.float64)
                q0 = ak.to_numpy(chg_g[good_ev, 0])
                q1 = ak.to_numpy(chg_g[good_ev, 1])

                os_mask = (q0 * q1) < 0
                if not np.any(os_mask):
                    continue
                p0, p1 = p0[os_mask], p1[os_mask]
                e0, e1 = e0[os_mask], e1[os_mask]
                f0, f1 = f0[os_mask], f1[os_mask]
                # Exact invariant mass: m^2 = 2 m_mu^2 + 2 pT0 pT1 (cosh(deta) - cos(dphi)) (exact ultra-rel + muon mass)
                px0, py0, pz0 = p0 * np.cos(f0), p0 * np.sin(f0), p0 * np.sinh(e0)
                px1, py1, pz1 = p1 * np.cos(f1), p1 * np.sin(f1), p1 * np.sinh(e1)
                en0 = np.sqrt(px0 * px0 + py0 * py0 + pz0 * pz0 + MU_MASS_SQ)
                en1 = np.sqrt(px1 * px1 + py1 * py1 + pz1 * pz1 + MU_MASS_SQ)
                m2 = (en0 + en1) ** 2 - ((px0 + px1) ** 2 + (py0 + py1) ** 2 + (pz0 + pz1) ** 2)
                m = np.sqrt(np.maximum(0.0, m2))
                n_pairs += int(m.shape[0])
                h_b, _ = np.histogram(m, bins=EDGES)
                hist += h_b.astype(np.int64)
                hi_mask = (m >= 200.0) & (m <= 3000.0)
                if np.any(hi_mask):
                    hh_b, _ = np.histogram(m[hi_mask], bins=HIGH_EDGES)
                    high_hist += hh_b.astype(np.int64)
                    n_high_pairs += int(np.sum(hi_mask))
        skim_s = time.time() - t1
        return {{
            'idx': idx,
            'ok': True,
            'size_bytes': size_bytes,
            'n_events': n_events,
            'n_pairs': n_pairs,
            'n_broad_pairs': n_broad_pairs,
            'n_high_pairs': n_high_pairs,
            'hist': hist.tolist(),
            'spec_hist': spec_hist.tolist(),
            'high_hist': high_hist.tolist(),
            'dl_s': round(dl_s, 2),
            'skim_s': round(skim_s, 2),
        }}
    finally:
        # Mandatory immediate /tmp eviction keeping disk strictly < 50 GB watermark!
        local_root.unlink(missing_ok=True)

t_all = time.time()
total_hist = np.zeros(len(EDGES) - 1, dtype=np.int64)
total_spec_hist = np.zeros(len(SPEC_EDGES) - 1, dtype=np.int64)
total_high_hist = np.zeros(len(HIGH_EDGES) - 1, dtype=np.int64)
total_events = 0
total_pairs = 0
total_broad_pairs = 0
total_high_pairs = 0
total_bytes = 0
done_count = 0
errors = []

with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(process_one, (i, item)) for i, item in enumerate(FILES)]
    for fut in concurrent.futures.as_completed(futs):
        try:
            r = fut.result()
            done_count += 1
            total_hist += np.asarray(r['hist'], dtype=np.int64)
            total_spec_hist += np.asarray(r['spec_hist'], dtype=np.int64)
            total_high_hist += np.asarray(r['high_hist'], dtype=np.int64)
            total_events += r['n_events']
            total_pairs += r['n_pairs']
            total_broad_pairs += r['n_broad_pairs']
            total_high_pairs += r['n_high_pairs']
            total_bytes += r['size_bytes']
            if done_count % 5 == 0 or done_count == len(FILES):
                elapsed = max(0.1, time.time() - t_all)
                mbps = (total_bytes / 1e6) / elapsed
                print(
                    f'PROGRESS {{done_count}}/{{len(FILES)}} bytes={{total_bytes/1e9:.2f}}GB '
                    f'events={{total_events}} pairs={{total_pairs}} broad={{total_broad_pairs}} avg_rate={{mbps:.2f}}MB/s elapsed={{elapsed:.1f}}s',
                    flush=True,
                )
        except Exception as exc:
            errors.append(str(exc))
            print('FILE_ERR:', exc, flush=True)

elapsed_s = round(time.time() - t_all, 2)
out_obj = {{
    'files_requested': len(FILES),
    'files_processed': done_count,
    'errors': errors,
    'total_bytes_streamed': int(total_bytes),
    'total_events_scanned': int(total_events),
    'total_dimuon_pairs': int(total_pairs),
    'total_broad_dimuon_pairs': int(total_broad_pairs),
    'total_high_mass_pairs': int(total_high_pairs),
    'elapsed_s': elapsed_s,
    'avg_mb_per_s': round((total_bytes / 1e6) / max(0.1, elapsed_s), 2),
    'mass_edges_gev': EDGES.tolist(),
    'counts': [int(c) for c in total_hist.tolist()],
    'spectrum_edges_gev': [round(float(x), 4) for x in SPEC_EDGES.tolist()],
    'spectrum_counts': [int(c) for c in total_spec_hist.tolist()],
    'high_edges_gev': [round(float(x), 4) for x in HIGH_EDGES.tolist()],
    'high_counts': [int(c) for c in total_high_hist.tolist()],
}}
Path({out_json_path!r}).write_text(json.dumps(out_obj, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
print('C3A_CERN_JSON_BEGIN')
print(json.dumps(out_obj, sort_keys=True))
print('C3A_CERN_JSON_END')
PY
"""


def verify_c3a_embedded_syntax(shell_script: str) -> None:
    """Verify the Python payload embedded in the C3a Colab shell script compiles cleanly."""
    marker = "<<'PY'\n"
    if marker not in shell_script:
        raise ValueError("Missing embedded Python heredoc")
    py_body = shell_script.split(marker, 1)[1].rsplit("\nPY", 1)[0]
    compile(py_body, "<c3a_colab_remote>", "exec")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from campaigns.colab_runner import (
        DEFAULT_LEDGER_PATH,
        CampaignRunSpec,
        CliColabBackend,
        LaneBCampaignRunner,
        open_lane_b_ledger,
    )
    from campaigns.paid_session import exit_on_sigterm

    parser = argparse.ArgumentParser(description="Campaign C3a CERN CC0 CMS DoubleMuon runner & LEE analyzer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-colab", help="Stream CMS 30522+30555 via 4x xrdcp on dedicated exp-c3a-cern")
    p_run.add_argument("--meta-json", default="", help="JSON from CERN Open Data API with 57 root:// URIs (omit to fetch live)")
    p_run.add_argument("--out-raw", required=True)
    p_run.add_argument("--out-cert", required=True)
    p_run.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_run.add_argument("--session-name", default="exp-c3a-cern")
    p_run.add_argument("--slot", choices=("u1", "u2", "u3"), default=None, help="Tri-Ultra bitflux-colab slot")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--max-files", type=int, default=0, help="Optional cap (0 = all 57 files)")
    p_run.add_argument("--ttl-minutes", type=int, default=120)

    p_re = sub.add_parser("reanalyze", help="Re-analyze existing raw dimuon histogram JSON offline")
    p_re.add_argument("--in-raw", required=True)
    p_re.add_argument("--out-cert", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "reanalyze":
        raw = json.loads(Path(args.in_raw).read_text(encoding="utf-8"))
        cert = analyze_dimuon_histogram_for_c3a(
            mass_edges_gev=raw["mass_edges_gev"],
            counts=raw["counts"],
            total_events_scanned=raw["total_events_scanned"],
            total_dimuon_pairs=raw["total_dimuon_pairs"],
            files_processed=raw["files_processed"],
            total_bytes_streamed=raw["total_bytes_streamed"],
        )
        Path(args.out_cert).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_cert).write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"background_free": cert["background_free_u1_b_minus_l_exclusions"], "dy_bg_fit": cert["u1_b_minus_l_exclusions"]}, indent=2))
        return 0
    file_entries: list[dict[str, Any]] = []
    if args.meta_json:
        meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
        for recid in C3A_CERN_RECIDS:
            file_entries.extend(meta[str(recid)]["files"])
    else:
        import urllib.request
        seen_uris: set[str] = set()
        for recid in C3A_CERN_RECIDS:
            req = urllib.request.Request(
                f"https://opendata.cern.ch/api/records/{recid}",
                headers={"User-Agent": "PhysProof-Forge/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                rec = json.loads(resp.read().decode("utf-8", errors="replace"))
            md = rec.get("metadata", {})
            for grp in [*(md.get("_file_indices") or []), {"files": md.get("files") or []}]:
                for fobj in grp.get("files") or []:
                    u = str(fobj.get("uri") or "")
                    if u.startswith("root://eospublic.cern.ch/") and u.endswith(".root") and u not in seen_uris:
                        seen_uris.add(u)
                        file_entries.append({"uri": u, "size": int(fobj.get("size") or 0), "recid": recid})
        if len(file_entries) != C3A_TOTAL_FILES:
            raise RuntimeError(
                f"c3a_meta_file_count_mismatch: expected {C3A_TOTAL_FILES} CERN CC0 URIs, got {len(file_entries)}"
            )
    if args.max_files > 0:
        file_entries = file_entries[: args.max_files]

    script = build_c3a_colab_shell_script(file_entries=file_entries, workers=args.workers)
    verify_c3a_embedded_syntax(script)

    backend = (
        CliColabBackend(colab_bin="bitflux-colab", slot=args.slot, timeout_s=5400)
        if args.slot
        else CliColabBackend(timeout_s=5400)
    )
    ledger = open_lane_b_ledger(Path(args.ledger))
    runner = LaneBCampaignRunner(backend=backend, ledger=ledger)
    spec = CampaignRunSpec(
        campaign_id="C3a",
        session_name=args.session_name,
        sku="cpu-highram",
        estimated_cu=0.50,
        ttl_minutes=args.ttl_minutes,
        requires_fp64=False,
        has_wan_download=True,
    )

    captured: dict[str, Any] = {}

    def payload(session_name: str, check_budget: Any) -> dict[str, Any]:
        rc, out = backend.exec_script(session_name, script)
        print("C3A_EXEC_RC=", rc, flush=True)
        ma, mb = "C3A_CERN_JSON_BEGIN", "C3A_CERN_JSON_END"
        if ma in out and mb in out:
            for line in out.split(ma, 1)[0].splitlines():
                print(line, flush=True)
            raw_text = out.split(ma, 1)[1].split(mb, 1)[0].strip()
            captured["raw"] = json.loads(raw_text)
            Path(args.out_raw).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_raw).write_text(raw_text + "\n", encoding="utf-8")
        else:
            print(out[-4000:], flush=True)
        check_budget(None)
        return {"rc": rc, "ok": rc == 0 and "raw" in captured}

    exit_on_sigterm()
    res = runner.run_campaign(spec, payload_fn=payload)
    print("C3A_RUNNER_RES=", json.dumps({k: v for k, v in res.items() if k != "payload"}, sort_keys=True))
    if "raw" not in captured:
        return 1
    raw = captured["raw"]
    if raw["files_processed"] != C3A_TOTAL_FILES:
        runner.raise_if_machine_may_be_running()
        print(f"C3A_INCOMPLETE: {raw['files_processed']} of {C3A_TOTAL_FILES} files read, no exclusion is computed")
        return 1
    try:
        cert = analyze_dimuon_histogram_for_c3a(
            mass_edges_gev=raw["mass_edges_gev"],
            counts=raw["counts"],
            total_events_scanned=raw["total_events_scanned"],
            total_dimuon_pairs=raw["total_dimuon_pairs"],
            files_processed=raw["files_processed"],
            total_bytes_streamed=raw["total_bytes_streamed"],
        )
    except ValueError:
        runner.raise_if_machine_may_be_running()
        raise
    Path(args.out_cert).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_cert).write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "C3A_CERT:",
        json.dumps(
            {
                "files": cert["files_processed"],
                "events": cert["total_events_scanned"],
                "pairs": cert["total_dimuon_pairs"],
                "z_peak": cert["z_peak_85_97_gev_counts"],
                "lee": cert["gross_vitells_lee"],
                "u1_b_minus_l": cert["u1_b_minus_l_exclusions"],
                "u1_lmu_ltau": cert["u1_lmu_ltau_policy"]["scope_status"],
            },
            indent=2,
        ),
    )
    runner.raise_if_machine_may_be_running()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
