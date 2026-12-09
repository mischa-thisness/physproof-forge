"""Wave 1A Off-Kernel SDP-CROWN Rational Ball Dual-Witness Synthesizer (`CNL-20261208-15A8`).

Bit-for-bit Python integer mirror of:
  - `PhysProof.Targets.NeuralControl.SDPCrown.RatKernel` (`PP-0036`, `PP-0155`)

Pure Python >=3.10 standard library core (root `pyproject.toml` stays `dependencies = []`),
with optional lazy `torch` GPU/CPU vectorized lambda-sweep acceleration when `[gpu]` is
installed. Solves the globally concave 1D dual maximization over `λ > 0`:

    m*(λ) = -(λ² (ρ² - ||x̂||²) + ||φ(λ)||²) / (2 λ s²)

snaps `(lamNum / lamDen, marginNum / marginDen)` via continued-fraction rational
approximation (`fractions.Fraction.limit_denominator`) + exact integer arithmetic, verifies
`check_rat_ball_witness(w) == True`, constructs an automatic 1-LSB dual tamper negative
control (`check_rat_ball_witness(tampered) == False`), and emits a pure-`Init` Lean 4.36
`RatBallWitness` snippet ready for `SDPCrown/RatKernel.lean`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Bit-for-bit mirror of SDPCrown/RatKernel.lean
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RatBallWitness:
    """Exact mirror of `SDPCrown/RatKernel.lean::RatBallWitness`."""
    scale: int
    c: Tuple[int, ...]
    xhat: Tuple[int, ...]
    g: Tuple[int, ...]
    rho_sq_num: int
    lam_num: int
    lam_den: int
    margin_num: int
    margin_den: int

    @property
    def n(self) -> int:
        return len(self.c)


def int_phi(w: RatBallWitness, i: int) -> int:
    """Exact mirror of `SDPCrown/RatKernel.lean::intPhi`."""
    a = w.lam_den * (w.c[i] - w.g[i]) - w.lam_num * w.xhat[i]
    b = w.lam_den * w.g[i] + w.lam_num * w.xhat[i]
    return min(min(a, b), 0)


def check_rat_ball_witness(w: RatBallWitness) -> bool:
    """Exact mirror of `SDPCrown/RatKernel.lean::checkRatBallWitness`."""
    if not (len(w.c) == len(w.xhat) == len(w.g)):
        return False
    if w.scale <= 0 or w.lam_num <= 0 or w.lam_den <= 0 or w.margin_den <= 0:
        return False
    xhat_sq = sum(x * x for x in w.xhat)
    phi_sq = sum(int_phi(w, i) ** 2 for i in range(len(w.c)))
    lhs = w.margin_den * (w.lam_num * w.lam_num * (w.rho_sq_num - xhat_sq) + phi_sq)
    rhs = -2 * w.margin_num * w.lam_num * w.lam_den * (w.scale * w.scale)
    return lhs <= rhs


# Lean camelCase aliases
intPhi = int_phi
checkRatBallWitness = check_rat_ball_witness


# Exact fixtures from `SDPCrown/RatKernel.lean`
WITNESS_4NEURON_SDP = RatBallWitness(
    scale=2048,
    c=(-2048, -2048, -2048, -2048),
    xhat=(0, 0, 0, 0),
    g=(-1024, -1024, -1024, -1024),
    rho_sq_num=2048 * 2048,
    lam_num=1,
    lam_den=1,
    margin_num=-1,
    margin_den=1,
)

WITNESS_4NEURON_1LSB_TAMPER = replace(
    WITNESS_4NEURON_SDP,
    margin_num=-2047,
    margin_den=2048,
)


def verify_lean_kernel_parity() -> Dict[str, object]:
    """Verify exact bit-for-bit parity with `SDPCrown/RatKernel.lean` theorems."""
    sdp_ok = check_rat_ball_witness(WITNESS_4NEURON_SDP)
    tamper_rejected = not check_rat_ball_witness(WITNESS_4NEURON_1LSB_TAMPER)
    bad_lam_zero = not check_rat_ball_witness(replace(WITNESS_4NEURON_SDP, lam_num=0))
    bad_lam_neg = not check_rat_ball_witness(replace(WITNESS_4NEURON_SDP, lam_num=-1))
    bad_den_zero = not check_rat_ball_witness(replace(WITNESS_4NEURON_SDP, lam_den=0))
    bad_mden_zero = not check_rat_ball_witness(replace(WITNESS_4NEURON_SDP, margin_den=0))
    bad_scale_zero = not check_rat_ball_witness(replace(WITNESS_4NEURON_SDP, scale=0))

    return {
        "ok": all(
            [
                sdp_ok,
                tamper_rejected,
                bad_lam_zero,
                bad_lam_neg,
                bad_den_zero,
                bad_mden_zero,
                bad_scale_zero,
            ]
        ),
        "sdpCrown_4neuron_witness_ok": sdp_ok,
        "sdpCrown_1lsb_dual_tamper_rejected": tamper_rejected,
        "nonpositive_param_guards_ok": all(
            [bad_lam_zero, bad_lam_neg, bad_den_zero, bad_mden_zero, bad_scale_zero]
        ),
    }


# ---------------------------------------------------------------------------
# Exact rational dual evaluation & 1-LSB tamper construction
# ---------------------------------------------------------------------------

def exact_dual_margin_rational(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    lam_num: int,
    lam_den: int,
) -> Fraction:
    """Compute exact tightest certifiable rational margin `m*(lamNum / lamDen)`."""
    if scale <= 0 or lam_num <= 0 or lam_den <= 0:
        raise ValueError("scale, lam_num, and lam_den must be strictly positive")
    xhat_sq = sum(x * x for x in xhat)
    phi_sq = 0
    for ci, xi, gi in zip(c, xhat, g):
        a = lam_den * (ci - gi) - lam_num * xi
        b = lam_den * gi + lam_num * xi
        p = min(min(a, b), 0)
        phi_sq += p * p
    num_expr = lam_num * lam_num * (rho_sq_num - xhat_sq) + phi_sq
    den_expr = 2 * lam_num * lam_den * (scale * scale)
    return Fraction(-num_expr, den_expr)


def _dual_margin_float(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    xhat_sq: int,
    lam: float,
) -> float:
    if lam <= 0.0:
        return -float("inf")
    phi_sq = 0.0
    for ci, xi, gi in zip(c, xhat, g):
        a = (ci - gi) - lam * xi
        b = gi + lam * xi
        p = a if a < b else b
        if p < 0.0:
            phi_sq += p * p
    return -(lam * lam * (rho_sq_num - xhat_sq) + phi_sq) / (2.0 * lam * (scale * scale))


def make_1lsb_tamper(w: RatBallWitness) -> RatBallWitness:
    """Construct a 1-LSB tightened dual tamper negative control guaranteed to fail checks.

    Matches `RatKernel.lean::witness4Neuron1LsbTamper`: tightens the certified lower
    margin upward by `+1 / scale` when exact (or by `+1 / margin_den` when `margin_den`
    already exceeds `scale` or is floored to a coarser denominator).
    """
    exact_m = exact_dual_margin_rational(
        w.scale, w.c, w.xhat, w.g, w.rho_sq_num, w.lam_num, w.lam_den
    )
    cur_m = Fraction(w.margin_num, w.margin_den)

    # First try canonical 1 / scale tightening (mirrors -1 -> -2047/2048 for scale=2048)
    step_scale = Fraction(1, w.scale)
    if cur_m + step_scale > exact_m:
        tampered_m = cur_m + step_scale
        # Preserve canonical denominator `w.scale` when exact
        if tampered_m.denominator == w.scale or (w.scale % tampered_m.denominator == 0):
            mult = w.scale // tampered_m.denominator
            return replace(
                w,
                margin_num=tampered_m.numerator * mult,
                margin_den=w.scale,
            )
        return replace(w, margin_num=tampered_m.numerator, margin_den=tampered_m.denominator)

    # Otherwise tighten by 1 ULP on `w.margin_den` (guaranteed > exact_m for floored margins)
    ulp_step = Fraction(1, w.margin_den)
    if cur_m + ulp_step > exact_m:
        return replace(w, margin_num=w.margin_num + 1, margin_den=w.margin_den)

    # Fallback if caller supplied an already slack witness: tighten just 1/scale past exact_m
    exact_plus_lsb = exact_m + step_scale
    return replace(w, margin_num=exact_plus_lsb.numerator, margin_den=exact_plus_lsb.denominator)


# ---------------------------------------------------------------------------
# Convex 1D dual optimizer (optional lazy PyTorch GPU sweep + pure-stdlib golden section)
# ---------------------------------------------------------------------------

def _collect_positive_breakpoints(
    c: Sequence[int], xhat: Sequence[int], g: Sequence[int]
) -> List[Fraction]:
    pts: List[Fraction] = []
    for ci, xi, gi in zip(c, xhat, g):
        if xi == 0:
            continue
        for num, den in (
            (ci - gi, xi),
            (-gi, xi),
            (ci - 2 * gi, 2 * xi),
        ):
            if (num > 0 and den > 0) or (num < 0 and den < 0):
                pts.append(Fraction(num, den))
    return sorted(set(pts))


def _try_torch_log_sweep(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    xhat_sq: int,
    log_lo: float,
    log_hi: float,
    grid_points: int,
) -> Optional[Tuple[float, float, float, str]]:
    """Optional vectorized GPU/CPU log-grid bracket search via lazy PyTorch import."""
    try:
        import torch  # type: ignore
    except ImportError:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend_name = "torch-cuda" if device.type == "cuda" else "torch-cpu"
    dtype = torch.float64

    log_lams = torch.linspace(log_lo, log_hi, grid_points, dtype=dtype, device=device)
    lams = torch.exp(log_lams)  # [G]
    c_t = torch.tensor(c, dtype=dtype, device=device)  # [N]
    x_t = torch.tensor(xhat, dtype=dtype, device=device)  # [N]
    g_t = torch.tensor(g, dtype=dtype, device=device)  # [N]

    a = (c_t - g_t).unsqueeze(0) - lams.unsqueeze(1) * x_t.unsqueeze(0)
    b = g_t.unsqueeze(0) + lams.unsqueeze(1) * x_t.unsqueeze(0)
    phi = torch.clamp(torch.minimum(a, b), max=0.0)
    phi_sq = torch.sum(phi * phi, dim=1)
    margins = -(lams * lams * float(rho_sq_num - xhat_sq) + phi_sq) / (
        2.0 * lams * float(scale * scale)
    )
    best_idx = int(torch.argmax(margins).item())
    left_idx = max(0, best_idx - 2)
    right_idx = min(grid_points - 1, best_idx + 2)
    return (
        float(log_lams[left_idx].item()),
        float(log_lams[right_idx].item()),
        float(lams[best_idx].item()),
        backend_name,
    )


def _stdlib_log_sweep(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    xhat_sq: int,
    log_lo: float,
    log_hi: float,
    grid_points: int,
) -> Tuple[float, float, float]:
    best_idx = 0
    best_val = -float("inf")
    step = (log_hi - log_lo) / max(1, grid_points - 1)
    log_vals = [log_lo + k * step for k in range(grid_points)]
    for idx, lg in enumerate(log_vals):
        val = _dual_margin_float(scale, c, xhat, g, rho_sq_num, xhat_sq, math.exp(lg))
        if val > best_val:
            best_val = val
            best_idx = idx
    left_idx = max(0, best_idx - 2)
    right_idx = min(grid_points - 1, best_idx + 2)
    return log_vals[left_idx], log_vals[right_idx], math.exp(log_vals[best_idx])


def _golden_section_max_log_lambda(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    xhat_sq: int,
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 128,
) -> float:
    """Exact golden-section maximization of concave `m*(exp(u))` on `[a, b]`."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0  # ~0.3819660113

    h = b - a
    if h <= tol:
        return math.exp(0.5 * (a + b))

    c_pt = a + inv_phi2 * h
    d_pt = a + inv_phi * h
    fc = _dual_margin_float(scale, c, xhat, g, rho_sq_num, xhat_sq, math.exp(c_pt))
    fd = _dual_margin_float(scale, c, xhat, g, rho_sq_num, xhat_sq, math.exp(d_pt))

    for _ in range(max_iter):
        if h <= tol:
            break
        if fc > fd:
            b = d_pt
            d_pt = c_pt
            fd = fc
            h = inv_phi * h
            c_pt = a + inv_phi2 * h
            fc = _dual_margin_float(scale, c, xhat, g, rho_sq_num, xhat_sq, math.exp(c_pt))
        else:
            a = c_pt
            c_pt = d_pt
            fc = fd
            h = inv_phi * h
            d_pt = a + inv_phi * h
            fd = _dual_margin_float(scale, c, xhat, g, rho_sq_num, xhat_sq, math.exp(d_pt))

    return math.exp(0.5 * (a + b))


# ---------------------------------------------------------------------------
# Lean 4.36 RatBallWitness emitter
# ---------------------------------------------------------------------------

def _lean_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _lean_fin_vec(vals: Sequence[int]) -> str:
    if len(set(vals)) == 1:
        return f"fun _ => {_lean_int(vals[0])}"
    cases = " ".join(f"| {i} => {_lean_int(v)}" for i, v in enumerate(vals))
    return f"fun i => match i.val with {cases} | _ => 0"


def emit_lean_rat_ball_witness(
    name: str,
    witness: RatBallWitness,
    tampered: RatBallWitness,
) -> str:
    """Emit a pure-`Init` (zero Mathlib) Lean 4.36 `RatBallWitness` + 1-LSB tamper snippet."""
    n = witness.n
    tamper_name = f"{name}1LsbTamper"
    ok_thm = f"{name}_witness_ok"
    tamper_thm = f"{name}_1lsb_dual_tamper_rejected"

    lines = [
        "import PhysProof.Targets.NeuralControl.SDPCrown.RatKernel",
        "import PhysProof.Util.AssertPureKernel",
        "",
        "/-! Auto-synthesized Wave 1A SDP-CROWN Rational Ball Witness (`by decide`, zero Mathlib). -/",
        "",
        "namespace PhysProof.NeuralControl.SDPCrown",
        "",
        f"def {name} : RatBallWitness {n} where",
        f"  scale := {_lean_int(witness.scale)}",
        f"  c := {_lean_fin_vec(witness.c)}",
        f"  xhat := {_lean_fin_vec(witness.xhat)}",
        f"  g := {_lean_fin_vec(witness.g)}",
        f"  rhoSqNum := {_lean_int(witness.rho_sq_num)}",
        f"  lamNum := {_lean_int(witness.lam_num)}",
        f"  lamDen := {_lean_int(witness.lam_den)}",
        f"  marginNum := {_lean_int(witness.margin_num)}",
        f"  marginDen := {_lean_int(witness.margin_den)}",
        "",
        f"def {tamper_name} : RatBallWitness {n} :=",
        f"  {{ {name} with marginNum := {_lean_int(tampered.margin_num)}, marginDen := {_lean_int(tampered.margin_den)} }}",
        "",
        f"theorem {ok_thm} :",
        f"    checkRatBallWitness {name} = true := by",
        "  decide",
        "",
        f"theorem {tamper_thm} :",
        f"    checkRatBallWitness {tamper_name} = false := by",
        "  decide",
        "",
        f"assert_pure_kernel {ok_thm}",
        f"assert_pure_kernel {tamper_thm}",
        "",
        "end PhysProof.NeuralControl.SDPCrown",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Top-level synthesizer API
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SdpCrownSynthesisResult:
    witness: RatBallWitness
    tampered_witness: RatBallWitness
    exact_margin: Fraction
    certified_margin: Fraction
    continuous_opt_lambda: float
    continuous_opt_margin: float
    snapping_gap: float
    witness_verified: bool
    tamper_1lsb_rejected: bool
    backend: str
    elapsed_ms: float
    lean_snippet: str


def synthesize_rat_ball_witness(
    scale: int,
    c: Sequence[int],
    xhat: Sequence[int],
    g: Sequence[int],
    rho_sq_num: int,
    *,
    max_lam_den: int = 4096,
    max_margin_den: Optional[int] = None,
    backend: str = "auto",
    grid_points: int = 2048,
    tol: float = 1e-12,
    lean_name: str = "synthRatBallWitness",
) -> SdpCrownSynthesisResult:
    """Solve convex 1D SDP-CROWN dual optimization and emit verified `RatBallWitness`."""
    t0 = time.perf_counter()

    c_t = tuple(int(v) for v in c)
    x_t = tuple(int(v) for v in xhat)
    g_t = tuple(int(v) for v in g)
    if not c_t or not (len(c_t) == len(x_t) == len(g_t)):
        raise ValueError("c, xhat, and g must be non-empty sequences of equal length")
    if scale <= 0:
        raise ValueError(f"scale must be strictly positive, got {scale}")
    if rho_sq_num <= 0:
        raise ValueError(f"rho_sq_num must be strictly positive, got {rho_sq_num}")
    if max_lam_den <= 0:
        raise ValueError(f"max_lam_den must be strictly positive, got {max_lam_den}")

    xhat_sq = sum(x * x for x in x_t)
    breakpoints = _collect_positive_breakpoints(c_t, x_t, g_t)

    # Dynamic log-lambda search window covering breakpoints & natural scale
    phi0_sq = sum(min(min(ci - gi, gi), 0) ** 2 for ci, gi in zip(c_t, g_t))
    nat_scale = math.sqrt(max(1.0, float(phi0_sq)) / max(1.0, float(rho_sq_num)))
    bp_floats = [float(bp) for bp in breakpoints if bp > 0]
    anchor_min = min([nat_scale, 1e-3] + bp_floats)
    anchor_max = max([nat_scale, 1e3] + bp_floats)
    log_lo = math.log(max(1e-8, anchor_min * 1e-3))
    log_hi = math.log(min(1e8, anchor_max * 1e3))

    used_backend = "stdlib-cpu"
    if backend in ("auto", "torch"):
        torch_bracket = _try_torch_log_sweep(
            scale, c_t, x_t, g_t, rho_sq_num, xhat_sq, log_lo, log_hi, grid_points
        )
        if torch_bracket is not None:
            b_lo, b_hi, _, used_backend = torch_bracket
        else:
            b_lo, b_hi, _ = _stdlib_log_sweep(
                scale, c_t, x_t, g_t, rho_sq_num, xhat_sq, log_lo, log_hi, grid_points
            )
    else:
        b_lo, b_hi, _ = _stdlib_log_sweep(
            scale, c_t, x_t, g_t, rho_sq_num, xhat_sq, log_lo, log_hi, grid_points
        )

    lam_star = _golden_section_max_log_lambda(
        scale, c_t, x_t, g_t, rho_sq_num, xhat_sq, b_lo, b_hi, tol=tol
    )
    cont_margin = _dual_margin_float(scale, c_t, x_t, g_t, rho_sq_num, xhat_sq, lam_star)

    # Candidate exact rational multipliers: continued-fraction convergents + exact breakpoints
    cand_fracs: List[Fraction] = []
    for den_cap in (1, 4, 16, 64, 256, max_lam_den):
        cap = min(den_cap, max_lam_den)
        f_cand = Fraction(lam_star).limit_denominator(cap)
        if f_cand > 0:
            cand_fracs.append(f_cand)
    for bp in breakpoints:
        if 0 < bp.denominator <= max_lam_den:
            cand_fracs.append(bp)
        else:
            f_bp = Fraction(float(bp)).limit_denominator(max_lam_den)
            if f_bp > 0:
                cand_fracs.append(f_bp)
    if not cand_fracs:
        cand_fracs.append(Fraction(1, max_lam_den))

    # Pick exact rational λ achieving the highest exact certified margin (tie-break: simpler denominator)
    best_lam = cand_fracs[0]
    best_exact_margin = exact_dual_margin_rational(
        scale, c_t, x_t, g_t, rho_sq_num, best_lam.numerator, best_lam.denominator
    )
    seen = {best_lam}
    for f_cand in cand_fracs[1:]:
        if f_cand in seen or f_cand <= 0:
            continue
        seen.add(f_cand)
        m_exact = exact_dual_margin_rational(
            scale, c_t, x_t, g_t, rho_sq_num, f_cand.numerator, f_cand.denominator
        )
        if m_exact > best_exact_margin or (
            m_exact == best_exact_margin and f_cand.denominator < best_lam.denominator
        ):
            best_lam = f_cand
            best_exact_margin = m_exact

    # Snap certified margin to exact integer fraction <= best_exact_margin
    if max_margin_den is None:
        cert_margin = best_exact_margin
        margin_num, margin_den = cert_margin.numerator, cert_margin.denominator
    else:
        if max_margin_den <= 0:
            raise ValueError(f"max_margin_den must be strictly positive, got {max_margin_den}")
        floored_num = math.floor(best_exact_margin * max_margin_den)
        cert_margin = Fraction(floored_num, max_margin_den)
        margin_num, margin_den = cert_margin.numerator, cert_margin.denominator

    witness = RatBallWitness(
        scale=scale,
        c=c_t,
        xhat=x_t,
        g=g_t,
        rho_sq_num=rho_sq_num,
        lam_num=best_lam.numerator,
        lam_den=best_lam.denominator,
        margin_num=margin_num,
        margin_den=margin_den,
    )
    tampered = make_1lsb_tamper(witness)

    witness_ok = check_rat_ball_witness(witness)
    tamper_rejected = not check_rat_ball_witness(tampered)
    if not witness_ok:
        raise RuntimeError("Synthesized RatBallWitness failed exact kernel verification!")
    if not tamper_rejected:
        raise RuntimeError("1-LSB tampered RatBallWitness unexpectedly passed kernel check!")

    lean_snippet = emit_lean_rat_ball_witness(lean_name, witness, tampered)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return SdpCrownSynthesisResult(
        witness=witness,
        tampered_witness=tampered,
        exact_margin=best_exact_margin,
        certified_margin=cert_margin,
        continuous_opt_lambda=lam_star,
        continuous_opt_margin=cont_margin,
        snapping_gap=max(0.0, cont_margin - float(cert_margin)),
        witness_verified=witness_ok,
        tamper_1lsb_rejected=tamper_rejected,
        backend=used_backend,
        elapsed_ms=elapsed_ms,
        lean_snippet=lean_snippet,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave 1A SDP-CROWN Rational Ball Dual-Witness Synthesizer & Lean Parity Verifier"
    )
    parser.add_argument("--backend", choices=("auto", "stdlib", "torch"), default="auto")
    parser.add_argument("--emit-lean", action="store_true", help="Print generated Lean 4.36 snippet")
    args = parser.parse_args(argv)

    parity = verify_lean_kernel_parity()

    # 1. Exact recovery on the 4-neuron RatKernel benchmark
    res_4n = synthesize_rat_ball_witness(
        scale=2048,
        c=(-2048, -2048, -2048, -2048),
        xhat=(0, 0, 0, 0),
        g=(-1024, -1024, -1024, -1024),
        rho_sq_num=2048 * 2048,
        backend=args.backend,
        lean_name="synth4NeuronSdp",
    )

    # 2. Asymmetric non-centered 8-neuron instance with shifted xhat
    res_8n = synthesize_rat_ball_witness(
        scale=2048,
        c=(-3072, -2048, -1536, -2560, -1024, -3584, -2048, -1792),
        xhat=(512, -256, 768, -512, 384, -640, 128, -384),
        g=(-1024, -1280, -768, -1536, -512, -1792, -1024, -896),
        rho_sq_num=3 * 2048 * 2048,
        max_lam_den=4096,
        max_margin_den=2048,
        backend=args.backend,
        lean_name="synth8NeuronAsymSdp",
    )

    summary = {
        "schema": "physproof-forge-sdp-crown-synth/v1",
        "lean_parity": parity,
        "benchmark_4neuron": {
            "backend": res_4n.backend,
            "elapsed_ms": round(res_4n.elapsed_ms, 3),
            "lam": f"{res_4n.witness.lam_num}/{res_4n.witness.lam_den}",
            "margin": f"{res_4n.witness.margin_num}/{res_4n.witness.margin_den}",
            "tampered_margin": f"{res_4n.tampered_witness.margin_num}/{res_4n.tampered_witness.margin_den}",
            "matches_lean_fixture_exact": res_4n.witness == WITNESS_4NEURON_SDP,
            "witness_verified": res_4n.witness_verified,
            "tamper_1lsb_rejected": res_4n.tamper_1lsb_rejected,
        },
        "benchmark_8neuron_asymmetric": {
            "backend": res_8n.backend,
            "elapsed_ms": round(res_8n.elapsed_ms, 3),
            "lam": f"{res_8n.witness.lam_num}/{res_8n.witness.lam_den}",
            "margin": f"{res_8n.witness.margin_num}/{res_8n.witness.margin_den}",
            "margin_float": round(float(res_8n.certified_margin), 6),
            "snapping_gap": res_8n.snapping_gap,
            "tampered_margin": f"{res_8n.tampered_witness.margin_num}/{res_8n.tampered_witness.margin_den}",
            "witness_verified": res_8n.witness_verified,
            "tamper_1lsb_rejected": res_8n.tamper_1lsb_rejected,
        },
    }
    print(json.dumps(summary, indent=2))
    if args.emit_lean:
        print("\n--- LEAN 4.36 WITNESS SNIPPET (8-NEURON) ---\n")
        print(res_8n.lean_snippet)

    ok = bool(
        parity["ok"]
        and res_4n.witness_verified
        and res_4n.tamper_1lsb_rejected
        and res_8n.witness_verified
        and res_8n.tamper_1lsb_rejected
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
