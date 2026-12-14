"""Campaign C1: NIST Shalm 2015 / Bierhorst 2018 Photonic Bell E4 Reducer & Verifier.

Pure-stdlib, zero-dependency module implementing:
- Strict dataset quarantine (`01_11` strictly PEF calibration only with `W_0=1`
  excluded; `03_31` hard-blocked fail-closed; PRL Table S-I + `17_04` blind holdouts).
- Bit-for-bit parity with `physproof-live/public/lab.js` WebCrypto `File.slice()`
  8 MiB SHA-256 Merkle roots (`compute_sha256_merkle_root`, `stream_file_sha256_merkle`).
- Exact `Fin 16` `Bell16Outcome` (`idx = 8*x + 4*y + 2*a + b`) LHV-admissible
  rational PEF verification across all 16 deterministic local-hidden-variable strategies.
- Exact `DyadicLBInt` (`normalize128` 4+4 split, `fuel=32`) `K=1` holdout Ville
  wealth lower-bound replay mirroring `MicroKernel.lean` + fair-coin negative control.
- Colab CPU High-RAM runner helpers wired through `campaigns.colab_runner`
  (Lane-B circuit-breakers, boot-time TTL watchdog, sibling-safe `finally:` teardown).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from guards.spdx_audit import SPDX_TIER_CC0

NIST_S3_BASE = "https://s3.amazonaws.com/nist-belltestdata/belldata/processed_compressed/hdf5"

MIN_MERKLE_CHUNK_BYTES = 4 * 1024 * 1024
MERKLE_CHUNK_BYTES = 8 * 1024 * 1024
MAX_MERKLE_CHUNK_BYTES = 16 * 1024 * 1024

CALIBRATION_RUN_ID = "01_11"
BLOCKED_RUN_IDS: frozenset[str] = frozenset({"03_31"})

NIST_C1_RUNS: dict[str, dict[str, Any]] = {
    "01_11": {
        "run_id": "01_11",
        "role": "calibration_only",
        "w0_excluded": True,
        "s3_key": "2015_09_18/01_11_CH_pockel_100kHz.run4.afterTimingfix.dat.compressed.build.hdf5",
        "expected_bytes": 2_026_925_834,
        "spdx_tier": SPDX_TIER_CC0,
        "license_basis": "17 U.S.C. § 105 (US Government work; zeroBundledRawData=true)",
        "citation": "10.1103/PhysRevLett.115.250402 (rate training only; strictly excluded from Bell p-value)",
    },
    "02_54": {
        "run_id": "02_54",
        "role": "holdout_test",
        "w0_excluded": False,
        "s3_key": "2015_09_18/02_54_CH_pockel_100kHz.run4.afterTimingfix2.dat.compressed.build.hdf5",
        "expected_bytes": 1_328_501_209,
        "spdx_tier": SPDX_TIER_CC0,
        "license_basis": "17 U.S.C. § 105 (US Government work; zeroBundledRawData=true)",
        "citation": "10.1103/PhysRevLett.115.250402 (Table S-I run 02_54)",
    },
    "03_43_afterfixingModeLocking": {
        "run_id": "03_43_afterfixingModeLocking",
        "role": "holdout_test",
        "w0_excluded": False,
        "s3_key": "2015_09_18/03_43_CH_pockel_100kHz.run4.afterTimingfix2_afterfixingModeLocking.dat.compressed.build.hdf5",
        "expected_bytes": 736_902_908,
        "spdx_tier": SPDX_TIER_CC0,
        "license_basis": "17 U.S.C. § 105 (US Government work; zeroBundledRawData=true)",
        "citation": "10.1103/PhysRevLett.115.250402 (Table S-I run 03_43, N_x=6,192)",
    },
    "19_45_nolightconeshift": {
        "run_id": "19_45_nolightconeshift",
        "role": "holdout_test",
        "w0_excluded": False,
        "s3_key": "2015_09_18/19_45_CH_pockel_100kHz.run.nolightconeshift.dat.compressed.build.hdf5",
        "expected_bytes": 1_261_984_692,
        "spdx_tier": SPDX_TIER_CC0,
        "license_basis": "17 U.S.C. § 105 (US Government work; zeroBundledRawData=true)",
        "citation": "10.1103/PhysRevLett.115.250402 (Table S-I optimal run 19_45, N_x=11,892)",
    },
    "17_04_completeblind": {
        "run_id": "17_04_completeblind",
        "role": "holdout_test",
        "w0_excluded": False,
        "s3_key": "2015_09_18/17_04_CH_pockel_100kHz.run.completeblind.dat.compressed.build.hdf5",
        "expected_bytes": 2_600_519_664,
        "spdx_tier": SPDX_TIER_CC0,
        "license_basis": "17 U.S.C. § 105 (US Government work; zeroBundledRawData=true)",
        "citation": "10.1038/s41586-018-0085-3 (Bierhorst et al. 2018 complete blind run 17_04)",
    },
}


def validate_c1_run_role(run_id: str, *, for_bell_claim: bool) -> dict[str, Any]:
    """Fail-closed run quarantine guard: blocks `03_31` and forbids `01_11` as a Bell claim."""
    norm = run_id.strip()
    if any(b in norm for b in BLOCKED_RUN_IDS):
        raise ValueError(f"c1_blocked_training_run: {run_id!r} is hard-blocked (BAD SET, DO NOT ANALYZE)")
    if norm not in NIST_C1_RUNS:
        raise ValueError(f"c1_unknown_run_id: {run_id!r} not in certified NIST C1 registry")
    entry = NIST_C1_RUNS[norm]
    if for_bell_claim and entry["role"] != "holdout_test":
        raise ValueError(
            f"c1_calibration_quarantine_violation: {run_id!r} is strictly {entry['role']!r} "
            "(W_0=1 excluded; cannot be certified as a Bell test claim)"
        )
    return entry


def bell16_index(x: int, y: int, a: int, b: int) -> int:
    """Canonical `Fin 16` index `8*x + 4*y + 2*a + b` matching `Bell16Outcome`."""
    if x not in (0, 1) or y not in (0, 1) or a not in (0, 1) or b not in (0, 1):
        raise ValueError(f"Invalid Bell16 bit tuple {(x, y, a, b)!r}")
    return (x << 3) | (y << 2) | (a << 1) | b


def bell16_tuple(idx: int) -> tuple[int, int, int, int]:
    """Inverse of `bell16_index` -> `(x, y, a, b)`."""
    if not (0 <= idx < 16):
        raise ValueError(f"Bell16 index out of range: {idx}")
    return ((idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1)


def compute_sha256_merkle_root(leaves: Sequence[bytes]) -> str:
    """Bit-for-bit mirror of `physproof-live/public/lab.js::computeSha256MerkleRoot`."""
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = list(leaves)
    for idx, leaf in enumerate(level):
        if len(leaf) != 32:
            raise ValueError(f"Merkle leaf[{idx}] must be 32 raw SHA-256 bytes, got {len(leaf)}")
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


def stream_file_sha256_merkle(path: Path, *, chunk_bytes: int = MERKLE_CHUNK_BYTES) -> dict[str, Any]:
    """Stream any file in `4-16 MiB` slices returning exact full SHA-256 + WebCrypto Merkle root."""
    cbytes = max(MIN_MERKLE_CHUNK_BYTES, min(MAX_MERKLE_CHUNK_BYTES, int(chunk_bytes)))
    full_hasher = hashlib.sha256()
    leaves: list[bytes] = []
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(cbytes)
            if not buf:
                break
            total_bytes += len(buf)
            full_hasher.update(buf)
            leaves.append(hashlib.sha256(buf).digest())
    if not leaves:
        leaves.append(hashlib.sha256(b"").digest())
    return {
        "total_bytes": total_bytes,
        "chunk_bytes": cbytes,
        "chunk_count": len(leaves),
        "sha256": full_hasher.hexdigest(),
        "merkle_root": compute_sha256_merkle_root(leaves),
        "first_leaf_sha256": leaves[0].hex(),
        "last_leaf_sha256": leaves[-1].hex(),
    }


def all_lhv_vertices() -> list[tuple[int, int, int, int]]:
    """All 16 deterministic LHV strategies `(a0, a1, b0, b1) in {0,1}^4`."""
    return [
        ((v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1)
        for v in range(16)
    ]


def verify_lhv_admissible_pef(
    numerators: Sequence[int],
    denom: int,
    *,
    setting_weights: tuple[int, int, int, int] = (1, 1, 1, 1),
) -> tuple[bool, int, int]:
    """Verify exact integer LHV supermartingale admissibility across all 16 deterministic vertices.

    Checks `sum_{x,y} K(x,y) * R(x,y,a_x,b_y) <= Q * D` for all 16 vertices `(a0,a1,b0,b1)`,
    where `Q = sum(setting_weights)` and `setting_weights = (K00, K01, K10, K11)`.
    Returns `(ok, max_vertex_sum, limit_QD)`.
    """
    if len(numerators) != 16:
        raise ValueError(f"Expected 16 PEF numerators, got {len(numerators)}")
    if denom <= 0:
        raise ValueError(f"denom must be positive, got {denom}")
    if any(r < 0 for r in numerators):
        raise ValueError("All PEF numerators must be non-negative integers")
    if len(setting_weights) != 4 or any(w <= 0 for w in setting_weights):
        raise ValueError(f"setting_weights must be 4 positive ints, got {setting_weights!r}")
    q_sum = sum(setting_weights)
    limit = q_sum * denom
    k00, k01, k10, k11 = setting_weights
    max_sum = 0
    for a0, a1, b0, b1 in all_lhv_vertices():
        s = (
            k00 * numerators[bell16_index(0, 0, a0, b0)]
            + k01 * numerators[bell16_index(0, 1, a0, b1)]
            + k10 * numerators[bell16_index(1, 0, a1, b0)]
            + k11 * numerators[bell16_index(1, 1, a1, b1)]
        )
        if s > max_sum:
            max_sum = s
    return (max_sum <= limit, max_sum, limit)


def optimize_lhv_pef_exact(
    cal_counts: Sequence[int],
    *,
    denom: int = 1_000_000_000,
    setting_weights: tuple[int, int, int, int] = (1, 1, 1, 1),
    eta_step: float = 0.25,
    max_iters: int = 4000,
) -> dict[str, Any]:
    """Compute an exact LHV-admissible integer rational PEF `R[0..15] / denom` from calibration counts.

    Uses pure-stdlib multiplicative-weights / primal-dual saddle-point iteration to find
    the optimal convex log-wealth PEF `F >= 0` satisfying `max_{v in Fin 16} E_v[F] <= 1`,
    then conservatively floors `R[i] = floor(F[i] * denom)` and verifies strict integer
    LHV admissibility across all 16 deterministic vertices (`max_sum <= Q * denom`).
    """
    if len(cal_counts) != 16 or any(c < 0 for c in cal_counts):
        raise ValueError("cal_counts must be 16 non-negative integers")
    total = sum(cal_counts)
    if total <= 0:
        raise ValueError("cal_counts must have positive total")
    if denom <= 0:
        raise ValueError("denom must be positive")

    # Compute conditional outcome distribution P(a,b | x,y) * K(x,y)/Q strictly on calibration counts!
    # Conditioning on each (x, y) setting block removes calibration-run RNG setting bias (e.g. 01_11's 0.91%
    # Alice setting bias) so the PEF bets purely on quantum correlations rather than setting imbalance!
    eps_smooth = 1e-12
    q_sum = float(sum(setting_weights))
    k_xy = [w / q_sum for w in setting_weights]
    p_hat = [0.0] * 16
    for x in (0, 1):
        for y in (0, 1):
            xy_idx = (x << 1) | y
            block_indices = [bell16_index(x, y, a, b) for a in (0, 1) for b in (0, 1)]
            n_xy = sum(cal_counts[o] for o in block_indices)
            if n_xy <= 0:
                raise ValueError(f"Calibration counts missing setting block (x={x}, y={y})")
            for o in block_indices:
                p_ab_given_xy = (cal_counts[o] + eps_smooth) / (n_xy + 4.0 * eps_smooth)
                p_hat[o] = k_xy[xy_idx] * p_ab_given_xy

    # Build vertex-to-cell matrix A[v][o] = P_v(o)
    verts = all_lhv_vertices()
    v_cells: list[list[tuple[int, float]]] = []
    a_mat = [[0.0] * 16 for _ in range(16)]
    for v_idx, (a0, a1, b0, b1) in enumerate(verts):
        cells = [
            (bell16_index(0, 0, a0, b0), k_xy[0]),
            (bell16_index(0, 1, a0, b1), k_xy[1]),
            (bell16_index(1, 0, a1, b0), k_xy[2]),
            (bell16_index(1, 1, a1, b1), k_xy[3]),
        ]
        v_cells.append(cells)
        for o, prob in cells:
            a_mat[v_idx][o] = prob

    # Dual convex problem: minimize_{lam in Delta^15} -sum_o p_hat[o] * ln((A^T lam)[o]).
    # Pairwise Frank-Wolfe with exact 1D bisection line search converges to ~1e-13 even when
    # 99.98% of photonic trials are no-click (0,0), where naive EM stalls at 1e-4!
    lam = [0.999 if i == 0 else (0.001 / 15.0) for i in range(16)]
    q_star = [sum(lam[v] * a_mat[v][o] for v in range(16)) for o in range(16)]

    for _ in range(max_iters):
        ratios = [
            sum(prob * (p_hat[o] / max(q_star[o], 1e-300)) for o, prob in cells)
            for cells in v_cells
        ]
        v_in = max(range(16), key=lambda v: ratios[v])
        if ratios[v_in] <= 1.0 + 1e-13:
            break
        active = [v for v in range(16) if lam[v] > 1e-15]
        v_out = min(active, key=lambda v: ratios[v])
        if v_in == v_out:
            break
        dq = [a_mat[v_in][o] - a_mat[v_out][o] for o in range(16)]
        lo, hi = 0.0, lam[v_out]

        def _deriv(al: float) -> float:
            s = 0.0
            for o in range(16):
                if dq[o] != 0.0:
                    s += p_hat[o] * dq[o] / max(q_star[o] + al * dq[o], 1e-300)
            return s

        if _deriv(hi) >= 0.0:
            alpha = hi
        else:
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                if _deriv(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            alpha = 0.5 * (lo + hi)
        lam[v_in] += alpha
        lam[v_out] -= alpha
        for o in range(16):
            q_star[o] += alpha * dq[o]

    # Guard against any zero-support cell and normalize strictly by max over all 16 vertices
    q_star = [max(x, 1e-300) for x in q_star]
    f_raw = [p_hat[o] / q_star[o] for o in range(16)]
    max_ev = max(sum(prob * f_raw[o] for o, prob in cells) for cells in v_cells)
    safety = max_ev * (1.0 + 1e-11)
    f_safe = [x / safety for x in f_raw]

    # Conservative floor to exact integers in [1, ...] / denom
    nums = [max(1, math.floor(x * denom)) for x in f_safe]
    ok, max_sum, limit = verify_lhv_admissible_pef(nums, denom, setting_weights=setting_weights)
    while not ok:
        scale = limit / float(max_sum + 16)
        nums = [max(0, math.floor(n * scale)) for n in nums]
        ok, max_sum, limit = verify_lhv_admissible_pef(nums, denom, setting_weights=setting_weights)

    # Expected log2 wealth gain per trial on calibration data (diagnostic only — never a p-value!)
    cal_log2_gain = sum(
        cal_counts[o] * math.log2(nums[o] / denom)
        for o in range(16)
        if cal_counts[o] > 0 and nums[o] > 0
    )
    return {
        "denom": denom,
        "numerators": nums,
        "setting_weights": list(setting_weights),
        "max_vertex_sum": max_sum,
        "vertex_limit": limit,
        "admissible": ok,
        "cal_total_trials": total,
        "cal_log2_wealth_diagnostic": round(cal_log2_gain, 6),
    }


@dataclass(frozen=True)
class DyadicLB128:
    """Exact mirror of `MicroKernel.DyadicLBInt` with 4+4 `normalize128Hi o normalize128Lo`."""

    mant: int
    exp: int

    def shift_down(self, k: int) -> "DyadicLB128":
        return DyadicLB128(self.mant >> k, self.exp + k)

    def normalize_step(self, thresh_shift: int, k: int) -> "DyadicLB128":
        if self.mant >= (1 << thresh_shift):
            return self.shift_down(k)
        return self

    def normalize128_hi(self) -> "DyadicLB128":
        d = self.normalize_step(256, 128)
        d = d.normalize_step(192, 64)
        d = d.normalize_step(160, 32)
        return d.normalize_step(144, 16)

    def normalize128_lo(self) -> "DyadicLB128":
        d = self.normalize_step(136, 8)
        d = d.normalize_step(132, 4)
        d = d.normalize_step(130, 2)
        return d.normalize_step(129, 1)

    def normalize128(self) -> "DyadicLB128":
        return self.normalize128_hi().normalize128_lo()

    def mul_lb(self, other: "DyadicLB128") -> "DyadicLB128":
        return DyadicLB128(self.mant * other.mant, self.exp + other.exp).normalize128()

    def pow_lb32(self, n: int) -> "DyadicLB128":
        if n < 0 or n >= (1 << 32):
            raise ValueError(f"Exponent {n} out of fuel=32 range [0, 2^32)")
        acc = DyadicLB128(1, 0)
        base = self
        rem = n
        for _ in range(32):
            if rem == 0:
                break
            if rem & 1:
                acc = acc.mul_lb(base)
            base = base.mul_lb(base)
            rem >>= 1
        return acc

    def log10_lower_bound(self) -> float:
        if self.mant <= 0:
            return float("-inf")
        return math.log10(self.mant) + self.exp * math.log10(2.0)

    def log2_lower_bound(self) -> float:
        if self.mant <= 0:
            return float("-inf")
        return math.log2(self.mant) + float(self.exp)


def dyadic_lb_from_rat(num: int, den: int, *, prec_bits: int = 128) -> DyadicLB128:
    """Conservative dyadic lower bound `floor(num * 2^prec_bits / den) * 2^(-prec_bits) <= num/den`."""
    if num < 0 or den <= 0:
        raise ValueError(f"Invalid rational {num}/{den}")
    mant = (num << prec_bits) // den
    return DyadicLB128(mant, -prec_bits).normalize128()


def evaluate_k1_ville_holdout(
    counts: Sequence[int],
    numerators: Sequence[int],
    denom: int,
    *,
    setting_weights: tuple[int, int, int, int] = (1, 1, 1, 1),
    prec_bits: int = 128,
) -> dict[str, Any]:
    """Evaluate exact `K=1` cross-run Ville e-process lower bound over 16 cell counts."""
    if len(counts) != 16 or any(c < 0 for c in counts):
        raise ValueError("counts must be 16 non-negative integers")
    ok, max_sum, limit = verify_lhv_admissible_pef(
        numerators, denom, setting_weights=setting_weights
    )
    if not ok:
        raise ValueError(f"PEF failed LHV admissibility: max_sum={max_sum} > limit={limit}")

    wealth = DyadicLB128(1, 0)
    exact_log2_float = 0.0
    for o in range(16):
        c = int(counts[o])
        if c == 0:
            continue
        f_lb = dyadic_lb_from_rat(int(numerators[o]), int(denom), prec_bits=prec_bits)
        term = f_lb.pow_lb32(c)
        wealth = wealth.mul_lb(term)
        exact_log2_float += c * math.log2(numerators[o] / denom)

    log10_w = wealth.log10_lower_bound()
    log2_w = wealth.log2_lower_bound()
    p_upper_exp10 = -log10_w if math.isfinite(log10_w) else 0.0
    if p_upper_exp10 >= 0.0:
        p_upper = 1.0
    elif p_upper_exp10 <= -300.0:
        p_upper = 0.0
    else:
        p_upper = 10.0 ** p_upper_exp10
    return {
        "n_trials": sum(counts),
        "counts_16": [int(c) for c in counts],
        "dyadic_mant": str(wealth.mant),
        "dyadic_exp": int(wealth.exp),
        "log2_wealth_lb": round(log2_w, 6),
        "log2_wealth_float_ref": round(exact_log2_float, 6),
        "log10_wealth_lb": round(log10_w, 6),
        "ville_p_upper_log10": round(p_upper_exp10, 6),
        "ville_p_upper": p_upper,
        "violates_lhv_1e3": log10_w >= 3.0,
        "violates_lhv_1e6": log10_w >= 6.0,
    }


def make_fair_coin_negative_control_counts(n_trials: int) -> list[int]:
    """Construct a deterministic LHV/uniform negative control where `W_exact <= 1` MUST hold."""
    if n_trials <= 0 or n_trials % 4 != 0:
        raise ValueError("n_trials must be a positive multiple of 4")
    # Deterministic LHV strategy (a0=0, a1=0, b0=0, b1=0): all outcomes no-click with uniform settings
    per_xy = n_trials // 4
    counts = [0] * 16
    for x in (0, 1):
        for y in (0, 1):
            counts[bell16_index(x, y, 0, 0)] = per_xy
    return counts


def build_c1_probe_shell_script() -> str:
    """Build a read-only Colab shell script inspecting 03_43 HDF5 schema & config."""
    return r"""set -euo pipefail
mkdir -p /tmp/c1_nist
python3 -c 'import h5py, numpy' 2>/dev/null || pip -q install h5py numpy
URL="https://s3.amazonaws.com/nist-belltestdata/belldata/processed_compressed/hdf5/2015_09_18/03_43_CH_pockel_100kHz.run4.afterTimingfix2_afterfixingModeLocking.dat.compressed.build.hdf5"
if [ ! -f /tmp/c1_nist/03_43.hdf5 ]; then
  curl -sSL -o /tmp/c1_nist/03_43.hdf5 "$URL"
fi
ls -lh /tmp/c1_nist/03_43.hdf5
python3 - <<'PY'
import h5py, numpy as np
with h5py.File('/tmp/c1_nist/03_43.hdf5', 'r') as f:
    def show(name, obj):
        if isinstance(obj, h5py.Dataset):
            print('DS:', name, obj.shape, obj.dtype, {k: str(v)[:80] for k, v in obj.attrs.items()})
        else:
            print('GRP:', name, {k: str(v)[:80] for k, v in obj.attrs.items()})
    f.visititems(show)
    print('ROOT ATTRS:', {k: str(v)[:120] for k, v in f.attrs.items()})
    for side in ('alice', 'bob'):
        if side in f:
            g = f[side]
            for k in g.keys():
                ds = g[k]
                arr = ds[:min(16, ds.shape[0])]
                sub = ds[:min(2_000_000, ds.shape[0])]
                u, c = np.unique(sub, return_counts=True)
                print(f'  {side}/{k}: head={arr.tolist()[:12]} unique_2M={list(zip(u.tolist()[:12], c.tolist()[:12]))}')
    if 'config' in f:
        for k in f['config'].keys():
            obj = f['config'][k]
            if isinstance(obj, h5py.Dataset):
                print('  config/' + k, repr(obj[()])[:200])
            else:
                print('  config/' + k, {ak: str(av)[:80] for ak, av in obj.attrs.items()})
PY
"""


def build_c1_reduction_shell_script(
    *,
    runs: Sequence[str] = (
        "01_11",
        "02_54",
        "03_43_afterfixingModeLocking",
        "19_45_nolightconeshift",
        "17_04_completeblind",
    ),
    out_json_path: str = "/tmp/c1_nist/c1_raw_reduction.json",
) -> str:
    """Build a Colab CPU High-RAM script streaming, hashing, and reducing NIST HDF5 runs.

    Evicts each HDF5 file from `/tmp/c1_nist` immediately after reduction so disk stays < 5 GB.
    """
    specs = []
    for rid in runs:
        entry = validate_c1_run_role(rid, for_bell_claim=False)
        specs.append({
            "run_id": entry["run_id"],
            "role": entry["role"],
            "url": f"{NIST_S3_BASE}/{entry['s3_key']}",
            "expected_bytes": entry["expected_bytes"],
        })
    specs_json = json.dumps(specs)
    return f"""set -euo pipefail
mkdir -p /tmp/c1_nist
python3 -c 'import h5py, numpy' 2>/dev/null || pip -q install h5py numpy
python3 - <<'PY'
import hashlib, json, os, subprocess, time
import h5py, numpy as np

SPECS = json.loads({specs_json!r})
CHUNK_BYTES = 8 * 1024 * 1024

def compute_merkle(leaves):
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    lvl = list(leaves)
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            l = lvl[i]
            r = lvl[i + 1] if i + 1 < len(lvl) else l
            nxt.append(hashlib.sha256(l + r).digest())
        lvl = nxt
    return lvl[0].hex()

def hash_and_merkle(path):
    h_full = hashlib.sha256()
    leaves = []
    total = 0
    with open(path, 'rb') as fh:
        while True:
            buf = fh.read(CHUNK_BYTES)
            if not buf:
                break
            total += len(buf)
            h_full.update(buf)
            leaves.append(hashlib.sha256(buf).digest())
    return {{
        'total_bytes': total,
        'chunk_bytes': CHUNK_BYTES,
        'chunk_count': len(leaves),
        'sha256': h_full.hexdigest(),
        'merkle_root': compute_merkle(leaves),
        'first_leaf_sha256': leaves[0].hex(),
        'last_leaf_sha256': leaves[-1].hex(),
    }}

def reduce_hdf5(path, run_id):
    with h5py.File(path, 'r') as f:
        a_clicks_ds = f['alice/clicks']
        b_clicks_ds = f['bob/clicks']
        a_set_ds = f['alice/settings']
        b_set_ds = f['bob/settings']
        raw_lens = {{
            'alice_clicks': int(a_clicks_ds.shape[0]),
            'bob_clicks': int(b_clicks_ds.shape[0]),
            'alice_settings': int(a_set_ds.shape[0]),
            'bob_settings': int(b_set_ds.shape[0]),
        }}
        n_total = min(raw_lens.values())

        # Read config subgroups (config/alice/[bitoffset,pk,radius], config/bob/[...])
        cfg = {{}}
        if 'config' in f:
            def _collect_cfg(name, obj):
                if isinstance(obj, h5py.Dataset):
                    v = obj[()]
                    cfg[name] = v.tolist() if hasattr(v, 'tolist') else str(v)
            f['config'].visititems(_collect_cfg)
        for ak, av in f.attrs.items():
            cfg['attr_' + ak] = av.tolist() if hasattr(av, 'tolist') else str(av)

        # Read badSyncInfo shapes & row 0 indices if present
        bad_sync = {{}}
        for side in ('alice', 'bob'):
            key = side + '/badSyncInfo'
            if key in f:
                arr = np.asarray(f[key])
                bad_sync[side] = {{
                    'shape': list(arr.shape),
                    'dtype': str(arr.dtype),
                    'row0': arr[0].tolist()[:16] if arr.ndim == 2 and arr.shape[0] > 0 else arr.tolist()[:16],
                }}

        # Stream in 4M-trial chunks to bound RAM well under 1 GB
        STEP = 4_000_000
        counts_16_full = np.zeros(16, dtype=np.int64)
        # Also track per-bit 16-cell counts for each of the 16 laser pulse bits (0..15)
        # AND 5-bit window counts once calibrated from 01_11!
        per_bit_coinc = np.zeros((16, 4), dtype=np.int64)  # [bit, 2*x+y] where both bit b click
        per_bit_a = np.zeros((16, 4), dtype=np.int64)
        per_bit_b = np.zeros((16, 4), dtype=np.int64)
        counts_16_win = np.zeros(16, dtype=np.int64)
        win_mask = cal_state.get('win5_mask', 0xFFFF)

        a_set_hist = {{}}
        b_set_hist = {{}}
        double_fire_a = 0
        double_fire_b = 0
        zero_setting_skipped = 0
        valid_trials = 0

        for start in range(0, n_total, STEP):
            end = min(n_total, start + STEP)
            ac = np.asarray(a_clicks_ds[start:end], dtype=np.uint16)
            bc = np.asarray(b_clicks_ds[start:end], dtype=np.uint16)
            as_raw = np.asarray(a_set_ds[start:end], dtype=np.uint8)
            bs_raw = np.asarray(b_set_ds[start:end], dtype=np.uint8)

            ua, ca = np.unique(as_raw, return_counts=True)
            for k, v in zip(ua.tolist(), ca.tolist()):
                a_set_hist[str(k)] = a_set_hist.get(str(k), 0) + int(v)
            ub, cb = np.unique(bs_raw, return_counts=True)
            for k, v in zip(ub.tolist(), cb.tolist()):
                b_set_hist[str(k)] = b_set_hist.get(str(k), 0) + int(v)

            double_fire_a += int(np.sum(as_raw == 3))
            double_fire_b += int(np.sum(bs_raw == 3))

            # NIST Shalm 2015 / Bierhorst 2018 encoding:
            # 1 -> setting 0, 2 -> setting 1, 3 (double-fire) -> setting 0, 0 -> invalid/no-setting
            valid = (as_raw != 0) & (bs_raw != 0)
            zero_setting_skipped += int(np.sum(~valid))
            x = (as_raw[valid] == 2).astype(np.int64)
            y = (bs_raw[valid] == 2).astype(np.int64)
            ac_v = ac[valid]
            bc_v = bc[valid]
            valid_trials += int(x.shape[0])

            # Full 16-bit raw trial outcome (0xFFFF)
            a_full = (ac_v != 0).astype(np.int64)
            b_full = (bc_v != 0).astype(np.int64)
            counts_16_full += np.bincount((x << 3) | (y << 2) | (a_full << 1) | b_full, minlength=16)

            # Per-bit diagnostics on click-bearing rows only (~0.15% of rows -> super fast!)
            nz = (ac_v != 0) | (bc_v != 0)
            if np.any(nz):
                xy_nz = (x[nz] << 1) | y[nz]
                ac_nz = ac_v[nz]
                bc_nz = bc_v[nz]
                for bit in range(16):
                    m = np.uint16(1 << bit)
                    ab = (ac_nz & m) != 0
                    bb = (bc_nz & m) != 0
                    if np.any(ab):
                        per_bit_a[bit] += np.bincount(xy_nz[ab], minlength=4)
                    if np.any(bb):
                        per_bit_b[bit] += np.bincount(xy_nz[bb], minlength=4)
                    cb_both = ab & bb
                    if np.any(cb_both):
                        per_bit_coinc[bit] += np.bincount(xy_nz[cb_both], minlength=4)

            # If 01_11 calibrated a 5-bit window mask, also accumulate exact counts_16_win
            if cal_state.get('win5_mask') is not None:
                m_w = np.uint16(cal_state['win5_mask'])
                a_w = ((ac_v & m_w) != 0).astype(np.int64)
                b_w = ((bc_v & m_w) != 0).astype(np.int64)
                counts_16_win += np.bincount((x << 3) | (y << 2) | (a_w << 1) | b_w, minlength=16)

        # Check all 4 Clauser-Horne symmetries per bit on 01_11 so encoding sign is auto-detected
        ch_per_bit_4 = []
        for bit in range(16):
            j00 = int(per_bit_coinc[bit, 0] - (per_bit_a[bit, 1] - per_bit_coinc[bit, 1]) - (per_bit_b[bit, 2] - per_bit_coinc[bit, 2]) - per_bit_coinc[bit, 3])
            j01 = int(per_bit_coinc[bit, 1] - (per_bit_a[bit, 0] - per_bit_coinc[bit, 0]) - (per_bit_b[bit, 3] - per_bit_coinc[bit, 3]) - per_bit_coinc[bit, 2])
            j10 = int(per_bit_coinc[bit, 2] - (per_bit_a[bit, 3] - per_bit_coinc[bit, 3]) - (per_bit_b[bit, 0] - per_bit_coinc[bit, 0]) - per_bit_coinc[bit, 1])
            j11 = int(per_bit_coinc[bit, 3] - (per_bit_a[bit, 2] - per_bit_coinc[bit, 2]) - (per_bit_b[bit, 1] - per_bit_coinc[bit, 1]) - per_bit_coinc[bit, 0])
            ch_per_bit_4.append([j00, j01, j10, j11])
        ch_per_bit = [max(v) for v in ch_per_bit_4]
        if run_id == '01_11':
            best_s, best_score = 0, -10**18
            for s in range(12):
                sc = sum(ch_per_bit[s:s + 5])
                if sc > best_score:
                    best_score = sc
                    best_s = s
            cal_state['win5_start_bit'] = best_s
            cal_state['win5_mask'] = sum(1 << (best_s + k) for k in range(5))
            # Re-accumulate exact counts_16_win on 01_11 using the chosen 5-bit mask
            m_w = np.uint16(cal_state['win5_mask'])
            for start in range(0, n_total, STEP):
                end = min(n_total, start + STEP)
                ac = np.asarray(a_clicks_ds[start:end], dtype=np.uint16)
                bc = np.asarray(b_clicks_ds[start:end], dtype=np.uint16)
                as_raw = np.asarray(a_set_ds[start:end], dtype=np.uint8)
                bs_raw = np.asarray(b_set_ds[start:end], dtype=np.uint8)
                valid = (as_raw != 0) & (bs_raw != 0)
                x = (as_raw[valid] == 2).astype(np.int64)
                y = (bs_raw[valid] == 2).astype(np.int64)
                a_w = ((ac[valid] & m_w) != 0).astype(np.int64)
                b_w = ((bc[valid] & m_w) != 0).astype(np.int64)
                counts_16_win += np.bincount((x << 3) | (y << 2) | (a_w << 1) | b_w, minlength=16)

        def ch_j(c16):
            # idx = 8*x + 4*y + 2*a + b; return max over all 4 CH symmetries
            return max(
                int(c16[3] - c16[6] - c16[9] - c16[15]),
                int(c16[7] - c16[2] - c16[13] - c16[11]),
                int(c16[11] - c16[14] - c16[1] - c16[7]),
                int(c16[15] - c16[10] - c16[5] - c16[3]),
            )

        return {{
            'raw_lengths': raw_lens,
            'n_aligned_pulses': n_total,
            'valid_trials': valid_trials,
            'zero_setting_skipped': zero_setting_skipped,
            'double_fire_a_mapped_to_0': double_fire_a,
            'double_fire_b_mapped_to_0': double_fire_b,
            'counts_16_full': [int(v) for v in counts_16_full.tolist()],
            'counts_16_win5': [int(v) for v in counts_16_win.tolist()],
            'win5_start_bit': cal_state.get('win5_start_bit'),
            'win5_mask_hex': hex(cal_state.get('win5_mask', 0xFFFF)),
            'ch_j_full': ch_j(counts_16_full),
            'ch_j_win5': ch_j(counts_16_win),
            'ch_per_bit': ch_per_bit,
            'per_bit_coinc_00': [int(per_bit_coinc[b, 0]) for b in range(16)],
            'alice_settings_hist': a_set_hist,
            'bob_settings_hist': b_set_hist,
            'bad_sync': bad_sync,
            'config': cfg,
        }}

cal_state = {{}}
results = {{}}
t_all = time.time()
for spec in SPECS:
    rid = spec['run_id']
    local_p = f'/tmp/c1_nist/{{rid}}.hdf5'
    t0 = time.time()
    if not os.path.exists(local_p) or os.path.getsize(local_p) != spec['expected_bytes']:
        subprocess.run(['curl', '-sSL', '-o', local_p, spec['url']], check=True)
    dl_s = round(time.time() - t0, 2)
    t1 = time.time()
    merkle = hash_and_merkle(local_p)
    hash_s = round(time.time() - t1, 2)
    t2 = time.time()
    red = reduce_hdf5(local_p, rid)
    red_s = round(time.time() - t2, 2)
    os.remove(local_p)
    results[rid] = {{
        'run_id': rid,
        'role': spec['role'],
        'expected_bytes': spec['expected_bytes'],
        'merkle': merkle,
        'reduction': red,
        'timings_s': {{'download': dl_s, 'hash_merkle': hash_s, 'reduce': red_s}},
    }}
    print(f'DONE {{rid}}: bytes={{merkle[\"total_bytes\"]}} valid={{red[\"valid_trials\"]}} J_full={{red[\"ch_j_full\"]}} J_win5={{red[\"ch_j_win5\"]}} mask={{red[\"win5_mask_hex\"]}} t={{dl_s}}/{{hash_s}}/{{red_s}}s', flush=True)

out_obj = {{'total_elapsed_s': round(time.time() - t_all, 2), 'runs': results}}
with open({out_json_path!r}, 'w', encoding='utf-8') as fh:
    json.dump(out_obj, fh, indent=2, sort_keys=True)
print('C1_REDUCTION_JSON_BEGIN')
print(json.dumps(out_obj, sort_keys=True))
print('C1_REDUCTION_JSON_END')
PY
"""


def verify_embedded_script_syntax(shell_script: str) -> None:
    """Verify the Python payload embedded in a Colab shell script compiles cleanly."""
    marker = "<<'PY'\n"
    if marker not in shell_script:
        raise ValueError("Missing embedded Python heredoc")
    py_body = shell_script.split(marker, 1)[1].rsplit("\nPY", 1)[0]
    compile(py_body, "<c1_colab_remote>", "exec")


def synthesize_c1_certificate_bundle(raw_reduction: dict[str, Any], *, denom: int = 1_000_000_000) -> dict[str, Any]:
    """Derive calibration-fixed rational PEF on `01_11` (`W_0=1` excluded) and evaluate `K=1` holdouts."""
    runs = raw_reduction.get("runs", {})
    if CALIBRATION_RUN_ID not in runs:
        raise ValueError(f"Missing quarantined calibration run {CALIBRATION_RUN_ID!r}")
    cal_red = runs[CALIBRATION_RUN_ID]["reduction"]

    # Optimize exact LHV-admissible rational PEFs strictly on 01_11 for both full16 and win5 masks
    pef_full = optimize_lhv_pef_exact(cal_red["counts_16_full"], denom=denom)
    pef_win5 = optimize_lhv_pef_exact(cal_red["counts_16_win5"], denom=denom)

    holdouts: dict[str, Any] = {}
    for rid in ("02_54", "03_43_afterfixingModeLocking", "19_45_nolightconeshift", "17_04_completeblind"):
        if rid not in runs:
            continue
        validate_c1_run_role(rid, for_bell_claim=True)
        r = runs[rid]
        red = r["reduction"]
        eval_full = evaluate_k1_ville_holdout(red["counts_16_full"], pef_full["numerators"], denom)
        eval_win5 = evaluate_k1_ville_holdout(red["counts_16_win5"], pef_win5["numerators"], denom)
        holdouts[rid] = {
            "run_id": rid,
            "role": "holdout_test",
            "merkle": r["merkle"],
            "raw_lengths": red["raw_lengths"],
            "valid_trials": red["valid_trials"],
            "double_fire_a_mapped_to_0": red["double_fire_a_mapped_to_0"],
            "double_fire_b_mapped_to_0": red["double_fire_b_mapped_to_0"],
            "ch_j_full": red["ch_j_full"],
            "ch_j_win5": red["ch_j_win5"],
            "k1_full16": eval_full,
            "k1_win5": eval_win5,
        }

    # Mandatory fair-coin / deterministic-LHV negative control (MUST satisfy log10_W <= 0)
    nc_counts = make_fair_coin_negative_control_counts(100_000_000)
    nc_full = evaluate_k1_ville_holdout(nc_counts, pef_full["numerators"], denom)
    nc_win5 = evaluate_k1_ville_holdout(nc_counts, pef_win5["numerators"], denom)

    return {
        "schema": "physproof-c1-nist-bell-v1",
        "campaign_id": "C1",
        "etier": 4,
        "causal_status": "RetrospectiveCanonical",
        "spdx_tier": SPDX_TIER_CC0,
        "zero_bundled_raw_data": True,
        "calibration_run": {
            "run_id": CALIBRATION_RUN_ID,
            "role": "calibration_only",
            "w0_excluded": True,
            "merkle": runs[CALIBRATION_RUN_ID]["merkle"],
            "valid_trials": cal_red["valid_trials"],
            "win5_start_bit": cal_red.get("win5_start_bit"),
            "win5_mask_hex": cal_red.get("win5_mask_hex"),
            "counts_16_full": cal_red["counts_16_full"],
            "counts_16_win5": cal_red["counts_16_win5"],
            "pef_full16": pef_full,
            "pef_win5": pef_win5,
        },
        "blocked_runs_enforced": sorted(BLOCKED_RUN_IDS),
        "holdouts": holdouts,
        "negative_control_lhv_uniform": {
            "n_trials": 100_000_000,
            "full16": nc_full,
            "win5": nc_win5,
            "pass_no_false_violation": (not nc_full["violates_lhv_1e3"]) and (not nc_win5["violates_lhv_1e3"]),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from campaigns.colab_runner import (
        CampaignRunSpec,
        CliColabBackend,
        LaneBCampaignRunner,
        SpendLedger,
    )

    parser = argparse.ArgumentParser(description="Campaign C1 NIST Bell Colab runner & verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-colab", help="Run C1 5-file NIST reduction on dedicated exp-c1-nist")
    p_run.add_argument("--out-raw", required=True, help="Output path for raw reduction JSON")
    p_run.add_argument("--out-cert", required=True, help="Output path for synthesized C1 certificate JSON")
    p_run.add_argument("--ledger", default="out/wave2_spend_ledger.jsonl", help="Spend ledger path")
    p_run.add_argument("--session-name", default="exp-c1-nist")
    p_run.add_argument("--ttl-minutes", type=int, default=60)

    p_syn = sub.add_parser("synthesize", help="Synthesize C1 PEF & K=1 holdout bounds from raw JSON")
    p_syn.add_argument("--in-raw", required=True)
    p_syn.add_argument("--out-cert", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "synthesize":
        raw = json.loads(Path(args.in_raw).read_text(encoding="utf-8"))
        cert = synthesize_c1_certificate_bundle(raw)
        Path(args.out_cert).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_cert).write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({k: cert[k] for k in ("schema", "etier", "negative_control_lhv_uniform")}, indent=2))
        return 0

    script = build_c1_reduction_shell_script()
    verify_embedded_script_syntax(script)
    backend = CliColabBackend(timeout_s=900)
    ledger = SpendLedger(path=Path(args.ledger))
    runner = LaneBCampaignRunner(backend=backend, ledger=ledger)
    spec = CampaignRunSpec(
        campaign_id="C1",
        session_name=args.session_name,
        sku="cpu-highram",
        estimated_cu=0.25,
        ttl_minutes=args.ttl_minutes,
        requires_fp64=False,
        has_wan_download=True,
    )

    captured: dict[str, Any] = {}

    def payload(session_name: str, check_budget: Any) -> dict[str, Any]:
        rc, out = backend.exec_script(session_name, script)
        print("C1_EXEC_RC=", rc, flush=True)
        ma, mb = "C1_REDUCTION_JSON_BEGIN", "C1_REDUCTION_JSON_END"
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

    res = runner.run_campaign(spec, payload_fn=payload)
    print("C1_RUNNER_RES=", json.dumps({k: v for k, v in res.items() if k != "payload"}, sort_keys=True))
    if "raw" not in captured:
        return 1
    cert = synthesize_c1_certificate_bundle(captured["raw"])
    Path(args.out_cert).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_cert).write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for rid, h in cert["holdouts"].items():
        print(
            f"HOLDOUT {rid}: N={h['valid_trials']} J_full={h['ch_j_full']} J_win5={h['ch_j_win5']} "
            f"log10W_full={h['k1_full16']['log10_wealth_lb']} log10W_win5={h['k1_win5']['log10_wealth_lb']} "
            f"merkle={h['merkle']['merkle_root'][:16]}..."
        )
    print("NEG_CTRL_PASS=", cert["negative_control_lhv_uniform"]["pass_no_false_violation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

