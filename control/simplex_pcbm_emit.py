"""Zero-dependency stdlib Q4.11 Simplex Dual-Controller `.pcbm` v1 + `PCA1` Emitter & Gate.

Matches:
  - `PhysProof.Foundations.NeuralControl.SimplexEnvelope0` (Q20 Picard-Taylor tube & Simplex gate)
  - `PhysProofSoC.Q411MacTile` (`SOC-015` exact Int64 split-K associativity & `Q4.11` saturation)
  - `PhysProofOS.Q411PcbmCompiler0` (straight-line branchless RV64IM lowering)
  - `physproof-system/metal/tcb/vm-pcbm-auth` (`PCA1` dual-key Wegman-Carter F_{P61} MAC + optional Ed25519)

Strictly enforces the epistemic separation between:
  1. Execution provenance (`TOPLOC` 258-byte commitment: proves `y = f_W(x)` ONLY, NEVER `Safe(y)`), and
  2. Safety / Proof-Carrying Code (`PCA1` + Stage-0 VCG + ModelPlex Simplex fallback: proves `Safe(y)`).

Zero external dependencies (`dependencies = []`, `G0-SPDX` compliant, `kernel_authority == 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import struct
from typing import Any, Callable, Sequence

# --- Constants matching physproof-system/metal/tcb/vm-pcbm-auth/src/lib.rs ---
P61: int = (1 << 61) - 1
PCA1_MAGIC: bytes = b"PCA1"
PCA1_VERSION_1: int = 1
PCA1_BASE_LEN: int = 32
PCA1_ED25519_EXT_LEN: int = 96
PCA1_DUAL_LEN: int = PCA1_BASE_LEN + PCA1_ED25519_EXT_LEN
AUTH_FLAG_WC_P61: int = 1 << 0
AUTH_FLAG_ED25519: int = 1 << 1
AUTH_FLAGS_KNOWN: int = AUTH_FLAG_WC_P61 | AUTH_FLAG_ED25519

ENGINE_ATTEST_PUBKEY: bytes = bytes.fromhex(
    "cb554d2ca0ddd3336c6149e243d0e0ffa1a07cc1c3d6668060f90871b3ec4313"
)

# --- Constants matching SimplexEnvelope0.lean & Q411MacTile.lean ---
Q411_SHIFT: int = 11
Q411_SCALE: int = 1 << Q411_SHIFT
Q411_MIN: int = -32768
Q411_MAX: int = 32767

Q20_SCALE: int = 1 << 20
ZOH_STEP_DEN: int = 16
ZOH_STEP_SQ_DEN: int = 256

TOPLOC_VERSION_1: int = 1
TOPLOC_TOP_K: int = 128
TOPLOC_COMMIT_BYTES: int = 2 + TOPLOC_TOP_K * 2  # 258 bytes exact


class SimplexPcbmError(ValueError):
    """Fail-closed validation error for Simplex `.pcbm` / `PCA1` / `TOPLOC` bundles."""


@dataclass(frozen=True)
class WcP61Key:
    """Dual-key Wegman-Carter MAC key over F_{2^61 - 1} matching `vm_pcbm_auth::WcP61Key`."""

    key_id: int
    k1_a: int
    k2_a: int
    k1_b: int
    k2_b: int

    def is_valid(self) -> bool:
        return (
            0 <= self.key_id < (1 << 64)
            and 0 < self.k1_a < P61
            and 0 <= self.k2_a < P61
            and 0 < self.k1_b < P61
            and 0 <= self.k2_b < P61
        )


@dataclass(frozen=True)
class OdeTubeSpec:
    """Exact Q20 Picard-Taylor ODE remainder tube parameters (`SimplexEnvelope0.OdeTubeParams0`)."""

    lip_bound: int
    field_bound: int
    grad_v_bound: int
    hess_v_bound: int
    rho_decay: int
    v_max: int


QUADROTOR_6D_ODE_SPEC = OdeTubeSpec(
    lip_bound=2097152,
    field_bound=1048576,
    grad_v_bound=1048576,
    hess_v_bound=2097152,
    rho_decay=32768,
    v_max=1048576,
)

ACROBOT_4D_ODE_SPEC = OdeTubeSpec(
    lip_bound=1572864,
    field_bound=1048576,
    grad_v_bound=1048576,
    hess_v_bound=1572864,
    rho_decay=32768,
    v_max=1048576,
)


def ceil_div_nat(num: int, den: int) -> int:
    if den <= 0:
        raise SimplexPcbmError(f"Non-positive denominator in ceil_div_nat: {den}")
    if num < 0:
        raise SimplexPcbmError(f"Negative numerator in ceil_div_nat: {num}")
    return (num + den - 1) // den


def eps_ode_margin(spec: OdeTubeSpec) -> int:
    """Compute exact Q20 Picard-Taylor inter-sample margin matching `SimplexEnvelope0.epsOdeMargin`."""
    r_pic = ceil_div_nat(spec.lip_bound * spec.field_bound, 2 * ZOH_STEP_SQ_DEN * Q20_SCALE)
    lin_term = ceil_div_nat(spec.grad_v_bound * r_pic, Q20_SCALE)
    quad_term = ceil_div_nat(
        spec.hess_v_bound * spec.field_bound * spec.field_bound,
        2 * ZOH_STEP_SQ_DEN * Q20_SCALE * Q20_SCALE,
    )
    return lin_term + quad_term


def sat_q411(x: int) -> int:
    """Exact signed 16-bit Q4.11 saturation (`Q411MacTile.satQ411`)."""
    if x < Q411_MIN:
        return Q411_MIN
    if x > Q411_MAX:
        return Q411_MAX
    return x


def q411_relu(x: int) -> int:
    """Exact Q4.11 ReLU activation (`max(0, x)`)."""
    return x if x > 0 else 0


def q411_mac_exact(ws: Sequence[int], xs: Sequence[int], *, split_k: int = 1) -> int:
    """Exact Int64 split-K MAC accumulator (`SOC-015` `Q411MacTile`): zero split-K drift."""
    if len(ws) != len(xs):
        raise SimplexPcbmError(f"MAC length mismatch: {len(ws)} != {len(xs)}")
    if split_k not in (1, 2, 4, 8):
        raise SimplexPcbmError(f"Unsupported split_k={split_k}")
    buckets = [0] * split_k
    for idx, (w, x) in enumerate(zip(ws, xs)):
        if not (Q411_MIN <= w <= Q411_MAX and Q411_MIN <= x <= Q411_MAX):
            raise SimplexPcbmError(f"Q4.11 operand out of int16 range at idx={idx}")
        buckets[idx % split_k] += int(w) * int(x)
    acc = sum(buckets)
    return sat_q411(acc >> Q411_SHIFT)


# --- Exact F_{2^61 - 1} Wegman-Carter MAC matching metal/tcb/vm-pcbm-auth/src/lib.rs ---
def p61_cond_sub(x: int) -> int:
    return x - P61 if x >= P61 else x


def p61_mul(a: int, b: int) -> int:
    prod = a * b
    lo = prod & ((1 << 64) - 1)
    hi = prod >> 64
    s = (lo & P61) + ((hi << 3) | (lo >> 61))
    return p61_cond_sub((s & P61) + (s >> 61))


def p61_add(a: int, b: int) -> int:
    return p61_cond_sub(a + b)


def _horner_feed(acc: int, k1: int, data: bytes) -> int:
    i = 0
    n = len(data)
    while i < n:
        limb = 0
        end = min(7, n - i)
        for j in range(end):
            limb |= data[i + j] << (j * 8)
        acc = p61_add(p61_mul(acc, k1), limb)
        i += 7
    return acc


def wc_poly_mac61_two(k1: int, k2: int, first: bytes, second: bytes) -> int:
    acc = _horner_feed(_horner_feed(0, k1, first), k1, second)
    len_limb = (len(first) ^ (len(second) << 32)) & P61
    return p61_add(p61_mul(p61_add(p61_mul(acc, k1), len_limb), k1), k2)


def build_pca1_trailer(pcbm: bytes, flags: int, key: WcP61Key) -> bytes:
    if not key.is_valid():
        raise SimplexPcbmError("Invalid Wegman-Carter P61 key")
    meta = struct.pack("<4sHHQ", PCA1_MAGIC, PCA1_VERSION_1, flags, key.key_id)
    tag_a = wc_poly_mac61_two(key.k1_a, key.k2_a, pcbm, meta)
    tag_b = wc_poly_mac61_two(key.k1_b, key.k2_b, pcbm, meta)
    return meta + struct.pack("<QQ", tag_a, tag_b)


def encode_pca1_envelope(
    pcbm: bytes,
    key: WcP61Key,
    *,
    ed25519_pubkey: bytes | None = None,
    ed25519_sig: bytes | None = None,
) -> bytes:
    """Wrap raw `.pcbm` v1 bytes in a `PCA1` Wegman-Carter F_{P61} (+ optional Ed25519) envelope."""
    if (ed25519_pubkey is None) != (ed25519_sig is None):
        raise SimplexPcbmError("ed25519_pubkey and ed25519_sig must be provided together")
    if ed25519_pubkey is not None:
        if len(ed25519_pubkey) != 32 or len(ed25519_sig or b"") != 64:
            raise SimplexPcbmError("Ed25519 pubkey must be 32 B and signature must be 64 B")
        trailer = build_pca1_trailer(pcbm, AUTH_FLAG_WC_P61 | AUTH_FLAG_ED25519, key)
        return pcbm + trailer + ed25519_pubkey + (ed25519_sig or b"")
    trailer = build_pca1_trailer(pcbm, AUTH_FLAG_WC_P61, key)
    return pcbm + trailer


def verify_pca1_envelope(
    envelope: bytes,
    key: WcP61Key,
    *,
    require_ed25519: bool = False,
    expected_pubkey: bytes = ENGINE_ATTEST_PUBKEY,
    ed25519_verify: Callable[[bytes, bytes, bytes], bool] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier matching `vm_pcbm_auth::verify_authenticated_pcbm`."""
    from control.polytope_crown_6d import PCBM_HEADER_SIZE

    if not key.is_valid():
        raise SimplexPcbmError("Invalid Wegman-Carter P61 key")
    if len(envelope) < PCBM_HEADER_SIZE + PCA1_BASE_LEN:
        raise SimplexPcbmError("Truncated PCA1 envelope")

    text_size, proof_size = struct.unpack_from("<II", envelope, 16)
    pcbm_len = PCBM_HEADER_SIZE + text_size + proof_size
    if len(envelope) < pcbm_len + PCA1_BASE_LEN:
        raise SimplexPcbmError("Truncated PCA1 trailer after .pcbm payload")

    raw_pcbm = envelope[:pcbm_len]
    trailer = envelope[pcbm_len:]
    if trailer[:4] != PCA1_MAGIC:
        raise SimplexPcbmError("Invalid PCA1 magic")

    version, flags, key_id, wc_tag_a, wc_tag_b = struct.unpack_from("<HHQQQ", trailer, 4)
    if version != PCA1_VERSION_1:
        raise SimplexPcbmError(f"Unsupported PCA1 version: {version}")
    if (flags & ~AUTH_FLAGS_KNOWN) != 0 or (flags & AUTH_FLAG_WC_P61) == 0:
        raise SimplexPcbmError(f"Invalid PCA1 auth flags: 0x{flags:04x}")

    has_ed = (flags & AUTH_FLAG_ED25519) != 0
    expected_len = PCA1_DUAL_LEN if has_ed else PCA1_BASE_LEN
    if len(trailer) != expected_len:
        raise SimplexPcbmError(f"PCA1 trailer length mismatch: expected {expected_len}, got {len(trailer)}")
    if key_id != key.key_id:
        raise SimplexPcbmError(f"PCA1 key_id mismatch: expected {key.key_id}, got {key_id}")
    if wc_tag_a >= P61 or wc_tag_b >= P61:
        raise SimplexPcbmError("Non-canonical Wegman-Carter F_{P61} MAC tag (>= P61)")

    calc_a = wc_poly_mac61_two(key.k1_a, key.k2_a, raw_pcbm, trailer[:16])
    calc_b = wc_poly_mac61_two(key.k1_b, key.k2_b, raw_pcbm, trailer[:16])
    ok_a = hmac.compare_digest(struct.pack("<Q", wc_tag_a), struct.pack("<Q", calc_a))
    ok_b = hmac.compare_digest(struct.pack("<Q", wc_tag_b), struct.pack("<Q", calc_b))
    if not (ok_a and ok_b):
        raise SimplexPcbmError("Wegman-Carter F_{P61} MAC verification failed")

    ed_verified = False
    if has_ed:
        pk = trailer[32:64]
        sig = trailer[64:128]
        if not hmac.compare_digest(pk, expected_pubkey):
            raise SimplexPcbmError("Ed25519 pubkey does not match pinned ENGINE_ATTEST_PUBKEY")
        if ed25519_verify is None:
            raise SimplexPcbmError("Ed25519 verifier callback missing for dual-authenticated PCA1")
        if not ed25519_verify(pk, raw_pcbm, sig):
            raise SimplexPcbmError("Ed25519 signature verification failed")
        ed_verified = True
    elif require_ed25519:
        raise SimplexPcbmError("Ed25519 wrapper required by policy")

    return {
        "ok": True,
        "raw_pcbm": raw_pcbm,
        "version": version,
        "flags": flags,
        "key_id": key_id,
        "wc_tag_a": wc_tag_a,
        "wc_tag_b": wc_tag_b,
        "ed25519_verified": ed_verified,
    }


# --- TOPLOC 258-Byte Execution Provenance Commitment (Strictly Separate from PCC Safety!) ---
def compute_toploc_commitment(activations: Sequence[int], *, top_k: int = TOPLOC_TOP_K) -> bytes:
    """Compute a deterministic 258-byte TOPLOC-compatible top-k activation commitment.

    Encodes `version (1B) || top_k (1B) || 128 x int16_le` (exact 258 bytes) from the
    highest-magnitude activation lanes (zero-padded if `len(activations) < top_k`) folded
    deterministically via exact signed integer modular arithmetic (zero float nondeterminism).
    """
    if top_k != TOPLOC_TOP_K:
        raise SimplexPcbmError(f"TOPLOC commitment requires exact top_k={TOPLOC_TOP_K}, got {top_k}")
    if not activations:
        raise SimplexPcbmError("Cannot compute TOPLOC commitment on empty activation vector")

    ranked = sorted(
        ((abs(int(v)), idx, sat_q411(int(v))) for idx, v in enumerate(activations)),
        key=lambda t: (-t[0], t[1]),
    )
    lanes = [0] * top_k
    for i in range(min(top_k, len(ranked))):
        lanes[i] = ranked[i][2]
    # Fold remaining lanes (if any) + length domain separator into exact polynomial checksum slots
    digest = hashlib.sha256(
        struct.pack("<I", len(activations))
        + b"".join(struct.pack("<h", sat_q411(int(v))) for v in activations)
    ).digest()
    for i in range(min(16, top_k)):
        lane_mix = struct.unpack_from("<h", digest, i * 2)[0]
        if i >= len(ranked):
            lanes[i] = lane_mix
        else:
            lanes[i] = sat_q411(((lanes[i] ^ lane_mix) + 32768) % 65536 - 32768)
    body = b"".join(struct.pack("<h", v) for v in lanes)
    return struct.pack("<BB", TOPLOC_VERSION_1, top_k) + body


def verify_toploc_commitment(activations: Sequence[int], commitment: bytes) -> dict[str, Any]:
    """Verify a 258-byte TOPLOC commitment (`y = f_W(x)` execution provenance ONLY; never `Safe(y)`)."""
    if len(commitment) != TOPLOC_COMMIT_BYTES:
        return {
            "ok": False,
            "error": f"Expected {TOPLOC_COMMIT_BYTES}-byte TOPLOC commitment, got {len(commitment)}",
            "proves": "execution_provenance_only",
            "proves_safety": False,
        }
    if commitment[0] != TOPLOC_VERSION_1 or commitment[1] != TOPLOC_TOP_K:
        return {
            "ok": False,
            "error": "Invalid TOPLOC commitment header",
            "proves": "execution_provenance_only",
            "proves_safety": False,
        }
    expected = compute_toploc_commitment(activations)
    matched = hmac.compare_digest(commitment, expected)
    return {
        "ok": matched,
        "error": None if matched else "TOPLOC activation commitment mismatch",
        "commitment_bytes": len(commitment),
        "proves": "execution_provenance_only",
        "proves_safety": False,
    }


# --- Dual-Controller Q4.11 Neural + Certified Fallback Simplex Reference & RV64IM Lowering ---
@dataclass(frozen=True)
class SimplexDualControllerSpec:
    """Untrusted 1-hidden-layer Q4.11 ReLU neural policy paired with a certified linear fallback."""

    name: str
    in_dim: int
    w1: tuple[tuple[int, ...], ...]  # hidden_dim x in_dim (Q4.11 int16)
    b1: tuple[int, ...]              # hidden_dim (Q4.11 int16)
    w2: tuple[int, ...]              # hidden_dim (Q4.11 int16)
    b2: int                          # scalar output bias (Q4.11 int16)
    fb_gain: tuple[int, ...]         # in_dim (Q4.11 int16) certified fallback gain
    fb_bias: int                     # scalar fallback bias (Q4.11 int16)
    ode_spec: OdeTubeSpec
    lyap_u_coeff_q411: int           # signed Q4.11 slope mapping control u -> linear deltaV_u
    lyap_drift_q20: int              # worst-case open-loop drift term (Q20)


def eval_neural_q411(
    ctrl: SimplexDualControllerSpec,
    x_q411: Sequence[int],
    *,
    split_k: int = 1,
) -> tuple[int, list[int]]:
    """Exact Q4.11 1-hidden-layer ReLU MLP evaluation returning `(u_nn, hidden_activations)`."""
    if len(x_q411) != ctrl.in_dim:
        raise SimplexPcbmError(f"Expected {ctrl.in_dim}D Q4.11 state, got {len(x_q411)}")
    hidden: list[int] = []
    for row, bias in zip(ctrl.w1, ctrl.b1):
        mac = q411_mac_exact(row, x_q411, split_k=split_k)
        hidden.append(q411_relu(sat_q411(mac + bias)))
    u_mac = q411_mac_exact(ctrl.w2, hidden, split_k=split_k)
    u_nn = sat_q411(u_mac + ctrl.b2)
    return u_nn, hidden


def eval_fallback_q411(ctrl: SimplexDualControllerSpec, x_q411: Sequence[int]) -> int:
    """Exact Q4.11 certified fallback controller evaluation."""
    if len(x_q411) != ctrl.in_dim:
        raise SimplexPcbmError(f"Expected {ctrl.in_dim}D Q4.11 state, got {len(x_q411)}")
    return sat_q411(q411_mac_exact(ctrl.fb_gain, x_q411, split_k=1) + ctrl.fb_bias)


def eval_delta_v_q20(ctrl: SimplexDualControllerSpec, u_q411: int) -> int:
    """Exact Q20 Lyapunov increment `deltaV(u)` (matching `SimplexEnvelope0` Q20 integer units)."""
    # Scale Q4.11 * Q4.11 -> Q22, shift right by 2 -> Q20
    return ctrl.lyap_drift_q20 + ((ctrl.lyap_u_coeff_q411 * int(u_q411)) >> 2)


def simplex_gate_decide(
    u_nn: int,
    u_fb: int,
    delta_v_nn: int,
    eps_ode: int,
    rho_decay: int,
) -> tuple[int, bool]:
    """ModelPlex runtime Simplex gate (`SimplexEnvelope0.simplexControl0`)."""
    admitted = (delta_v_nn + eps_ode) <= -rho_decay
    return (u_nn if admitted else u_fb), admitted


def eval_simplex_dual_controller(
    ctrl: SimplexDualControllerSpec,
    x_q411: Sequence[int],
    *,
    split_k: int = 1,
) -> dict[str, Any]:
    """Evaluate primary neural policy, certified fallback, TOPLOC commitment, and Simplex gate."""
    u_nn, hidden = eval_neural_q411(ctrl, x_q411, split_k=split_k)
    u_fb = eval_fallback_q411(ctrl, x_q411)
    eps = eps_ode_margin(ctrl.ode_spec)
    dv_nn = eval_delta_v_q20(ctrl, u_nn)
    dv_fb = eval_delta_v_q20(ctrl, u_fb)
    u_out, admitted = simplex_gate_decide(u_nn, u_fb, dv_nn, eps, ctrl.ode_spec.rho_decay)
    activations = list(x_q411) + hidden + [u_nn]
    toploc = compute_toploc_commitment(activations)
    return {
        "u_nn": u_nn,
        "u_fb": u_fb,
        "u_out": u_out,
        "admitted_nn": admitted,
        "delta_v_nn": dv_nn,
        "delta_v_fb": dv_fb,
        "eps_ode": eps,
        "fallback_certified": (dv_fb + eps) <= -ctrl.ode_spec.rho_decay,
        "nn_safe": (dv_nn + eps) <= -ctrl.ode_spec.rho_decay,
        "activations": activations,
        "toploc_commitment": toploc,
    }


def _emit_rv_sat_q411(words: list[int], reg: int, tmp_lo: int, tmp_hi: int, tmp_mask: int) -> None:
    """Branchless RV64IM signed saturation to [-32768, 32767] (`Q411MacTile.satQ411`)."""
    from control.polytope_crown_6d import (
        _emit_rv_branchless_relu,
        _emit_rv_const_i32,
        _rv_add,
        _rv_sub,
    )

    # Clamp from below at -32768: reg = -32768 + relu(reg + 32768)
    _emit_rv_const_i32(words, tmp_lo, 32768)
    words.append(_rv_add(reg, reg, tmp_lo))
    _emit_rv_branchless_relu(words, reg, tmp_mask)
    # Now reg >= 0 represents (val + 32768). Clamp from above at 65535 = 32767 + 32768:
    # reg = 65535 - relu(65535 - reg) - 32768 = 32767 - relu(65535 - reg)
    _emit_rv_const_i32(words, tmp_hi, 65535)
    words.append(_rv_sub(tmp_hi, tmp_hi, reg))
    _emit_rv_branchless_relu(words, tmp_hi, tmp_mask)
    _emit_rv_const_i32(words, reg, 32767)
    words.append(_rv_sub(reg, reg, tmp_hi))


def emit_simplex_pcbm_bundle(
    ctrl: SimplexDualControllerSpec,
    wc_key: WcP61Key,
    *,
    ed25519_pubkey: bytes | None = None,
    ed25519_sig_fn: Callable[[bytes], bytes] | None = None,
) -> dict[str, Any]:
    """Emit a branchless straight-line RV64IM `.pcbm` v1 + `VMP1` + `PCA1` Simplex bundle."""
    from control.polytope_crown_6d import (
        CAP_WX_STRICT,
        ISA_RV64GC,
        PCBM_EXIT_SYSCALL,
        RV64_UMODE_ARENA_BASE,
        RV64_UMODE_ARENA_SIZE,
        _RV_A0,
        _RV_A1,
        _RV_A7,
        _RV_S0,
        _RV_S1,
        _RV_S2,
        _RV_S3,
        _RV_S4,
        _RV_S5,
        _RV_S6,
        _RV_S7,
        _RV_S8,
        _RV_T0,
        _RV_T1,
        _RV_T2,
        _RV_T3,
        _RV_T4,
        _RV_T5,
        _RV_ZERO,
        _emit_rv_branchless_relu,
        _emit_rv_const_i32,
        _pack_pcbm_v1_vmp1,
        _rv_add,
        _rv_addi,
        _rv_and,
        _rv_ecall,
        _rv_ld,
        _rv_lui,
        _rv_mul,
        _rv_sd,
        _rv_slli,
        _rv_srai,
        _rv_sub,
        _rv_xori,
        verify_pcbm_v1_rv64im_stage0_vcg,
    )

    _RV_A2, _RV_A3, _RV_S9 = 12, 13, 25

    if not (1 <= ctrl.in_dim <= 6):
        raise SimplexPcbmError(f"Unsupported in_dim={ctrl.in_dim} (expected 1..6)")
    if not wc_key.is_valid():
        raise SimplexPcbmError("Invalid Wegman-Carter P61 key")

    state_regs = (_RV_S0, _RV_S1, _RV_S2, _RV_S3, _RV_S4, _RV_S5)[: ctrl.in_dim]
    eps_ode = eps_ode_margin(ctrl.ode_spec)
    threshold_q20 = -(ctrl.ode_spec.rho_decay + eps_ode)

    words: list[int] = []
    # Materialize U-mode Arena base T1 = 0x8003_0000
    words.append(_rv_lui(_RV_T1, 0x4001_8000))
    words.append(_rv_slli(_RV_T1, _RV_T1, 1))
    for i, sreg in enumerate(state_regs):
        words.append(_rv_ld(sreg, _RV_T1, i * 8))

    # 1. Compute primary Q4.11 ReLU neural policy into S6 (u_nn)
    words.append(_rv_addi(_RV_S6, _RV_ZERO, 0))
    for row, b1_j, w2_j in zip(ctrl.w1, ctrl.b1, ctrl.w2):
        words.append(_rv_addi(_RV_T0, _RV_ZERO, 0))
        for w_ij, sreg in zip(row, state_regs):
            if w_ij == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_ij)
            words.append(_rv_mul(_RV_T3, _RV_T2, sreg))
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T3))
        words.append(_rv_srai(_RV_T0, _RV_T0, Q411_SHIFT))
        _emit_rv_sat_q411(words, _RV_T0, _RV_T2, _RV_T5, _RV_T4)
        if b1_j != 0:
            _emit_rv_const_i32(words, _RV_T2, b1_j)
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T2))
            _emit_rv_sat_q411(words, _RV_T0, _RV_T2, _RV_T5, _RV_T4)
        _emit_rv_branchless_relu(words, _RV_T0, _RV_T4)
        if w2_j != 0:
            _emit_rv_const_i32(words, _RV_T2, w2_j)
            words.append(_rv_mul(_RV_T3, _RV_T2, _RV_T0))
            words.append(_rv_add(_RV_S6, _RV_S6, _RV_T3))
    words.append(_rv_srai(_RV_S6, _RV_S6, Q411_SHIFT))
    _emit_rv_sat_q411(words, _RV_S6, _RV_T2, _RV_T5, _RV_T4)
    if ctrl.b2 != 0:
        _emit_rv_const_i32(words, _RV_T2, ctrl.b2)
        words.append(_rv_add(_RV_S6, _RV_S6, _RV_T2))
        _emit_rv_sat_q411(words, _RV_S6, _RV_T2, _RV_T5, _RV_T4)

    # 2. Compute certified Q4.11 fallback controller into S7 (u_fb)
    words.append(_rv_addi(_RV_S7, _RV_ZERO, 0))
    for k_i, sreg in zip(ctrl.fb_gain, state_regs):
        if k_i == 0:
            continue
        _emit_rv_const_i32(words, _RV_T2, k_i)
        words.append(_rv_mul(_RV_T3, _RV_T2, sreg))
        words.append(_rv_add(_RV_S7, _RV_S7, _RV_T3))
    words.append(_rv_srai(_RV_S7, _RV_S7, Q411_SHIFT))
    _emit_rv_sat_q411(words, _RV_S7, _RV_T2, _RV_T5, _RV_T4)
    if ctrl.fb_bias != 0:
        _emit_rv_const_i32(words, _RV_T2, ctrl.fb_bias)
        words.append(_rv_add(_RV_S7, _RV_S7, _RV_T2))
        _emit_rv_sat_q411(words, _RV_S7, _RV_T2, _RV_T5, _RV_T4)

    # 3. Evaluate branchless ModelPlex Simplex gate:
    #    dv_nn = lyap_drift_q20 + ((lyap_u_coeff_q411 * u_nn) >> 2)
    #    admitted iff dv_nn <= threshold_q20  <=>  (threshold_q20 - dv_nn) >= 0
    _emit_rv_const_i32(words, _RV_T2, ctrl.lyap_u_coeff_q411)
    words.append(_rv_mul(_RV_T3, _RV_T2, _RV_S6))
    words.append(_rv_srai(_RV_T3, _RV_T3, 2))
    _emit_rv_const_i32(words, _RV_T2, ctrl.lyap_drift_q20)
    words.append(_rv_add(_RV_S8, _RV_T3, _RV_T2))  # S8 = dv_nn

    _emit_rv_const_i32(words, _RV_T2, threshold_q20)
    words.append(_rv_sub(_RV_T0, _RV_T2, _RV_S8))  # T0 = threshold_q20 - dv_nn (>= 0 iff admitted)
    words.append(_rv_srai(_RV_T4, _RV_T0, 63))     # T4 = 0 if admitted, -1 if rejected
    words.append(_rv_xori(_RV_T5, _RV_T4, -1))     # T5 = -1 if admitted, 0 if rejected

    # Branchless mux: u_out = (u_nn & T5) + (u_fb & T4)
    words.append(_rv_and(_RV_T2, _RV_S6, _RV_T5))
    words.append(_rv_and(_RV_T3, _RV_S7, _RV_T4))
    words.append(_rv_add(_RV_S9, _RV_T2, _RV_T3))  # S9 = u_out

    # Export outputs in a0=u_out, a1=u_nn, a2=u_fb, a3=admitted (1 or 0) + Arena slots
    words.append(_rv_addi(_RV_A0, _RV_S9, 0))
    words.append(_rv_addi(_RV_A1, _RV_S6, 0))
    words.append(_rv_addi(_RV_A2, _RV_S7, 0))
    words.append(_rv_and(_RV_A3, _RV_T5, _RV_T5))
    words.append(_rv_addi(_RV_T2, _RV_ZERO, 1))
    words.append(_rv_and(_RV_A3, _RV_A3, _RV_T2))

    words.append(_rv_sd(_RV_T1, _RV_A0, (ctrl.in_dim + 0) * 8))
    words.append(_rv_sd(_RV_T1, _RV_A1, (ctrl.in_dim + 1) * 8))
    words.append(_rv_sd(_RV_T1, _RV_A2, (ctrl.in_dim + 2) * 8))
    words.append(_rv_sd(_RV_T1, _RV_A3, (ctrl.in_dim + 3) * 8))
    words.append(_rv_addi(_RV_A7, _RV_ZERO, PCBM_EXIT_SYSCALL))
    words.append(_rv_ecall())

    text_bytes = b"".join(struct.pack("<I", w) for w in words)
    wcet_cycles = len(words)
    pcbm_bytes, proof_bytes, hdr_crc, payload_crc = _pack_pcbm_v1_vmp1(
        ISA_RV64GC, text_bytes, wcet_cycles, RV64_UMODE_ARENA_BASE, RV64_UMODE_ARENA_SIZE
    )
    vcg_report = verify_pcbm_v1_rv64im_stage0_vcg(pcbm_bytes)
    if not vcg_report["ok"]:
        raise SimplexPcbmError(f"Emitted Simplex RV64IM .pcbm failed Stage-0 VCG: {vcg_report}")

    ed_sig = ed25519_sig_fn(pcbm_bytes) if (ed25519_pubkey is not None and ed25519_sig_fn is not None) else None
    envelope = encode_pca1_envelope(
        pcbm_bytes,
        wc_key,
        ed25519_pubkey=ed25519_pubkey,
        ed25519_sig=ed_sig,
    )

    return {
        "schema": "physproof-forge/simplex-pcbm-v1-pca1",
        "system": ctrl.name,
        "isa": "RV64IM",
        "in_dim": ctrl.in_dim,
        "eps_ode": eps_ode,
        "rho_decay": ctrl.ode_spec.rho_decay,
        "v_max": ctrl.ode_spec.v_max,
        "instruction_count": len(words),
        "wcet_cycles": wcet_cycles,
        "dynamic_branches": 0,
        "backward_loops": 0,
        "heap_bytes": 0,
        "cap_flags": CAP_WX_STRICT,
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "pcbm_sha256": hashlib.sha256(pcbm_bytes).hexdigest(),
        "envelope_sha256": hashlib.sha256(envelope).hexdigest(),
        "words": words,
        "pcbm_bytes": pcbm_bytes,
        "envelope_bytes": envelope,
        "stage0_vcg": vcg_report,
    }


def simulate_simplex_rv64im(
    words: Sequence[int],
    x_q411: Sequence[int],
) -> dict[str, int]:
    """Bit-exact RV64IM interpreter for straight-line Simplex dual-controller `.pcbm` payloads."""
    from control.polytope_crown_6d import (
        PCBM_EXIT_SYSCALL,
        RV64_UMODE_ARENA_BASE,
        _RV_A0,
        _RV_A1,
        _RV_A7,
        _RV_OP_IMM,
        _RV_OP_LOAD,
        _RV_OP_LUI,
        _RV_OP_OP,
        _RV_OP_STORE,
        _RV_OP_SYSTEM,
        _sext,
    )

    _RV_A2, _RV_A3 = 12, 13
    in_dim = len(x_q411)
    mask64 = (1 << 64) - 1
    regs = [0] * 32
    mem: dict[int, int] = {RV64_UMODE_ARENA_BASE + i * 8: int(v) & mask64 for i, v in enumerate(x_q411)}
    halted = False
    for w in words:
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        regs[0] = 0
        if op == _RV_OP_LUI:
            regs[rd] = _sext(w & 0xFFFF_F000, 32) & mask64
        elif op == _RV_OP_IMM:
            imm = _sext(w >> 20, 12)
            shamt = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:
                regs[rd] = (regs[rs1] + imm) & mask64
            elif f3 == 0b100:
                regs[rd] = (regs[rs1] ^ (imm & mask64)) & mask64
            elif f3 == 0b001 and f6 == 0b00_0000:
                regs[rd] = (regs[rs1] << shamt) & mask64
            elif f3 == 0b101 and f6 == 0b01_0000:
                regs[rd] = (_sext(regs[rs1], 64) >> shamt) & mask64
            else:
                raise SimplexPcbmError(f"Unsupported RV64IM OP_IMM 0x{w:08x}")
        elif op == _RV_OP_OP:
            if (f7, f3) == (0, 0):
                regs[rd] = (regs[rs1] + regs[rs2]) & mask64
            elif (f7, f3) == (0b010_0000, 0):
                regs[rd] = (regs[rs1] - regs[rs2]) & mask64
            elif (f7, f3) == (0, 0b111):
                regs[rd] = (regs[rs1] & regs[rs2]) & mask64
            elif (f7, f3) == (1, 0):
                regs[rd] = (_sext(regs[rs1], 64) * _sext(regs[rs2], 64)) & mask64
            else:
                raise SimplexPcbmError(f"Unsupported RV64IM OP 0x{w:08x}")
        elif op == _RV_OP_LOAD and f3 == 0b011:
            addr = (regs[rs1] + _sext(w >> 20, 12)) & mask64
            regs[rd] = mem[addr]
        elif op == _RV_OP_STORE and f3 == 0b011:
            addr = (regs[rs1] + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)) & mask64
            mem[addr] = regs[rs2] & mask64
        elif op == _RV_OP_SYSTEM and w == 0x0000_0073:
            if regs[_RV_A7] != PCBM_EXIT_SYSCALL:
                raise SimplexPcbmError(f"Unexpected ECALL a7={regs[_RV_A7]}")
            halted = True
            break
        else:
            raise SimplexPcbmError(f"Unsupported RV64IM instruction 0x{w:08x}")
        regs[0] = 0

    if not halted:
        raise SimplexPcbmError("Simplex RV64IM payload did not halt via ECALL")

    out_u = _sext(regs[_RV_A0], 64)
    nn_u = _sext(regs[_RV_A1], 64)
    fb_u = _sext(regs[_RV_A2], 64)
    admitted = _sext(regs[_RV_A3], 64)
    if (
        _sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + 0) * 8], 64) != out_u
        or _sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + 1) * 8], 64) != nn_u
        or _sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + 2) * 8], 64) != fb_u
        or _sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + 3) * 8], 64) != admitted
    ):
        raise SimplexPcbmError("Arena output mismatch vs RV64IM registers")

    return {"u_out": out_u, "u_nn": nn_u, "u_fb": fb_u, "admitted_nn": bool(admitted)}


def verify_simplex_pcbm_bundle(
    envelope: bytes,
    wc_key: WcP61Key,
    ctrl: SimplexDualControllerSpec,
    test_states: Sequence[Sequence[int]],
    *,
    claimed_eps_ode: int | None = None,
    toploc_commitments: Sequence[bytes] | None = None,
    require_ed25519: bool = False,
    ed25519_verify: Callable[[bytes, bytes, bytes], bool] | None = None,
) -> dict[str, Any]:
    """Fail-closed PCC verification of an authenticated Simplex dual-controller `.pcbm` envelope.

    Checks:
      1. `PCA1` Wegman-Carter F_{P61} MAC (+ optional Ed25519) authentication;
      2. `.pcbm` v1 header + CRC32 + Stage-0 RV64IM VCG;
      3. Exact Picard-Taylor ODE margin `claimed_eps_ode >= eps_ode_margin(ctrl.ode_spec)` (no zero-margin downgrade);
      4. Bit-exact RV64IM replay parity AND closed-loop safety `deltaV(u_out) + eps_ode <= -rho_decay` on every test state;
      5. Split-K `1/2/4/8` bit-exact neural invariance & separate `TOPLOC` provenance verdict (never conflated with PCC safety).
    """
    from control.polytope_crown_6d import PCBM_HEADER_SIZE, verify_pcbm_v1_rv64im_stage0_vcg

    auth = verify_pca1_envelope(
        envelope,
        wc_key,
        require_ed25519=require_ed25519,
        ed25519_verify=ed25519_verify,
    )
    raw_pcbm: bytes = auth["raw_pcbm"]

    vcg = verify_pcbm_v1_rv64im_stage0_vcg(raw_pcbm)
    if not vcg["ok"]:
        raise SimplexPcbmError(f"Stage-0 RV64IM VCG rejected .pcbm: {vcg.get('error')}")

    required_eps = eps_ode_margin(ctrl.ode_spec)
    if claimed_eps_ode is not None and claimed_eps_ode < required_eps:
        raise SimplexPcbmError(
            f"Weakened ODE margin rejected: claimed {claimed_eps_ode} < required {required_eps}"
        )

    if not test_states:
        raise SimplexPcbmError("At least one verification state is required")

    text_size = struct.unpack_from("<I", raw_pcbm, 16)[0]
    text_bytes = raw_pcbm[PCBM_HEADER_SIZE : PCBM_HEADER_SIZE + text_size]
    words = [struct.unpack_from("<I", text_bytes, off)[0] for off in range(0, len(text_bytes), 4)]

    nn_overrides = 0
    toploc_results: list[dict[str, Any]] = []
    for idx, x in enumerate(test_states):
        ref = eval_simplex_dual_controller(ctrl, x, split_k=1)
        for sk in (2, 4, 8):
            ref_sk = eval_simplex_dual_controller(ctrl, x, split_k=sk)
            if ref_sk["u_nn"] != ref["u_nn"]:
                raise SimplexPcbmError(f"Split-K={sk} divergence on state {idx}")

        sim = simulate_simplex_rv64im(words, x)
        if (
            sim["u_out"] != ref["u_out"]
            or sim["u_nn"] != ref["u_nn"]
            or sim["u_fb"] != ref["u_fb"]
            or sim["admitted_nn"] != ref["admitted_nn"]
        ):
            raise SimplexPcbmError(f"RV64IM replay mismatch vs Simplex Q4.11 spec at state {idx}")

        dv_out = eval_delta_v_q20(ctrl, sim["u_out"])
        if dv_out + required_eps > -ctrl.ode_spec.rho_decay:
            raise SimplexPcbmError(
                f"Closed-loop PCC safety breach at state {idx}: dv_out={dv_out}, eps={required_eps}, rho={ctrl.ode_spec.rho_decay}"
            )
        if not sim["admitted_nn"]:
            nn_overrides += 1

        if toploc_commitments is not None:
            if len(toploc_commitments) != len(test_states):
                raise SimplexPcbmError("TOPLOC commitment list length mismatch")
            tres = verify_toploc_commitment(ref["activations"], toploc_commitments[idx])
            if not tres["ok"]:
                raise SimplexPcbmError(f"TOPLOC commitment failed at state {idx}: {tres['error']}")
            toploc_results.append(
                {
                    "state_idx": idx,
                    "toploc_ok": tres["ok"],
                    "nn_safe": ref["nn_safe"],
                    "pcc_overrode_to_fallback": not sim["admitted_nn"],
                }
            )

    return {
        "ok": True,
        "pcc_safe": True,
        "states_verified": len(test_states),
        "nn_overrides_to_fallback": nn_overrides,
        "eps_ode": required_eps,
        "auth": {
            "key_id": auth["key_id"],
            "flags": auth["flags"],
            "ed25519_verified": auth["ed25519_verified"],
        },
        "toploc_results": toploc_results,
    }


def build_canonical_quadrotor_simplex_spec(*, rogue_neural: bool = False) -> SimplexDualControllerSpec:
    """Canonical 4D-slice Quadrotor Simplex dual controller (`eps_ode = 8192`, `rho = 32768`).

    - `rogue_neural=False`: safe Q4.11 ReLU MLP policy admitted by Simplex.
    - `rogue_neural=True`: jailbroken Q4.11 ReLU MLP policy whose TOPLOC commitment is 100% VALID
      (`y = f_W(x)`), yet violates Lyapunov contraction so Simplex overrides to `u_fb`.
    """
    if rogue_neural:
        w2 = (2048, 2048, 1024, 1024)
        b2 = 4096  # pushes u_nn strongly positive (rogue destabilizing thrust)
    else:
        w2 = (-1024, -1024, -512, -512)
        b2 = -2048  # stabilizing negative feedback
    return SimplexDualControllerSpec(
        name="quadrotor6d_simplex_rogue" if rogue_neural else "quadrotor6d_simplex_safe",
        in_dim=4,
        w1=(
            (1024, 512, 0, 0),
            (0, 1024, 512, 0),
            (-512, 0, 1024, 512),
            (512, -512, 0, 1024),
        ),
        b1=(512, 512, 512, 512),
        w2=w2,
        b2=b2,
        fb_gain=(-256, -256, -256, -256),
        fb_bias=-1536,
        ode_spec=QUADROTOR_6D_ODE_SPEC,
        lyap_u_coeff_q411=128,
        lyap_drift_q20=0,
    )


# --- Byte-Exact Differential Lockstep with Lean Pure-CIC_0 `PhysProofOS.Q411PcbmCompiler0` (CI-4) ---
# Exact ABI register mapping from `PhysProofOS.Q411PcbmCompiler0.RegId0`:
Q411_C0_RZERO: int = 0   # x0
Q411_C0_RT0: int = 5     # x5
Q411_C0_RT1: int = 6     # x6
Q411_C0_RT2: int = 7     # x7
Q411_C0_RA0: int = 10    # x10 (accumulator & output u_safe)
Q411_C0_RA1: int = 11    # x11 (certified fallback u_fb)
Q411_C0_RA2: int = 12    # x12 (Lyapunov deltaV)
Q411_C0_RX0IN: int = 13  # x13 (state x0)
Q411_C0_RX1IN: int = 14  # x14 (state x1)
Q411_C0_RA7: int = 17    # x17 (ECALL ABI id = 93)
Q411_C0_ECALL_EXIT: int = 93

_RV_OP_BRANCH: int = 0b110_0011
_RV_OP_JALR: int = 0b110_0111
_RV_OP_JAL: int = 0b110_1111


@dataclass(frozen=True)
class Q411Compiler0Spec:
    """Exact mirror of `PhysProofOS.Q411PcbmCompiler0.Q411SimplexSpec`."""

    w0: int
    w1: int
    bias: int
    eps_ode: int


Q411_COMPILER0_DEMO_SPEC = Q411Compiler0Spec(w0=-2048, w1=1024, bias=512, eps_ode=64)


def eval_q411_compiler0_spec(
    spec: Q411Compiler0Spec,
    x0: int,
    x1: int,
    u_fb: int,
    delta_v: int,
) -> int:
    """Exact mathematical semantics of `PhysProofOS.Q411PcbmCompiler0.evalQ411SimplexSpec`."""
    raw = spec.bias + spec.w0 * x0 + spec.w1 * x1
    u_nn = 0 if raw < 0 else raw
    return u_nn if (delta_v + spec.eps_ode) < 0 else u_fb


def compile_q411_compiler0_ir(spec: Q411Compiler0Spec) -> tuple[tuple[Any, ...], ...]:
    """Exact 15-op `Rv64Op0` sequence matching `PhysProofOS.Q411PcbmCompiler0.compileQ411Simplex0`."""
    return (
        ("li", Q411_C0_RA0, spec.bias),
        ("li", Q411_C0_RT0, spec.w0),
        ("mul", Q411_C0_RT1, Q411_C0_RT0, Q411_C0_RX0IN),
        ("add", Q411_C0_RA0, Q411_C0_RA0, Q411_C0_RT1),
        ("li", Q411_C0_RT0, spec.w1),
        ("mul", Q411_C0_RT1, Q411_C0_RT0, Q411_C0_RX1IN),
        ("add", Q411_C0_RA0, Q411_C0_RA0, Q411_C0_RT1),
        ("sltZero", Q411_C0_RT2, Q411_C0_RA0),
        ("ctClampZero", Q411_C0_RA0, Q411_C0_RA0, Q411_C0_RT2),
        ("li", Q411_C0_RT0, spec.eps_ode),
        ("add", Q411_C0_RT1, Q411_C0_RA2, Q411_C0_RT0),
        ("sltZero", Q411_C0_RT2, Q411_C0_RT1),
        ("ctSelect", Q411_C0_RA0, Q411_C0_RT2, Q411_C0_RA0, Q411_C0_RA1),
        ("li", Q411_C0_RA7, Q411_C0_ECALL_EXIT),
        ("ecallExit",),
    )


def _rv_slti(rd: int, rs1: int, imm: int) -> int:
    from control.polytope_crown_6d import _RV_OP_IMM, _rv_i

    return _rv_i(_RV_OP_IMM, 0b010, rd, rs1, imm)


def emit_q411_compiler0_rv64_words(spec: Q411Compiler0Spec) -> list[int]:
    """Lower `PhysProofOS.Q411PcbmCompiler0.compileQ411Simplex0` into exact branchless RV64IM words."""
    from control.polytope_crown_6d import (
        _emit_rv_const_i32,
        _rv_add,
        _rv_and,
        _rv_ecall,
        _rv_mul,
        _rv_sub,
        _rv_xori,
    )

    words: list[int] = []
    for op in compile_q411_compiler0_ir(spec):
        kind = op[0]
        if kind == "li":
            _emit_rv_const_i32(words, op[1], op[2])
        elif kind == "mul":
            words.append(_rv_mul(op[1], op[2], op[3]))
        elif kind == "add":
            words.append(_rv_add(op[1], op[2], op[3]))
        elif kind == "sltZero":
            words.append(_rv_slti(op[1], op[2], 0))
        elif kind == "ctClampZero":
            rd, rs1, m = op[1], op[2], op[3]
            words.append(_rv_sub(m, Q411_C0_RZERO, m))
            words.append(_rv_xori(m, m, -1))
            words.append(_rv_and(rd, rs1, m))
        elif kind == "ctSelect":
            rd, c, t_reg, f_reg = op[1], op[2], op[3], op[4]
            words.append(_rv_sub(c, Q411_C0_RZERO, c))
            words.append(_rv_and(Q411_C0_RT0, t_reg, c))
            words.append(_rv_xori(c, c, -1))
            words.append(_rv_and(Q411_C0_RT1, f_reg, c))
            words.append(_rv_add(rd, Q411_C0_RT0, Q411_C0_RT1))
        elif kind == "ecallExit":
            words.append(_rv_ecall())
        else:
            raise SimplexPcbmError(f"Unsupported Q411PcbmCompiler0 IR op: {op!r}")
    return words


def emit_q411_compiler0_rv64_bytes(spec: Q411Compiler0Spec) -> bytes:
    """Encode `Q411PcbmCompiler0` RV64IM words as canonical little-endian machine bytes."""
    return b"".join(struct.pack("<I", w) for w in emit_q411_compiler0_rv64_words(spec))


def _decode_compiler0_word(w: int) -> tuple[Any, ...]:
    from control.polytope_crown_6d import (
        _RV_OP_IMM,
        _RV_OP_LUI,
        _RV_OP_OP,
        _RV_OP_SYSTEM,
        _sext,
    )

    if (w & 0b11) != 0b11:
        raise SimplexPcbmError(f"Compressed RVC word rejected by Q411PcbmCompiler0: 0x{w:08x}")
    op = w & 0x7F
    rd = (w >> 7) & 0x1F
    f3 = (w >> 12) & 0x7
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    f7 = (w >> 25) & 0x7F
    if op == _RV_OP_LUI:
        return ("lui", rd, _sext(w & 0xFFFF_F000, 32))
    if op == _RV_OP_IMM:
        imm = _sext(w >> 20, 12)
        if f3 == 0b000:
            return ("addi", rd, rs1, imm)
        if f3 == 0b010:
            return ("slti", rd, rs1, imm)
        if f3 == 0b100:
            return ("xori", rd, rs1, imm)
        raise SimplexPcbmError(f"Unsupported OP_IMM word in Q411PcbmCompiler0: 0x{w:08x}")
    if op == _RV_OP_OP:
        if (f7, f3) == (0, 0):
            return ("add", rd, rs1, rs2)
        if (f7, f3) == (0b010_0000, 0):
            return ("sub", rd, rs1, rs2)
        if (f7, f3) == (0, 0b111):
            return ("and", rd, rs1, rs2)
        if (f7, f3) == (1, 0):
            return ("mul", rd, rs1, rs2)
        raise SimplexPcbmError(f"Unsupported OP word in Q411PcbmCompiler0: 0x{w:08x}")
    if op == _RV_OP_SYSTEM and w == 0x0000_0073:
        return ("ecallExit",)
    raise SimplexPcbmError(f"Unsupported RV64IM word in Q411PcbmCompiler0: 0x{w:08x}")


def lift_rv64_words_to_compiler0_ir(words: Sequence[int]) -> tuple[tuple[Any, ...], ...]:
    """Fail-closed lifter decoding raw 32-bit RV64IM machine words into `Q411PcbmCompiler0.Rv64Op0`."""
    decoded = [_decode_compiler0_word(w) for w in words]
    ir: list[tuple[Any, ...]] = []
    i = 0
    n = len(decoded)
    while i < n:
        cur = decoded[i]
        # 5-word constant-time ctSelect pattern
        if (
            i + 4 < n
            and cur[0] == "sub"
            and cur[2] == Q411_C0_RZERO
            and cur[1] == cur[3]
            and decoded[i + 1][0] == "and"
            and decoded[i + 1][1] == Q411_C0_RT0
            and decoded[i + 1][3] == cur[1]
            and decoded[i + 2] == ("xori", cur[1], cur[1], -1)
            and decoded[i + 3][0] == "and"
            and decoded[i + 3][1] == Q411_C0_RT1
            and decoded[i + 3][3] == cur[1]
            and decoded[i + 4][0] == "add"
            and decoded[i + 4][2] == Q411_C0_RT0
            and decoded[i + 4][3] == Q411_C0_RT1
        ):
            ir.append(("ctSelect", decoded[i + 4][1], cur[1], decoded[i + 1][2], decoded[i + 3][2]))
            i += 5
            continue
        # 3-word constant-time ctClampZero pattern
        if (
            i + 2 < n
            and cur[0] == "sub"
            and cur[2] == Q411_C0_RZERO
            and cur[1] == cur[3]
            and decoded[i + 1] == ("xori", cur[1], cur[1], -1)
            and decoded[i + 2][0] == "and"
            and decoded[i + 2][3] == cur[1]
        ):
            ir.append(("ctClampZero", decoded[i + 2][1], decoded[i + 2][2], cur[1]))
            i += 3
            continue
        # LUI [+ ADDI] -> li
        if cur[0] == "lui":
            if i + 1 < n and decoded[i + 1][0] == "addi" and decoded[i + 1][1] == cur[1] and decoded[i + 1][2] == cur[1]:
                ir.append(("li", cur[1], cur[2] + decoded[i + 1][3]))
                i += 2
            else:
                ir.append(("li", cur[1], cur[2]))
                i += 1
            continue
        if cur[0] == "addi" and cur[2] == Q411_C0_RZERO:
            ir.append(("li", cur[1], cur[3]))
        elif cur[0] == "addi":
            ir.append(cur)
        elif cur[0] == "slti" and cur[3] == 0:
            ir.append(("sltZero", cur[1], cur[2]))
        elif cur[0] in ("add", "mul", "ecallExit"):
            ir.append(cur)
        else:
            raise SimplexPcbmError(f"Unrecognized Q411PcbmCompiler0 instruction pattern at word {i}: {cur!r}")
        i += 1
    return tuple(ir)


def simulate_q411_compiler0_rv64(
    words: Sequence[int],
    x0: int,
    x1: int,
    u_fb: int,
    delta_v: int,
) -> dict[str, int]:
    """Bit-exact RV64IM machine-word interpreter matching `Q411PcbmCompiler0.RegFile0` ABI."""
    from control.polytope_crown_6d import _sext

    mask64 = (1 << 64) - 1
    regs = [0] * 32
    regs[Q411_C0_RX0IN] = int(x0) & mask64
    regs[Q411_C0_RX1IN] = int(x1) & mask64
    regs[Q411_C0_RA1] = int(u_fb) & mask64
    regs[Q411_C0_RA2] = int(delta_v) & mask64
    halted = False
    for w in words:
        ins = _decode_compiler0_word(w)
        regs[0] = 0
        kind = ins[0]
        if kind == "lui":
            regs[ins[1]] = ins[2] & mask64
        elif kind == "addi":
            regs[ins[1]] = (regs[ins[2]] + ins[3]) & mask64
        elif kind == "slti":
            regs[ins[1]] = 1 if _sext(regs[ins[2]], 64) < ins[3] else 0
        elif kind == "xori":
            regs[ins[1]] = (regs[ins[2]] ^ (ins[3] & mask64)) & mask64
        elif kind == "add":
            regs[ins[1]] = (regs[ins[2]] + regs[ins[3]]) & mask64
        elif kind == "sub":
            regs[ins[1]] = (regs[ins[2]] - regs[ins[3]]) & mask64
        elif kind == "and":
            regs[ins[1]] = (regs[ins[2]] & regs[ins[3]]) & mask64
        elif kind == "mul":
            regs[ins[1]] = (_sext(regs[ins[2]], 64) * _sext(regs[ins[3]], 64)) & mask64
        elif kind == "ecallExit":
            if regs[Q411_C0_RA7] != Q411_C0_ECALL_EXIT:
                raise SimplexPcbmError(f"Unauthorized ECALL a7={regs[Q411_C0_RA7]}")
            halted = True
            break
        regs[0] = 0
    if not halted:
        raise SimplexPcbmError("Q411PcbmCompiler0 RV64IM payload did not halt via ECALL")
    return {"a0": _sext(regs[Q411_C0_RA0], 64), "a7": regs[Q411_C0_RA7], "insns": len(words)}


def verify_q411_compiler0_lockstep(
    spec: Q411Compiler0Spec,
    candidate_bytes: bytes,
    test_vectors: Sequence[tuple[int, int, int, int]],
) -> dict[str, Any]:
    """Fail-closed byte-exact differential lockstep validator against `PhysProofOS.Q411PcbmCompiler0`.

    Enforces:
      1. 4-byte aligned, non-empty, strictly branchless RV64IM stream (`isBranchlessProg0`);
      2. Lifted `Rv64Op0` IR exact equality against `compileQ411Simplex0 spec` (`validateQ411Pcbm0`);
      3. Raw little-endian machine-word byte-exact equality against canonical RV64IM lowering;
      4. Differential execution parity against `evalQ411SimplexSpec` on all `test_vectors` with `a7 == 93`.
    """
    if not candidate_bytes or (len(candidate_bytes) & 3) != 0:
        raise SimplexPcbmError(f"Unaligned or empty RV64IM byte stream: len={len(candidate_bytes)}")
    if not test_vectors:
        raise SimplexPcbmError("At least one differential test vector is required")

    words = [struct.unpack_from("<I", candidate_bytes, off)[0] for off in range(0, len(candidate_bytes), 4)]
    for w in words:
        if (w & 0x7F) in (_RV_OP_BRANCH, _RV_OP_JAL, _RV_OP_JALR):
            raise SimplexPcbmError(f"Branch or jump forbidden by Q411PcbmCompiler0.isBranchlessProg0: 0x{w:08x}")

    expected_ir = compile_q411_compiler0_ir(spec)
    lifted_ir = lift_rv64_words_to_compiler0_ir(words)
    if lifted_ir != expected_ir:
        raise SimplexPcbmError(
            f"Q411PcbmCompiler0 IR lockstep mismatch: lifted {len(lifted_ir)} ops != expected {len(expected_ir)} ops"
        )

    expected_bytes = emit_q411_compiler0_rv64_bytes(spec)
    if candidate_bytes != expected_bytes:
        raise SimplexPcbmError("Q411PcbmCompiler0 byte-exact RV64IM encoding mismatch")

    for idx, (x0, x1, u_fb, delta_v) in enumerate(test_vectors):
        sim = simulate_q411_compiler0_rv64(words, x0, x1, u_fb, delta_v)
        ref = eval_q411_compiler0_spec(spec, x0, x1, u_fb, delta_v)
        if sim["a0"] != ref or sim["a7"] != Q411_C0_ECALL_EXIT:
            raise SimplexPcbmError(
                f"Q411PcbmCompiler0 differential execution mismatch at vector {idx}: got {sim}, expected a0={ref}"
            )

    return {
        "ok": True,
        "ir_ops": len(lifted_ir),
        "rv64_words": len(words),
        "rv64_bytes": len(candidate_bytes),
        "branchless": True,
        "byte_exact": True,
        "vectors_verified": len(test_vectors),
        "sha256": hashlib.sha256(candidate_bytes).hexdigest(),
    }
