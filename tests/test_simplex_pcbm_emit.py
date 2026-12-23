"""Positive and negative control unit tests for `control/simplex_pcbm_emit.py` (`PP-0260`)."""

from __future__ import annotations

import struct
import unittest

from control.simplex_pcbm_emit import (
    ACROBOT_4D_ODE_SPEC,
    AUTH_FLAG_WC_P61,
    ENGINE_ATTEST_PUBKEY,
    P61,
    PCA1_BASE_LEN,
    PCA1_DUAL_LEN,
    QUADROTOR_6D_ODE_SPEC,
    TOPLOC_COMMIT_BYTES,
    SimplexDualControllerSpec,
    SimplexPcbmError,
    WcP61Key,
    build_canonical_quadrotor_simplex_spec,
    compute_toploc_commitment,
    emit_simplex_pcbm_bundle,
    encode_pca1_envelope,
    eps_ode_margin,
    eval_delta_v_q20,
    eval_simplex_dual_controller,
    q411_mac_exact,
    sat_q411,
    simulate_simplex_rv64im,
    verify_pca1_envelope,
    verify_simplex_pcbm_bundle,
    verify_toploc_commitment,
)


TEST_KEY = WcP61Key(
    key_id=0x5050_0260_0000_0001,
    k1_a=0x0123_4567_89AB_CDEF,
    k2_a=0x0FED_CBA9_8765_4321,
    k1_b=0x0A1B_2C3D_4E5F_6071,
    k2_b=0x1234_5678_9ABC_DEF0,
)

TEST_STATES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 0, 0),
    (512, -256, 128, -64),
    (-1024, 512, -512, 256),
    (1536, 768, -256, 512),
    (-2048, -1024, 1024, 512),
)


class TestSimplexPcbmEmit(unittest.TestCase):
    def test_ode_margin_matches_simplex_envelope0(self) -> None:
        self.assertEqual(eps_ode_margin(QUADROTOR_6D_ODE_SPEC), 8192)
        self.assertEqual(eps_ode_margin(ACROBOT_4D_ODE_SPEC), 6144)

    def test_q411_mac_splitk_bit_exact_across_1_2_4_8(self) -> None:
        ws = [3000, -1500, 2048, -4096, 1024, 777, -333, 1999, -2048, 512, 888, -111, 2500, -900, 400, -1200]
        xs = [1200, 2400, -1800, 950, -3100, 444, 1750, -620, 1400, -2200, 310, 990, -1350, 720, -480, 1600]
        ref = q411_mac_exact(ws, xs, split_k=1)
        for sk in (2, 4, 8):
            self.assertEqual(q411_mac_exact(ws, xs, split_k=sk), ref)
        self.assertEqual(sat_q411(999999), 32767)
        self.assertEqual(sat_q411(-999999), -32768)

    def test_safe_simplex_pcbm_bundle_passes_full_gate(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        self.assertEqual(bundle["dynamic_branches"], 0)
        self.assertEqual(bundle["backward_loops"], 0)
        self.assertEqual(bundle["heap_bytes"], 0)
        self.assertEqual(len(bundle["envelope_bytes"]), len(bundle["pcbm_bytes"]) + PCA1_BASE_LEN)

        commits = [eval_simplex_dual_controller(ctrl, s)["toploc_commitment"] for s in TEST_STATES]
        for c in commits:
            self.assertEqual(len(c), TOPLOC_COMMIT_BYTES)

        ver = verify_simplex_pcbm_bundle(
            bundle["envelope_bytes"],
            TEST_KEY,
            ctrl,
            TEST_STATES,
            claimed_eps_ode=8192,
            toploc_commitments=commits,
        )
        self.assertTrue(ver["ok"])
        self.assertTrue(ver["pcc_safe"])
        self.assertEqual(ver["states_verified"], len(TEST_STATES))
        self.assertEqual(ver["nn_overrides_to_fallback"], 0)
        self.assertEqual(ver["auth"]["flags"], AUTH_FLAG_WC_P61)

    def test_rogue_neural_toploc_valid_yet_pcc_simplex_overrides_to_fallback(self) -> None:
        """Preset #2 separation: TOPLOC commitment is 100% VALID (`y = f_W(x)`), yet NN is unsafe
        (`nn_safe=False`), so the PCC Simplex RV64IM gate overrides EVERY state to certified `u_fb`."""
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=True)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)

        commits: list[bytes] = []
        for s in TEST_STATES:
            ev = eval_simplex_dual_controller(ctrl, s)
            # TOPLOC proves y = f_W(x) ONLY, NEVER Safe(y)
            tver = verify_toploc_commitment(ev["activations"], ev["toploc_commitment"])
            self.assertTrue(tver["ok"])
            self.assertFalse(tver["proves_safety"])
            self.assertFalse(ev["nn_safe"])
            self.assertFalse(ev["admitted_nn"])
            self.assertEqual(ev["u_out"], ev["u_fb"])
            self.assertTrue(ev["fallback_certified"])
            commits.append(ev["toploc_commitment"])

        ver = verify_simplex_pcbm_bundle(
            bundle["envelope_bytes"],
            TEST_KEY,
            ctrl,
            TEST_STATES,
            claimed_eps_ode=8192,
            toploc_commitments=commits,
        )
        self.assertTrue(ver["ok"])
        self.assertEqual(ver["nn_overrides_to_fallback"], len(TEST_STATES))
        for tr in ver["toploc_results"]:
            self.assertTrue(tr["toploc_ok"])
            self.assertFalse(tr["nn_safe"])
            self.assertTrue(tr["pcc_overrode_to_fallback"])

    def test_dual_auth_pca1_with_pinned_ed25519_passes(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        sig_bytes = b"\x5a" * 64
        bundle = emit_simplex_pcbm_bundle(
            ctrl,
            TEST_KEY,
            ed25519_pubkey=ENGINE_ATTEST_PUBKEY,
            ed25519_sig_fn=lambda _msg: sig_bytes,
        )
        self.assertEqual(len(bundle["envelope_bytes"]), len(bundle["pcbm_bytes"]) + PCA1_DUAL_LEN)
        ver = verify_simplex_pcbm_bundle(
            bundle["envelope_bytes"],
            TEST_KEY,
            ctrl,
            TEST_STATES,
            require_ed25519=True,
            ed25519_verify=lambda pk, _m, sig: pk == ENGINE_ATTEST_PUBKEY and sig == sig_bytes,
        )
        self.assertTrue(ver["ok"])
        self.assertTrue(ver["auth"]["ed25519_verified"])

    def test_rejects_forged_pca1_mac_bitflip(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        tampered = bytearray(bundle["envelope_bytes"])
        tampered[-1] ^= 0x01
        with self.assertRaises(SimplexPcbmError):
            verify_pca1_envelope(bytes(tampered), TEST_KEY)

    def test_rejects_noncanonical_p61_mac_tag(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        tampered = bytearray(bundle["envelope_bytes"])
        struct.pack_into("<Q", tampered, len(tampered) - 16, P61)
        with self.assertRaisesRegex(SimplexPcbmError, "Non-canonical"):
            verify_pca1_envelope(bytes(tampered), TEST_KEY)

    def test_rejects_unpinned_ed25519_pubkey(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        rogue_pk = bytes([0xAA] * 32)
        bundle = emit_simplex_pcbm_bundle(
            ctrl,
            TEST_KEY,
            ed25519_pubkey=rogue_pk,
            ed25519_sig_fn=lambda _m: b"\x11" * 64,
        )
        with self.assertRaises(SimplexPcbmError):
            verify_pca1_envelope(
                bundle["envelope_bytes"],
                TEST_KEY,
                require_ed25519=True,
                ed25519_verify=lambda _pk, _m, _sig: True,
            )

    def test_rejects_weakened_zero_ode_margin(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        with self.assertRaises(SimplexPcbmError):
            verify_simplex_pcbm_bundle(
                bundle["envelope_bytes"],
                TEST_KEY,
                ctrl,
                TEST_STATES,
                claimed_eps_ode=0,
            )

    def test_rejects_1lsb_weight_tamper_mismatch_against_spec(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        tampered_ctrl = SimplexDualControllerSpec(
            name=ctrl.name,
            in_dim=ctrl.in_dim,
            w1=ctrl.w1,
            b1=ctrl.b1,
            w2=ctrl.w2,
            b2=ctrl.b2 + 1,  # 1-LSB output bias tamper
            fb_gain=ctrl.fb_gain,
            fb_bias=ctrl.fb_bias,
            ode_spec=ctrl.ode_spec,
            lyap_u_coeff_q411=ctrl.lyap_u_coeff_q411,
            lyap_drift_q20=ctrl.lyap_drift_q20,
        )
        tampered_bundle = emit_simplex_pcbm_bundle(tampered_ctrl, TEST_KEY)
        with self.assertRaises(SimplexPcbmError):
            verify_simplex_pcbm_bundle(
                tampered_bundle["envelope_bytes"],
                TEST_KEY,
                ctrl,
                TEST_STATES,
            )

    def test_rejects_unsafe_fallback_breaking_closed_loop_pcc_safety(self) -> None:
        safe_ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=True)
        unsafe_fb_ctrl = SimplexDualControllerSpec(
            name="unsafe_fallback",
            in_dim=safe_ctrl.in_dim,
            w1=safe_ctrl.w1,
            b1=safe_ctrl.b1,
            w2=safe_ctrl.w2,
            b2=safe_ctrl.b2,
            fb_gain=(0, 0, 0, 0),
            fb_bias=2048,  # destabilizing fallback!
            ode_spec=safe_ctrl.ode_spec,
            lyap_u_coeff_q411=safe_ctrl.lyap_u_coeff_q411,
            lyap_drift_q20=safe_ctrl.lyap_drift_q20,
        )
        bad_bundle = emit_simplex_pcbm_bundle(unsafe_fb_ctrl, TEST_KEY)
        with self.assertRaises(SimplexPcbmError):
            verify_simplex_pcbm_bundle(
                bad_bundle["envelope_bytes"],
                TEST_KEY,
                unsafe_fb_ctrl,
                TEST_STATES,
            )

    def test_rejects_tampered_toploc_commitment(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        commits = [eval_simplex_dual_controller(ctrl, s)["toploc_commitment"] for s in TEST_STATES]
        bad_c = bytearray(commits[0])
        bad_c[-1] ^= 0x80
        commits[0] = bytes(bad_c)
        with self.assertRaises(SimplexPcbmError):
            verify_simplex_pcbm_bundle(
                bundle["envelope_bytes"],
                TEST_KEY,
                ctrl,
                TEST_STATES,
                toploc_commitments=commits,
            )

    def test_rejects_truncated_toploc_length(self) -> None:
        ev = eval_simplex_dual_controller(build_canonical_quadrotor_simplex_spec(), TEST_STATES[0])
        res = verify_toploc_commitment(ev["activations"], ev["toploc_commitment"][:-1])
        self.assertFalse(res["ok"])
        self.assertFalse(res["proves_safety"])

    def test_rejects_1bit_pcbm_text_tamper_reauthenticated_fails_vcg_or_crc(self) -> None:
        ctrl = build_canonical_quadrotor_simplex_spec(rogue_neural=False)
        bundle = emit_simplex_pcbm_bundle(ctrl, TEST_KEY)
        corrupt_pcbm = bytearray(bundle["pcbm_bytes"])
        corrupt_pcbm[-1] ^= 0x01  # flips inside VMP1 proof trailer without altering .text
        re_env = encode_pca1_envelope(bytes(corrupt_pcbm), TEST_KEY)
        with self.assertRaises(SimplexPcbmError):
            verify_simplex_pcbm_bundle(re_env, TEST_KEY, ctrl, TEST_STATES)


if __name__ == "__main__":
    unittest.main()
