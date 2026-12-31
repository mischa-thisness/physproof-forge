"""Closed-loop CartPole lifted certificate, integer rounding/clamp contract, and Lean emitter tests."""
from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

from control.lifted_certificate import lyapunov, next_state, row_value, run_circuit
from control.lifted_lean_emit import (
    KERNEL_AUTHORITY,
    emit_cert_lean,
    emit_sys_lean,
    format_term,
)
from control.lifted_search import find_certificate
from control.lifted_systems import (
    CERTIFIED_LOOPS,
    cartpole_integer_runtime_error,
    cartpole_loop,
)
from control.polytope_crown_nd import (
    cartpole_zoh_step_real,
    eval_mlp4_exact_q20,
    load_certified_cartpole4d,
)
from forge.lifted_theory import PUBLISHED, statement_pin
from tests.test_lifted_certificate import toy

Q = 1 << 20
REPO = Path(__file__).resolve().parent.parent
CARTPOLE_LEAN = REPO / "forge" / "cic0" / "lean" / "CartPoleClosedLoop.lean"

# Exact flight initial state and outward box from PhysProofOS.CartPoleBytecode
X_INIT_Q20 = (114739, -152186, 109600, -406517)
CERT_BOX_ABS_Q20 = (358590, 1747678, 334374, 1536047)


def _eval_ideal_cartpole_net(ctrl, state: list[F]) -> F:
    total = F(0)
    for row, b1, w2 in zip(ctrl.w1, ctrl.b1, ctrl.w2):
        pre = sum((F(w, Q) * s for w, s in zip(row, state)), F(b1, Q))
        total += F(w2, Q) * (pre if pre > 0 else F(0))
    return total + F(ctrl.b2, Q)


def _eval_raw_cartpole_net_q20(ctrl, x_q20: list[int]) -> int:
    hidden_sum = 0
    for row, b1, w2 in zip(ctrl.w1, ctrl.b1, ctrl.w2):
        dot = sum(w * x for w, x in zip(row, x_q20))
        pre = (dot // Q) + b1
        hidden_sum += w2 * (pre if pre > 0 else 0)
    return (hidden_sum // Q) + ctrl.b2


class TestCartPoleLiftedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_certified_cartpole4d()[0]
        cls.system = cartpole_loop()

    def test_exact_rounding_bound_and_actuator_error_guard_positive(self) -> None:
        bound = cartpole_integer_runtime_error(self.spec.controller)
        self.assertEqual(bound, F(65095823, 1 << 41))
        self.assertLess(32 * bound, F(1, 1024))
        # Valid actuator error >= exact rounding bound succeeds
        sys_tight = cartpole_loop(actuator_error=bound)
        self.assertEqual(sys_tight.n, 4)
        self.assertEqual(self.system.name, "cartpole4d")
        self.assertEqual(self.system.c, 107374)
        self.assertEqual(self.system.eps, 1073)
        self.assertEqual((self.system.rn, self.system.m), (31, 5))

    def test_actuator_error_below_rounding_bound_rejected(self) -> None:
        bound = cartpole_integer_runtime_error(self.spec.controller)
        for bad_err in (F(0), F(-1, 1024), bound - F(1, 1 << 42)):
            with self.subTest(bad_err=bad_err), self.assertRaisesRegex(ValueError, "integer rounding error"):
                cartpole_loop(actuator_error=bad_err)

    def test_circuit_matches_integer_controller_clamp_and_exact_plant(self) -> None:
        rng = random.Random(2026)
        ctrl = self.spec.controller
        p = self.spec.params
        u_clamp = F(p.u_clamp, Q)
        bound = cartpole_integer_runtime_error(ctrl)
        seen_clamped_hi = False
        seen_clamped_lo = False

        # Test both interior points and large states that saturate the +-4 clamp
        for idx in range(250):
            scale = 0.15 if idx < 180 else 3.0
            state = [F(rng.randrange(-int(scale * Q), int(scale * Q) + 1), Q * 4) for _ in range(4)]
            x_q20 = [math.floor(s * Q) for s in state]
            ideal_u = _eval_ideal_cartpole_net(ctrl, state)
            raw_q20 = _eval_raw_cartpole_net_q20(ctrl, x_q20)
            clamped_q20 = eval_mlp4_exact_q20(ctrl, x_q20, p.u_clamp)
            d_u = F(raw_q20, Q) - ideal_u
            self.assertLessEqual(abs(d_u), bound)
            if raw_q20 > p.u_clamp:
                seen_clamped_hi = True
            if raw_q20 < -p.u_clamp:
                seen_clamped_lo = True

            # Pass the exact rounding error d_u into op 8 (d_u) of the lifted circuit
            z = run_circuit(self.system, state, {8: d_u})
            # Register 15 is cl2 = relu(8 - relu(u_in + 4)), so u = 4 - z[15]
            u_circuit = u_clamp - z[self.system.register(10)]
            self.assertEqual(u_circuit, F(clamped_q20, Q))

            # Compare next state against exact real-valued CartPole ZOH step (floating tol < 1e-13)
            nxt_exact = next_state(self.system, z)
            nxt_ref = cartpole_zoh_step_real(p, tuple(float(v) for v in state), float(u_circuit))
            for a, b in zip(nxt_exact, nxt_ref):
                self.assertAlmostEqual(float(a), b, places=12)

        self.assertTrue(seen_clamped_hi, "expected test states saturating +4 clamp")
        self.assertTrue(seen_clamped_lo, "expected test states saturating -4 clamp")

    def test_flight_witness_and_passive_u0_escape(self) -> None:
        ctrl = self.spec.controller
        p = self.spec.params
        s = [F(v, Q) for v in X_INIT_Q20]
        v0 = lyapunov(self.system, s)
        self.assertLessEqual(v0, self.system.c)
        x0 = [math.floor(v * Q) for v in s]
        self.assertEqual(eval_mlp4_exact_q20(ctrl, x0, p.u_clamp), 101132)

        rate = F(self.system.rn, 2**self.system.m)
        # Exact Fraction circuit check on the first 3 steps (avoids degree-5 denominator growth)
        for k in range(1, 4):
            x_q20 = [math.floor(v * Q) for v in s]
            self.assertTrue(all(abs(xi) <= lim for xi, lim in zip(x_q20, CERT_BOX_ABS_Q20)))
            ideal_u = _eval_ideal_cartpole_net(ctrl, s)
            raw_q20 = _eval_raw_cartpole_net_q20(ctrl, x_q20)
            z = run_circuit(self.system, s, {8: F(raw_q20, Q) - ideal_u})
            self.assertTrue(all(row_value(r, z) >= 0 for r in self.system.safe))
            s = next_state(self.system, z)
            vk = lyapunov(self.system, s)
            self.assertLessEqual(vk, self.system.c)
            self.assertLessEqual(vk, self.system.eps + (rate**k) * (v0 - self.system.eps))

        # Floating-point rollout over 120 steps confirms long-horizon decay to < eps
        sf = tuple(v / Q for v in X_INIT_Q20)
        v0_f = float(v0)
        for k in range(1, 121):
            x_q20 = [math.floor(v * Q) for v in sf]
            self.assertTrue(all(abs(xi) <= lim for xi, lim in zip(x_q20, CERT_BOX_ABS_Q20)))
            u_q20 = eval_mlp4_exact_q20(ctrl, x_q20, p.u_clamp)
            sf = cartpole_zoh_step_real(p, sf, u_q20 / Q)
            vk_f = sum(self.spec.p_mat[i][j] * sf[i] * sf[j] for i in range(4) for j in range(4))
            self.assertLessEqual(vk_f, self.system.c)
            self.assertLessEqual(vk_f, self.system.eps + ((31.0 / 32.0) ** k) * (v0_f - self.system.eps) + 1e-6)
        self.assertLess(vk_f, self.system.eps)

        # Negative control: passive u = 0 escapes {V <= 107374} in 1 step from (0, 0, 7/128, 0)
        tilt = (0.0, 0.0, 7.0 / 128.0, 0.0)
        v_tilt_0 = lyapunov(self.system, [F(0), F(0), F(7, 128), F(0)])
        self.assertEqual(v_tilt_0, F(100352))
        self.assertLessEqual(v_tilt_0, self.system.c)
        tilt_next = cartpole_zoh_step_real(p, tilt, 0.0)
        v_tilt_1 = sum(
            self.spec.p_mat[i][j] * tilt_next[i] * tilt_next[j]
            for i in range(4)
            for j in range(4)
        )
        self.assertGreater(v_tilt_1, self.system.c)

    def test_published_pin_and_1lsb_tamper_rejected(self) -> None:
        self.assertIn("cartpole4d", CERTIFIED_LOOPS)
        pin = statement_pin(self.system, "cartpole4d")
        self.assertEqual(pin, PUBLISHED["cartpole4d"])
        # 1-LSB perturbation of the first hidden weight changes the statement pin
        op0 = self.system.ops[0]
        i0, w0 = op0.a[0]
        tampered = replace(
            self.system,
            ops=(replace(op0, a=((i0, w0 + 1),) + op0.a[1:]),) + self.system.ops[1:],
        )
        self.assertNotEqual(statement_pin(tampered, "cartpole4d"), pin)


class TestLiftedLeanEmitter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.toy_sys = toy(eps=64, error=F(1, 8), idle=True)
        cls.toy_cert = find_certificate(cls.toy_sys)

    def test_emitter_positive_and_matches_cartpole_lean(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        sys_lean = emit_sys_lean(cartpole_loop(), name="cartpoleSys")
        lean_src = CARTPOLE_LEAN.read_text(encoding="utf-8")
        self.assertIn(sys_lean.strip(), lean_src)

        cert_lean = emit_cert_lean(self.toy_sys, self.toy_cert, prefix="toy")
        self.assertIn("def toyCert : Cert :=", cert_lean)
        self.assertIn("private def toyMainPrf : Prf :=", cert_lean)

    def test_emitter_rejects_invalid_certificate(self) -> None:
        term, *rest = self.toy_cert.main.terms
        bad_num = replace(
            self.toy_cert,
            main=replace(self.toy_cert.main, terms=((term[0], term[1] + 1, *term[2:]), *rest)),
        )
        for bad in (bad_num, replace(self.toy_cert, steps=()), replace(self.toy_cert, safe=())):
            with self.assertRaisesRegex(ValueError, "refusing to emit invalid certificate"):
                emit_cert_lean(self.toy_sys, bad, prefix="toy")

    def test_emitter_rejects_invalid_system_dimensions_and_unknown_terms(self) -> None:
        bad_out = replace(self.toy_sys, out=self.toy_sys.out[:-1])
        bad_p = replace(self.toy_sys, p=self.toy_sys.p[:-1])
        bad_n = replace(self.toy_sys, n=0)
        for bad in (bad_out, bad_p, bad_n):
            with self.assertRaisesRegex(ValueError, "invalid LiftedSystem dimensions"):
                emit_sys_lean(bad, name="badSys")
        with self.assertRaisesRegex(ValueError, "unknown term kind"):
            format_term(("bogus", 1))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
