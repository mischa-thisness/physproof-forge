"""Positive and negative tests for CartPole, measurement error, 1-step delay, and uncertain mass/length."""
from __future__ import annotations

import random
import unittest
from fractions import Fraction as F

from control.lifted_certificate import check, explain_check, lyapunov, next_state, run_circuit
from control.lifted_harder import (
    CartPoleMassLengthRange,
    build_delayed_lyapunov_and_linear,
    cartpole4d_loop,
    cartpole_exact_physics_step,
    cartpole_uncertain_mass_length_loop,
    eval_policy_on_ellipsoid,
    fit_best_linear_controller,
    harder_loop,
    load_plant_bundle,
    plant_step_float,
    quadrotor6d_uncertain_mass_length_loop,
    solve_robust_lmi,
)
from control.lifted_sdp import cholesky, spd_inverse
from control.lifted_train import linearise
from control.lifted_sdp_batch import find_certificate_fast
from control.lifted_search import SearchFailure
from control.polytope_crown_nd import cartpole_zoh_step_real, eval_mlp4_exact_q20, load_certified_cartpole4d

from forge.lifted_theory import statement_pin

Q = 1 << 20
FORGE2_CARTPOLE_PIN = "cdd808848d92c6a6aae5bdc2499b01d19f96ef0cda55ecf0bc3e6f16a1a9a08d"


class TestCartPoleExactParity(unittest.TestCase):
    def test_cartpole_circuit_matches_polytope_crown_nd_and_lean_spec(self) -> None:
        spec = load_certified_cartpole4d()[0]
        sys_canon = cartpole4d_loop(rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=True, name="cartpole4d")
        self.assertEqual(statement_pin(sys_canon, "cartpole4d"), FORGE2_CARTPOLE_PIN)
        sys_cp = cartpole4d_loop(rho=(31, 5), eps=1073, actuator_error=F(0), use_clamp=True)
        self.assertEqual((sys_cp.n, sys_cp.c, sys_cp.eps, sys_cp.rn, sys_cp.m), (4, 107374, 1073, 31, 5))
        rng = random.Random(101)
        for _ in range(40):
            s_q20 = [rng.randint(-120000, 120000), rng.randint(-400000, 400000), rng.randint(-100000, 100000), rng.randint(-500000, 500000)]
            s_frac = [F(v, Q) for v in s_q20]
            z = run_circuit(sys_cp, s_frac)
            got = [float(v) for v in next_state(sys_cp, z)]
            u_q20 = eval_mlp4_exact_q20(spec.controller, s_q20, spec.params.u_clamp)
            exp = cartpole_zoh_step_real(spec.params, [v / Q for v in s_q20], u_q20 / Q)
            for a, b in zip(got, exp):
                self.assertLess(abs(a - b), 1e-4)

    def test_cartpole_best_linear_controller_certifies(self) -> None:
        bundle = load_plant_bundle("cartpole4d")
        step_f = plant_step_float("cartpole4d", bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        lin = fit_best_linear_controller(step_f, 4, 1, pf, float(bundle["c"]), [4.0], quantize_q411=False)
        self.assertLess(lin["worst_ratio"], 0.93)
        sys_lin = cartpole4d_loop(
            rho=(31, 5), eps=1073, actuator_error=F(1, 1024), use_clamp=False, linear_k_q20=lin["k_q20"]
        )
        cert = find_certificate_fast(sys_lin, backend="stdlib")
        self.assertEqual(explain_check(sys_lin, cert), [])


class TestMeasurementErrorAndDelay(unittest.TestCase):
    def test_measurement_error_injects_exact_sensor_disturbance_on_controller_only(self) -> None:
        bundle = load_plant_bundle("symplectic4d")
        step_f = plant_step_float("symplectic4d", bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        lin = fit_best_linear_controller(step_f, 4, 1, pf, float(bundle["c"]), [4.0], quantize_q411=False)
        delta = F(1, 1024)
        sys_me = harder_loop(
            "symplectic4d",
            controller_kind="linear",
            linear_k_q20=lin["k_q20"],
            sensor_error=delta,
            rho=(31, 5),
            eps_ratio=F(1, 64),
        )
        inp_ops = [op for op in sys_me.ops if op.kind == "inp"]
        self.assertEqual(len(inp_ops), 4)
        # Verify exact rational simulation: controller sees s + e while plant steps from true s.
        s0 = [F(1, 16), F(-1, 32), F(1, 16), F(-1, 16)]
        e0 = {k: delta for k, op in enumerate(sys_me.ops) if op.kind == "inp"}
        z = run_circuit(sys_me, s0, e0)
        got = [float(v) for v in next_state(sys_me, z)]
        s_meas = [float(v + delta) for v in s0]
        u_meas = [sum(w / Q * xm for w, xm in zip(row, s_meas)) for row in lin["k_q20"]]
        exp = step_f([float(v) for v in s0], u_meas)
        for a, b in zip(got, exp):
            self.assertAlmostEqual(a, b, places=10)

        cert = find_certificate_fast(sys_me, backend="stdlib")
        self.assertTrue(check(sys_me, cert))

    def test_excessive_measurement_error_fails_certification(self) -> None:
        bundle = load_plant_bundle("symplectic4d")
        step_f = plant_step_float("symplectic4d", bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        lin = fit_best_linear_controller(step_f, 4, 1, pf, float(bundle["c"]), [4.0], quantize_q411=False)
        # Persistent sensor noise cannot decay to eps = 0.
        sys_bad = harder_loop(
            "symplectic4d",
            controller_kind="linear",
            linear_k_q20=lin["k_q20"],
            sensor_error=F(1, 64),
            rho=(31, 5),
            eps_ratio=F(0),
        )
        with self.assertRaises(SearchFailure):
            find_certificate_fast(sys_bad, backend="stdlib")

    def test_one_step_delay_state_augmentation_exact_and_certifiable(self) -> None:
        info = build_delayed_lyapunov_and_linear("symplectic4d", delay_aware_linear=True)
        sys_d = harder_loop(
            "symplectic4d",
            controller_kind="linear",
            linear_k_q20=info["linear_fit"]["k_q20"],
            delay_one_step=True,
            delay_aware=True,
            p_override=info["p_aug"],
            c_override=info["c_aug"],
            rho=(31, 5),
            eps_ratio=F(1, 64),
        )
        self.assertEqual(sys_d.n, 5)
        # Verify exact 1-step delay semantics: s_{k+1} = f(s_k, u_buf_k), u_buf_{k+1} = K [s_k; u_buf_k].
        bundle = load_plant_bundle("symplectic4d")
        step_f = plant_step_float("symplectic4d", bundle["params"])
        s_aug = [F(1, 32), F(-1, 64), F(1, 32), F(-1, 32), F(1, 8)]
        z = run_circuit(sys_d, s_aug)
        nxt = [float(v) for v in next_state(sys_d, z)]
        exp_phys = step_f([float(v) for v in s_aug[:4]], [float(s_aug[4])])
        exp_u = sum(w / Q * float(x) for w, x in zip(info["linear_fit"]["k_q20"][0], s_aug))
        for a, b in zip(nxt[:4], exp_phys):
            self.assertAlmostEqual(a, b, places=10)
        self.assertAlmostEqual(nxt[4], exp_u, places=10)

        cert = find_certificate_fast(sys_d, backend="stdlib")
        self.assertTrue(check(sys_d, cert))


class TestUnknownMassAndLength(unittest.TestCase):
    def test_cartpole_mass_length_box_sound_outer_enclosure(self) -> None:
        ml = CartPoleMassLengthRange(m_cart_lo=0.95, m_cart_hi=1.05, m_pole_lo=0.08, m_pole_hi=0.12, length_lo=0.40, length_hi=0.60)
        bounds = ml.parameter_bounds()
        a0, a_lo, a_hi = bounds["alpha"]
        b0, b_lo, b_hi = bounds["beta"]
        g0, g_lo, g_hi = bounds["gamma"]

        # Check all 8 corners + 100 random interior (M, m, l) strictly inside outward dyadic bounds.
        rng = random.Random(2026)
        samples = [
            (mc, mp, lv)
            for mc in (ml.m_cart_lo, ml.m_cart_hi)
            for mp in (ml.m_pole_lo, ml.m_pole_hi)
            for lv in (ml.length_lo, ml.length_hi)
        ] + [
            (rng.uniform(ml.m_cart_lo, ml.m_cart_hi), rng.uniform(ml.m_pole_lo, ml.m_pole_hi), rng.uniform(ml.length_lo, ml.length_hi))
            for _ in range(100)
        ]
        for mc, mp, lv in samples:
            mt = mc + mp
            al = 1.0 / mt
            be = 1.0 / (lv * (4.0 / 3.0 - mp / mt))
            ga = (mp * lv) / mt
            self.assertLessEqual(float(a_lo), al)
            self.assertGreaterEqual(float(a_hi), al)
            self.assertLessEqual(float(b_lo), be)
            self.assertGreaterEqual(float(b_hi), be)
            self.assertLessEqual(float(g_lo), ga)
            self.assertGreaterEqual(float(g_hi), ga)

        # Verify circuit with concrete (da, db, dg) matches cartpole_exact_physics_step to < 1e-5!
        bundle = load_plant_bundle("cartpole4d")
        step_f = plant_step_float("cartpole4d", bundle["params"])
        pf = [[float(v) for v in r] for r in bundle["p"]]
        lin = fit_best_linear_controller(step_f, 4, 1, pf, float(bundle["c"]), [4.0], quantize_q411=False)
        sys_ml = cartpole_uncertain_mass_length_loop(
            ml, controller_kind="linear", linear_k_q20=lin["k_q20"], actuator_error=F(0), use_clamp=False
        )
        idx_map = {nm: k for k, nm in enumerate(sys_ml.register_names)}
        s0 = [F(1, 16), F(-1, 8), F(1, 16), F(-1, 8)]
        for mc, mp, lv in samples[:16]:
            mt = mc + mp
            al = F(int(round(1.0 / mt * Q)), Q)
            be = F(int(round(1.0 / (lv * (4.0 / 3.0 - mp / mt)) * Q)), Q)
            ga = F(int(round((mp * lv) / mt * Q)), Q)
            # Clamp to exact dyadic box endpoints (within 1 ULP).
            da = max(a_lo - a0, min(a_hi - a0, al - a0))
            db = max(b_lo - b0, min(b_hi - b0, be - b0))
            dg = max(g_lo - g0, min(g_hi - g0, ga - g0))
            z = run_circuit(sys_ml, s0, {idx_map["d_alpha"]: da, idx_map["d_beta"]: db, idx_map["d_gamma"]: dg})
            got = [float(v) for v in next_state(sys_ml, z)]
            u0 = sum(w / Q * float(x) for w, x in zip(lin["k_q20"][0], s0))
            exp = cartpole_exact_physics_step([float(v) for v in s0], u0, m_cart=mc, m_pole=mp, length=lv)
            for a, b in zip(got, exp):
                self.assertLess(abs(a - b), 2e-5)

    def test_cartpole_uncertain_mass_length_certifies_for_10pct_box(self) -> None:
        ml = CartPoleMassLengthRange(m_cart_lo=1.0, m_cart_hi=1.0, m_pole_lo=0.09, m_pole_hi=0.11, length_lo=0.45, length_hi=0.55)
        corners = [
            linearise(lambda s, u, mp=mp, lv=lv: list(cartpole_exact_physics_step(s, u[0], m_pole=mp, length=lv)), 4, 1)
            for mp in (ml.m_pole_lo, ml.m_pole_hi)
            for lv in (ml.length_lo, ml.length_hi)
        ]
        res = solve_robust_lmi(corners, rho=0.95)
        self.assertIsNotNone(res)
        assert res is not None
        p_rob, k_rob, _ = res
        inv_p = spd_inverse(cholesky(p_rob) or [])
        pk = [sum(inv_p[i][j] * k_rob[0][j] for j in range(4)) for i in range(4)]
        lv = min((0.18 ** 2) / inv_p[2][2], (3.5 ** 2) / sum(k_rob[0][i] * pk[i] for i in range(4)))
        p_int = [[int(round(v / lv * 4096)) for v in r] for r in p_rob]
        p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(4)] for i in range(4)]
        k_q20 = [[int(round(v * Q)) for v in r] for r in k_rob]
        sys_ml = cartpole_uncertain_mass_length_loop(
            ml,
            controller_kind="linear",
            linear_k_q20=k_q20,
            p_override=p_int,
            c_override=4096,
            rho=(31, 5),
            eps_ratio=F(1, 64),
            use_clamp=False,
        )
        cert = find_certificate_fast(sys_ml, backend="stdlib")
        self.assertTrue(check(sys_ml, cert))

    def test_invalid_mass_length_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CartPoleMassLengthRange(length_lo=0.6, length_hi=0.4).parameter_bounds()
        with self.assertRaises(ValueError):
            quadrotor6d_uncertain_mass_length_loop(mass_rel_err=0.95)

    def test_plant_step_float_matches_circuit_on_all_six_plants(self) -> None:
        for pname in ("cartpole4d", "symplectic4d", "lindblad2q4d", "quadrotor6d", "plaquette4q8d", "quadrotor3d12d"):
            bundle = load_plant_bundle(pname)
            step_f = plant_step_float(pname, bundle["params"])
            n, m = bundle["n"], bundle["m"]
            s0 = [F(1, 32) if i % 2 == 0 else F(-1, 64) for i in range(n)]
            k_q20 = [[(1 << 18) if (i + j) % 2 == 0 else -(1 << 17) for i in range(n)] for j in range(m)]
            sys_l = harder_loop(
                pname,
                controller_kind="linear",
                linear_k_q20=k_q20,
                use_clamp=False,
                actuator_error=F(0),
                sensor_error=F(0),
            )
            z = run_circuit(sys_l, s0)
            got = [float(v) for v in next_state(sys_l, z)]
            u0 = [sum(w / Q * float(x) for w, x in zip(row, s0)) for row in k_q20]
            exp = step_f([float(v) for v in s0], u0)
            self.assertEqual(len(exp), n)
            for a, b in zip(got, exp):
                self.assertAlmostEqual(a, b, places=10, msg=f"mismatch on {pname}")


if __name__ == "__main__":
    unittest.main()
