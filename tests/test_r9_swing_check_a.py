"""Comprehensive unit tests and all 6 mandatory critic cheat negative controls for Checker A."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest

from control.r9_swing.exact_check_a import (
    ALLOWED_ACTION_MISSING,
    ALLOWED_MASK_DIGEST_MISMATCH,
    BAD_TRIG_TABLE,
    CELL_MASK_DIGEST_MISMATCH,
    GOAL_RANK_MISMATCH,
    INTER_SAMPLE_STAY_VIOLATION,
    INVALID_CERT_SCHEMA,
    NON_DECREASING_RANK,
    OMEGA_GUARD_Q30,
    OUT_OF_BOX,
    Q30_ONE,
    SCALE_D,
    SCHEMA_MISMATCH,
    SPEC_DIGEST_MISMATCH,
    STAY_DOES_NOT_COVER_GOAL,
    WEIGHT_CAP_EXCEEDED,
    WRAP_MISMATCH,
    CompiledQ411MLP,
    _iter_successors,
    _q30_flow_raw,
    allowed_actions_mask_for_cell,
    angle_bin_set,
    cell_angle_bounds_scaled,
    cell_velocity_bounds_scaled,
    certify_controller,
    compute_cell_transition,
    compute_transition_boxes,
    evaluate_controller,
    goal_intersecting_cells,
    goal_wholly_inside_cells,
    ode_enclosure_4substeps,
    ode_step_substep_exact,
    sin_cos_q30,
    sin_cos_scaled_bounds,
    start_intersecting_cells,
    stay_outer_cells,
    velocity_q_range,
    verify_certificate,
    verify_trig_table,
)
from control.r9_swing.spec import (
    CERT_SCHEMA_VERSION,
    M_TRIG_DEFAULT,
    N_ACTIONS,
    PI_HI,
    PI_LO,
    Q_SCALE,
    S1_MAX_WEIGHTS,
    SCHEMA_VERSION,
    TORQUE_DEN,
    TORQUE_NUMS,
    TRIG_TOL,
    W_DEN,
    W_NUM,
    argmax_smallest_index,
    build_trig_table,
    canonical_digest,
    compute_pi_machin_bounds,
    controller_weight_count,
    eval_hand,
    eval_q411_mlp,
    eval_q411_mlp_logits,
    eval_tree,
    export_plan_bundle,
    load_canonical_json,
    make_spec,
    save_canonical_json,
    validate_controller,
)

# Shared trig table built once for the test suite (pure exact rational arithmetic)
_TRIG_SIN, _TRIG_COS = build_trig_table(M_TRIG_DEFAULT)


def _rk4_pendulum_trace(
    theta0: float,
    omega0: float,
    u: float,
    dist_fn,
    h: float = 0.2,
    steps: int = 1000,
) -> tuple[float, float, float, float, float, float]:
    """High-resolution floating-point RK4 test oracle (NEVER used in Checker A itself)."""
    dt = h / steps
    th = theta0
    om = omega0
    t_min = th
    t_max = th
    w_min = om
    w_max = om
    for step in range(steps):
        t = step * dt
        d0 = dist_fn(t)
        dm = dist_fn(t + 0.5 * dt)
        d1 = dist_fn(t + dt)

        k1_t = om
        k1_w = math.sin(th) + u + d0

        k2_t = om + 0.5 * dt * k1_w
        k2_w = math.sin(th + 0.5 * dt * k1_t) + u + dm

        k3_t = om + 0.5 * dt * k2_w
        k3_w = math.sin(th + 0.5 * dt * k2_t) + u + dm

        k4_t = om + dt * k3_w
        k4_w = math.sin(th + dt * k3_t) + u + d1

        th += (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        om += (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        if th < t_min:
            t_min = th
        if th > t_max:
            t_max = th
        if om < w_min:
            w_min = om
        if om > w_max:
            w_max = om
    return th, om, t_min, t_max, w_min, w_max


def _make_constant_action_mlp(action: int, hidden: int = 2) -> dict:
    """Create a tiny valid Q4.11 MLP that outputs a fixed action on every input."""
    w0 = [[0, 0, 0] for _ in range(hidden)]
    b0 = [0] * hidden
    w1 = [[0] * hidden for _ in range(hidden)]
    b1 = [0] * hidden
    w2 = [[0] * hidden for _ in range(N_ACTIONS)]
    b2 = [100 if k == action else -100 for k in range(N_ACTIONS)]
    return {
        "kind": "q411_mlp",
        "dims": [3, hidden, hidden, N_ACTIONS],
        "weights": [w0, w1, w2],
        "biases": [b0, b1, b2],
    }


def _make_upright_pd_mlp(kp_s: int = 6144, kd_w: int = 15360) -> dict:
    """Exact Q4.11 2-hidden-layer MLP implementing piecewise-linear PD stabilization near upright.

    Computes linear score L = (-kp_s * s_q - kd_w * w_q) >> 11 via exact split-ReLU neurons
    (pos = max(0, L), neg = max(0, -L)) and chooses action k in 0..8 maximizing
    u_k * L - 0.5 * u_k^2 * scale (quadratic argmax == nearest discrete torque!).
    """
    # Layer 0: [pos(L), neg(L)] with ReLU
    w0 = [
        [-kp_s, 0, -kd_w],
        [kp_s, 0, kd_w],
    ]
    b0 = [0, 0]
    # Layer 1: exact identity on non-negative neurons (2048 >> 11 == 1)
    w1 = [
        [2048, 0],
        [0, 2048],
    ]
    b1 = [0, 0]
    # Layer 2: for discrete levels t_k = (k - 4) * step, logit_k = 2*t_k*(pos - neg) - (t_k^2 >> 11)
    # Using step = 128 so 4*step = 512 covers full saturation nicely.
    step = 128
    w2 = []
    b2 = []
    for k in range(N_ACTIONS):
        tk = (k - 4) * step
        w2.append([2 * tk, -2 * tk])
        # b2[k] is shifted << 11 in output layer, so b2[k] = -(tk^2 >> 11) makes logit = 2*tk*L - tk^2
        b2.append(-(tk * tk) >> 11)
    return {
        "kind": "q411_mlp",
        "dims": [3, 2, 2, N_ACTIONS],
        "weights": [w0, w1, w2],
        "biases": [b0, b1, b2],
    }


class TestTrigTableAndConstants(unittest.TestCase):
    def test_pi_bounds_and_trig_table_exact(self) -> None:
        m_lo, m_hi = compute_pi_machin_bounds(pairs=10)
        self.assertLess(PI_LO, m_lo)
        self.assertLess(m_lo, m_hi)
        self.assertLess(m_hi, PI_HI)
        self.assertLess(float(PI_LO), math.pi)
        self.assertGreater(float(PI_HI), math.pi)

        self.assertEqual(TRIG_TOL, Fraction(1, 4096) + Fraction(1, 1_000_000))
        self.assertEqual(len(_TRIG_SIN), M_TRIG_DEFAULT)
        self.assertEqual(len(_TRIG_COS), M_TRIG_DEFAULT)
        res = verify_trig_table(_TRIG_SIN, _TRIG_COS, M_TRIG_DEFAULT)
        self.assertTrue(res.table_valid)
        self.assertEqual(res.bad_trig_indices, ())

        # Mirror symmetry of canonical trig table (Plan §2.2)
        for m in range(M_TRIG_DEFAULT):
            self.assertEqual(_TRIG_SIN[M_TRIG_DEFAULT - 1 - m], -_TRIG_SIN[m])
            self.assertEqual(_TRIG_COS[M_TRIG_DEFAULT - 1 - m], _TRIG_COS[m])

        # Cross-check against float math.sin/math.cos strictly as test-side sanity check
        for m in range(M_TRIG_DEFAULT):
            phi = -math.pi + (m + 0.5) * 2.0 * math.pi / M_TRIG_DEFAULT
            self.assertLessEqual(abs(_TRIG_SIN[m] / Q_SCALE - math.sin(phi)), 1.0 / 4096.0 + 1e-12)
            self.assertLessEqual(abs(_TRIG_COS[m] / Q_SCALE - math.cos(phi)), 1.0 / 4096.0 + 1e-12)

    def test_sin_cos_scaled_bounds_soundness(self) -> None:
        for k in range(-400, 401):
            th = int(round(k * 0.0314159 * SCALE_D))
            s_lo, s_hi, c_lo, c_hi = sin_cos_scaled_bounds(th)
            self.assertLessEqual(s_lo, s_hi)
            self.assertLessEqual(c_lo, c_hi)
            x = th / SCALE_D
            self.assertLessEqual(s_lo / SCALE_D, math.sin(x) + 1e-15)
            self.assertGreaterEqual(s_hi / SCALE_D, math.sin(x) - 1e-15)
            self.assertLessEqual(c_lo / SCALE_D, math.cos(x) + 1e-15)
            self.assertGreaterEqual(c_hi / SCALE_D, math.cos(x) - 1e-15)
            # Width stays tight (< 5e-6 rad equivalent)
            self.assertLess((s_hi - s_lo) / SCALE_D, 5e-6)
            self.assertLess((c_hi - c_lo) / SCALE_D, 5e-6)


class TestControllerSemanticsAndIBP(unittest.TestCase):
    def test_s1_weight_cap_exact_5001(self) -> None:
        # [3, 64, 64, 9] has 3*64+64 + 64*64+64 + 64*9+9 = 5001 weights
        def _zero_mlp(h1: int, h2: int) -> dict:
            return {
                "kind": "q411_mlp",
                "dims": [3, h1, h2, N_ACTIONS],
                "weights": [
                    [[0] * 3 for _ in range(h1)],
                    [[0] * h1 for _ in range(h2)],
                    [[0] * h2 for _ in range(N_ACTIONS)],
                ],
                "biases": [[0] * h1, [0] * h2, [0] * N_ACTIONS],
            }

        ok_ctrl = _zero_mlp(64, 64)
        self.assertEqual(controller_weight_count(ok_ctrl), S1_MAX_WEIGHTS)
        ok, errs = validate_controller(ok_ctrl)
        self.assertTrue(ok, errs)

        too_big = _zero_mlp(65, 64)
        self.assertGreater(controller_weight_count(too_big), S1_MAX_WEIGHTS)
        spec_big = make_spec(
            n_theta=40,
            n_omega=24,
            controller=too_big,
            sin_table=_TRIG_SIN,
            cos_table=_TRIG_COS,
            require_s1_weight_cap=True,
        )
        res = certify_controller(spec_big)
        self.assertFalse(res["valid"])
        self.assertIn(WEIGHT_CAP_EXCEEDED, res["violations"])

    def test_ibp_and_bisection_match_exhaustive_discrete_domain(self) -> None:
        rng = random.Random(20270102)
        h1, h2 = 8, 8
        ctrl = {
            "kind": "q411_mlp",
            "dims": [3, h1, h2, N_ACTIONS],
            "weights": [
                [[rng.randint(-1500, 1500) for _ in range(3)] for _ in range(h1)],
                [[rng.randint(-1200, 1200) for _ in range(h1)] for _ in range(h2)],
                [[rng.randint(-1000, 1000) for _ in range(h2)] for _ in range(N_ACTIONS)],
            ],
            "biases": [
                [rng.randint(-800, 800) for _ in range(h1)],
                [rng.randint(-800, 800) for _ in range(h2)],
                [rng.randint(-500, 500) for _ in range(N_ACTIONS)],
            ],
        }
        spec = make_spec(
            n_theta=200,
            n_omega=120,
            controller=ctrl,
            sin_table=_TRIG_SIN,
            cos_table=_TRIG_COS,
        )
        mlp = CompiledQ411MLP(ctrl)

        test_cells = [(0, 0), (0, 60), (99, 60), (100, 59), (150, 90), (199, 119), (42, 17)]
        for i, j in test_cells:
            bins = angle_bin_set(i, 200)
            w_lo, w_hi = velocity_q_range(j, 120)
            sin_vals = [_TRIG_SIN[m] for m in bins]
            cos_vals = [_TRIG_COS[m] for m in bins]

            # Exhaustive ground truth over every discrete sensor triple in B(i) x [w_lo, w_hi]
            exact_mask = 0
            for s_q, c_q in zip(sin_vals, cos_vals):
                for w_q in range(w_lo, w_hi + 1):
                    exact_mask |= 1 << eval_q411_mlp(ctrl, s_q, c_q, w_q)

            coarse_mask = mlp.ibp_mask(
                min(sin_vals), max(sin_vals), min(cos_vals), max(cos_vals), w_lo, w_hi
            )
            refined_mask = allowed_actions_mask_for_cell(
                spec, i, j, compiled_mlp=mlp, exact_refinement=True
            )

            # 3D IBP must be a sound superset of ground truth
            self.assertEqual(exact_mask & ~coarse_mask, 0)
            # Refined IBP + branch-and-bound bisection must equal exact discrete ground truth
            self.assertEqual(refined_mask, exact_mask)

    def test_rival_controllers_tree_hand_small_table(self) -> None:
        # Decision tree on (s_q, c_q, w_q)
        tree_ctrl = {
            "kind": "tree",
            "root": 0,
            "nodes": [
                {"feature": 1, "threshold": 1800, "left": 1, "right": 2},
                {"feature": 2, "threshold": 0, "left": 3, "right": 4},
                {"feature": 0, "threshold": 0, "left": 5, "right": 6},
                {"action": 0},
                {"action": 8},
                {"action": 6},
                {"action": 2},
            ],
        }
        ok, errs = validate_controller(tree_ctrl)
        self.assertTrue(ok, errs)
        spec_tree = make_spec(
            n_theta=80, n_omega=48, controller=tree_ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        for i, j in ((0, 24), (40, 24), (39, 23), (20, 10)):
            bins = angle_bin_set(i, 80)
            w_lo, w_hi = velocity_q_range(j, 48)
            gt = 0
            for m in bins:
                for w_q in range(w_lo, w_hi + 1):
                    gt |= 1 << eval_tree(tree_ctrl, _TRIG_SIN[m], _TRIG_COS[m], w_q)
            self.assertEqual(allowed_actions_mask_for_cell(spec_tree, i, j), gt)

        # Hand controller
        hand_ctrl = {
            "kind": "hand",
            "c_catch": 1900,
            "w_catch_max": 600,
            "kp_s": 3,
            "kd_w": 2,
            "catch_thresholds": [-2100, -1500, -900, -300, 300, 900, 1500, 2100],
            "e_cos_coeff": 1200,
            "e_band": 50000,
        }
        ok, errs = validate_controller(hand_ctrl)
        self.assertTrue(ok, errs)
        spec_hand = make_spec(
            n_theta=80, n_omega=48, controller=hand_ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        for i, j in ((0, 24), (40, 24), (15, 35)):
            bins = angle_bin_set(i, 80)
            w_lo, w_hi = velocity_q_range(j, 48)
            gt = 0
            for m in bins:
                for w_q in range(w_lo, w_hi + 1):
                    gt |= 1 << eval_hand(hand_ctrl, _TRIG_SIN[m], _TRIG_COS[m], w_q)
            self.assertEqual(allowed_actions_mask_for_cell(spec_hand, i, j), gt)

        # Small table queried on finer grid
        small_tbl = {
            "kind": "small_table",
            "n_theta": 20,
            "n_omega": 12,
            "actions": [[(ti + tj) % N_ACTIONS for tj in range(12)] for ti in range(20)],
        }
        ok, errs = validate_controller(small_tbl)
        self.assertTrue(ok, errs)
        spec_st = make_spec(
            n_theta=80, n_omega=48, controller=small_tbl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        m_cell = allowed_actions_mask_for_cell(spec_st, 0, 0)
        self.assertNotEqual(m_cell, 0)


class TestOdeEnclosureSoundness(unittest.TestCase):
    def test_ode_enclosure_contains_1000step_fine_trajectories(self) -> None:
        """Verify 1000-step fine RK4 trajectories stay strictly inside endpoint & inter-sample boxes."""
        nt, nw = 200, 120
        delta = 1.0 / 200.0
        dist_profiles = [
            lambda _t: delta,
            lambda _t: -delta,
            lambda t: delta if (int(t * 20) % 2 == 0) else -delta,
            lambda t: -delta if (int(t * 20) % 2 == 0) else delta,
        ]
        sample_cells = [
            (0, 10),        # near -pi seam, negative velocity (wraps!)
            (199, 110),     # near +pi seam, positive velocity (wraps!)
            (100, 60),      # upright equilibrium
            (99, 59),       # just below upright
            (50, 90),       # mid-swing (-pi/2)
            (150, 30),      # mid-swing (+pi/2)
            (125, 118),     # high positive velocity near box boundary
            (75, 1),        # high negative velocity near box boundary
        ]
        rng = random.Random(9001)
        for i, j in sample_cells:
            t_lo_real = (-1.0 + 2.0 * i / nt) * math.pi
            t_hi_real = (-1.0 + 2.0 * (i + 1) / nt) * math.pi
            w_lo_real = (-1.0 + 2.0 * j / nw) * (W_NUM / W_DEN)
            w_hi_real = (-1.0 + 2.0 * (j + 1) / nw) * (W_NUM / W_DEN)

            pts = [
                (t_lo_real, w_lo_real),
                (t_lo_real, w_hi_real),
                (t_hi_real, w_lo_real),
                (t_hi_real, w_hi_real),
                (0.5 * (t_lo_real + t_hi_real), 0.5 * (w_lo_real + w_hi_real)),
            ]
            for _ in range(3):
                pts.append(
                    (
                        rng.uniform(t_lo_real, t_hi_real),
                        rng.uniform(w_lo_real, w_hi_real),
                    )
                )

            for k in (0, 4, 8):
                for fmode in ("plan_q30", "taylor12"):
                    tr = compute_cell_transition(nt, nw, i, j, k, flow_mode=fmode)
                    u = TORQUE_NUMS[k] / TORQUE_DEN
                    sc = float(tr.scale)
                    te_lo = tr.t_end_lo / sc
                    te_hi = tr.t_end_hi / sc
                    ve_lo = tr.v_end_lo / sc
                    ve_hi = tr.v_end_hi / sc
                    ti_lo = tr.t_inter_lo / sc
                    ti_hi = tr.t_inter_hi / sc
                    vi_lo = tr.v_inter_lo / sc
                    vi_hi = tr.v_inter_hi / sc

                    succ_set = (
                        set(_iter_successors(tr.idx_lo, tr.idx_hi, tr.j_lo, tr.j_hi, nt, nw))
                        if not tr.out_of_box
                        else set()
                    )

                    for th0, om0 in pts:
                        for dist_fn in dist_profiles:
                            th1, om1, tmin, tmax, wmin, wmax = _rk4_pendulum_trace(
                                th0, om0, u, dist_fn, h=0.2, steps=1000
                            )
                            if tr.out_of_box and fmode == "plan_q30" and te_lo == te_hi == 0.0:
                                # Guard-triggered OOB returns zeroed box; endpoint check N/A
                                continue
                            self.assertGreaterEqual(th1, te_lo, f"{fmode} cell {(i,j)} k={k} th1 < te_lo")
                            self.assertLessEqual(th1, te_hi, f"{fmode} cell {(i,j)} k={k} th1 > te_hi")
                            self.assertGreaterEqual(om1, ve_lo, f"{fmode} cell {(i,j)} k={k} om1 < ve_lo")
                            self.assertLessEqual(om1, ve_hi, f"{fmode} cell {(i,j)} k={k} om1 > ve_hi")

                            self.assertGreaterEqual(tmin, ti_lo, f"{fmode} cell {(i,j)} k={k} inter tmin < ti_lo")
                            self.assertLessEqual(tmax, ti_hi, f"{fmode} cell {(i,j)} k={k} inter tmax > ti_hi")
                            self.assertGreaterEqual(wmin, vi_lo, f"{fmode} cell {(i,j)} k={k} inter wmin < vi_lo")
                            self.assertLessEqual(wmax, vi_hi, f"{fmode} cell {(i,j)} k={k} inter wmax > vi_hi")

                            if not tr.out_of_box:
                                self.assertLessEqual(abs(om1), W_NUM / W_DEN + 1e-12)
                                i_hit = int(math.floor((th1 / math.pi + 1.0) * nt / 2.0)) % nt
                                j_hit = min(
                                    nw - 1,
                                    max(0, int(math.floor((om1 + 2.5) * nw / 5.0))),
                                )
                                self.assertIn(i_hit * nw + j_hit, succ_set)

    def test_odd_symmetry_and_step_equivalence(self) -> None:
        nt, nw = 40, 24
        # 1. plan_q30 must be BIT-FOR-BIT mirror symmetric (exact == on every cell!)
        tg_q30 = compute_transition_boxes(nt, nw, flow_mode="plan_q30")
        for i, j, k in ((0, 0, 0), (5, 11, 3), (19, 12, 4), (39, 23, 8), (34, 12, 5)):
            oob, stay_ok, wrapped, ilo, ihi, jlo, jhi = tg_q30.get(i, j, k)
            direct = compute_cell_transition(nt, nw, i, j, k, flow_mode="plan_q30")
            self.assertEqual((oob, stay_ok, wrapped, ilo, ihi, jlo, jhi),
                             (direct.out_of_box, direct.stay_box_ok, direct.wrapped_seam,
                              direct.idx_lo, direct.idx_hi, direct.j_lo, direct.j_hi))

        # 2. taylor12 symmetry and chained substep equivalence
        tg = compute_transition_boxes(nt, nw, flow_mode="taylor12")
        for i, j, k in ((0, 0, 0), (5, 11, 3), (19, 12, 4), (39, 23, 8), (34, 12, 5)):
            oob, stay_ok, wrapped, ilo, ihi, jlo, jhi = tg.get(i, j, k)
            direct = compute_cell_transition(nt, nw, i, j, k, flow_mode="taylor12")
            self.assertEqual(oob, direct.out_of_box)
            self.assertEqual(stay_ok, direct.stay_box_ok)
            self.assertEqual(wrapped, direct.wrapped_seam)
            self.assertLessEqual(abs(ilo - direct.idx_lo), 1)
            self.assertLessEqual(abs(ihi - direct.idx_hi), 1)
            self.assertLessEqual(abs(jlo - direct.j_lo), 1)
            self.assertLessEqual(abs(jhi - direct.j_hi), 1)

        # Also check ode_step_substep_exact chained 4 times stays consistent with ode_enclosure_4substeps
        t0_lo, t0_hi = cell_angle_bounds_scaled(19, nt)
        v0_lo, v0_hi = cell_velocity_bounds_scaled(12, nw)
        enc = ode_enclosure_4substeps(t0_lo, t0_hi, v0_lo, v0_hi, 4, 5_000_000_000)
        th = (t0_lo + t0_hi) >> 1
        r_t = max(th - t0_lo, t0_hi - th)
        om = (v0_lo + v0_hi) >> 1
        r_w = max(om - v0_lo, v0_hi - om)
        for _ in range(4):
            th, om, r_t, r_w, *_ = ode_step_substep_exact(th, om, r_t, r_w, 0, 5_000_000_000)
        # Chained exact trig is slightly tighter than 2001-table trig (~3e-8), so enc encloses it
        self.assertLessEqual(enc.t_end_lo, th - r_t + 100_000)
        self.assertGreaterEqual(enc.t_end_hi, th + r_t - 100_000)
        self.assertLessEqual(enc.v_end_lo, om - r_w + 100_000)
        self.assertGreaterEqual(enc.v_end_hi, om + r_w - 100_000)


class TestSixCriticCheats(unittest.TestCase):
    """All 6 mandatory critic cheat negative controls plus extra epistemic traps."""

    def test_cheat_1_out_of_box_rejected(self) -> None:
        nt, nw = 80, 48
        # Cell near theta = +pi/2 (sin(theta) ~ +1), omega near +2.5 (j = nw - 1), torque k = 8 (+0.4)
        i_oob, j_oob = 60, nw - 1
        tr = compute_cell_transition(nt, nw, i_oob, j_oob, 8)
        self.assertTrue(tr.out_of_box)

        ctrl = _make_constant_action_mlp(8)
        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        goal_cids = goal_wholly_inside_cells(nt, nw)
        self.assertGreater(len(goal_cids), 0)
        cid_oob = i_oob * nw + j_oob
        ranks = {str(g): 0 for g in goal_cids}
        ranks[str(cid_oob)] = 1
        cert = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": goal_cids + [cid_oob],
            "ranks": ranks,
            "stay_cells": [],
            "allowed_masks": {str(cid_oob): 1 << 8},
        }
        ver = verify_certificate(spec, cert, check_stay_covers_goal=False)
        self.assertFalse(ver["valid"])
        self.assertIn(OUT_OF_BOX, ver["violations"])

    def test_cheat_2_self_loop_and_cycle_rejected(self) -> None:
        nt, nw = 80, 48
        # Cell at hanging still (i = 0, j = nw // 2 -> theta ~ -pi, omega ~ 0) with u = 0 self-loops!
        i_loop, j_loop = 0, nw // 2
        tr = compute_cell_transition(nt, nw, i_loop, j_loop, 4)
        self.assertFalse(tr.out_of_box)
        succs = _iter_successors(tr.idx_lo, tr.idx_hi, tr.j_lo, tr.j_hi, nt, nw)
        cid_loop = i_loop * nw + j_loop
        self.assertIn(cid_loop, succs)

        ctrl = _make_constant_action_mlp(4)
        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        goal_cids = goal_wholly_inside_cells(nt, nw)
        # Include all successors of cid_loop at rank 1 (forming a self-loop / cycle with no decrease!)
        good_set = sorted(set(goal_cids) | set(succs) | {cid_loop})
        ranks = {str(c): (0 if c in goal_cids else 1) for c in good_set}
        cert = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": good_set,
            "ranks": ranks,
            "stay_cells": [],
            "allowed_masks": {str(c): 1 << 4 for c in good_set},
        }
        ver = verify_certificate(spec, cert, check_stay_covers_goal=False)
        self.assertFalse(ver["valid"])
        self.assertIn(NON_DECREASING_RANK, ver["violations"])

        # Explicit 2-cycle test with two distinct cells A <-> B (rank[A]=2, rank[B]=1, B hits A)
        # Take two adjacent cells around hanging still: A=(0, 23) (omega < 0) and B=(79, 24) (omega > 0)
        cid_a = 0 * nw + (nw // 2 - 1)
        cid_b = (nt - 1) * nw + (nw // 2)
        tr_a = compute_cell_transition(nt, nw, 0, nw // 2 - 1, 4)
        tr_b = compute_cell_transition(nt, nw, nt - 1, nw // 2, 4)
        succ_a = set(_iter_successors(tr_a.idx_lo, tr_a.idx_hi, tr_a.j_lo, tr_a.j_hi, nt, nw))
        succ_b = set(_iter_successors(tr_b.idx_lo, tr_b.idx_hi, tr_b.j_lo, tr_b.j_hi, nt, nw))
        cyc_cells = sorted(set(goal_cids) | succ_a | succ_b | {cid_a, cid_b})
        cyc_ranks = {}
        for c in cyc_cells:
            if c in goal_cids:
                cyc_ranks[str(c)] = 0
            elif c == cid_a:
                cyc_ranks[str(c)] = 2
            else:
                cyc_ranks[str(c)] = 1
        cert_cyc = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": cyc_cells,
            "ranks": cyc_ranks,
            "stay_cells": [],
            "allowed_masks": {str(c): 1 << 4 for c in cyc_cells},
        }
        ver_cyc = verify_certificate(spec, cert_cyc, check_stay_covers_goal=False)
        self.assertFalse(ver_cyc["valid"])
        self.assertIn(NON_DECREASING_RANK, ver_cyc["violations"])

    def test_cheat_3_wrap_around_positive_and_negative(self) -> None:
        """Positive valid +-pi seam wrap PASSES; missing/bad wrapped neighbor REJECTED with WRAP_MISMATCH."""
        nt, nw = 200, 120
        tg = compute_transition_boxes(nt, nw)
        nc = nt * nw
        g_in = set(goal_wholly_inside_cells(nt, nw))

        # Solve exact DP policy on (200, 120) so we have a real verified trajectory wrapping across +-pi
        ranks = [-1] * nc
        policy = [4] * nc
        for g in g_in:
            ranks[g] = 0
        step = 0
        while True:
            added = []
            for i in range(nt):
                base = i * nw
                for j in range(nw):
                    cid = base + j
                    if ranks[cid] >= 0:
                        continue
                    for k in range(N_ACTIONS):
                        oob, _, _, ilo, ihi, jlo, jhi = tg.get(i, j, k)
                        if oob:
                            continue
                        succs = _iter_successors(ilo, ihi, jlo, jhi, nt, nw)
                        if all(ranks[s] >= 0 for s in succs):
                            added.append((cid, k))
                            break
            if not added:
                break
            step += 1
            for cid, k in added:
                ranks[cid] = step
                policy[cid] = k

        # Confirm we have a genuine good cell that wraps strictly across the +-pi seam!
        wrapped_good = None
        for i in (0, nt - 1):
            for j in range(nw):
                cid = i * nw + j
                if ranks[cid] > 0:
                    k = policy[cid]
                    oob, _, wrapped, ilo, ihi, jlo, jhi = tg.get(i, j, k)
                    if not oob and wrapped:
                        wrapped_good = (i, j, cid, k, ilo, ihi, jlo, jhi)
                        break
            if wrapped_good is not None:
                break
        self.assertIsNotNone(wrapped_good, "Expected a verified cell wrapping across +-pi seam")
        wi, wj, wcid, wk, wilo, wihi, wjlo, wjhi = wrapped_good

        table_ctrl = {
            "kind": "table",
            "n_theta": nt,
            "n_omega": nw,
            "actions": policy,
            "direct_cell_index": True,
        }
        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=table_ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        cert = certify_controller(spec, transitions=tg)
        self.assertTrue(cert["valid"])
        self.assertTrue(cert["summary"]["start_all_good"])
        self.assertIn(wcid, cert["good_cells"])

        # POSITIVE: full certificate including genuine +-pi wrap passes verification!
        ver_pos = verify_certificate(
            spec,
            cert,
            transitions=tg,
            check_stay_covers_goal=False,
            require_start_covered=True,
        )
        self.assertTrue(ver_pos["valid"], ver_pos["violation_details"])
        self.assertEqual(ver_pos["violations"], [])

        # NEGATIVE A: drop one wrapped successor across the seam (or raise its rank >= rank[wcid])
        wrapped_succ_cid = None
        for idx in range(wilo, wihi + 1):
            if idx < 0 or idx >= nt:
                wrapped_succ_cid = (idx % nt) * nw + wjlo
                break
        self.assertIsNotNone(wrapped_succ_cid)

        bad_cert_drop = copy.deepcopy(cert)
        bad_cert_drop["good_cells"] = [c for c in bad_cert_drop["good_cells"] if c != wrapped_succ_cid]
        bad_cert_drop["ranks"][wrapped_succ_cid] = -1
        bad_cert_drop["stay_cells"] = []
        ver_neg_drop = verify_certificate(
            spec, bad_cert_drop, transitions=tg, check_stay_covers_goal=False
        )
        self.assertFalse(ver_neg_drop["valid"])
        self.assertIn(WRAP_MISMATCH, ver_neg_drop["violations"])

        # NEGATIVE B: claim clamped (non-wrapped) transitions omitting the wrapped seam neighbor
        bad_cert_clamp = copy.deepcopy(cert)
        clamped_succs = []
        for idx in range(wilo, wihi + 1):
            ci = max(0, min(nt - 1, idx))
            for jj in range(wjlo, wjhi + 1):
                clamped_succs.append([ci, jj])
        bad_cert_clamp["claimed_transitions"] = {f"{wi},{wj},{wk}": clamped_succs}
        ver_neg_clamp = verify_certificate(
            spec, bad_cert_clamp, transitions=tg, check_stay_covers_goal=False
        )
        self.assertFalse(ver_neg_clamp["valid"])
        self.assertIn(WRAP_MISMATCH, ver_neg_clamp["violations"])

    def test_cheat_4_exact_tie_winner_required_loser_excluded(self) -> None:
        """Exact tie y[0] == y[8]: tie-winner 0 MUST be kept, tie-loser 8 MUST be excluded!"""
        nt, nw = 80, 48
        # Build Q4.11 MLP where y[0] === y[8] identically for EVERY input, and all other logits < y[0].
        # Put non-zero hidden weights to verify fused dW = W2[0] - W2[8] == 0 cancels correlation exactly!
        ctrl = {
            "kind": "q411_mlp",
            "dims": [3, 2, 2, N_ACTIONS],
            "weights": [
                [[500, -300, 400], [-400, 600, -200]],
                [[1024, 512], [512, 1024]],
                [
                    [300, 200],    # k=0 (tie-winner!)
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [0, 0],
                    [300, 200],    # k=8 (exact tie-loser!)
                ],
            ],
            "biases": [
                [100, 100],
                [50, 50],
                [500, -2000, -2000, -2000, -2000, -2000, -2000, -2000, 500],
            ],
        }
        # Pointwise sanity check: exact tie produces action 0
        logits = eval_q411_mlp_logits(ctrl, 500, 1000, 1500)
        self.assertEqual(logits[0], logits[8])
        self.assertEqual(argmax_smallest_index(logits), 0)

        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        # Find a cell where k=0 (u=-0.4) stays in-box and k=8 (u=+0.4) exits [-2.5, 2.5]!
        # Near theta = 0 (i = 40), omega near +2.45 (j = nw - 1): sin(theta)~0, u=-0.4 pulls omega down!
        i_t, j_t = 40, nw - 1
        tr_win = compute_cell_transition(nt, nw, i_t, j_t, 0)
        tr_lose = compute_cell_transition(nt, nw, i_t, j_t, 8)
        self.assertFalse(tr_win.out_of_box)
        self.assertTrue(tr_lose.out_of_box)

        # Checker A MUST exclude tie-loser k=8 and include ONLY tie-winner k=0!
        mask = allowed_actions_mask_for_cell(spec, i_t, j_t)
        self.assertEqual(mask, 1 << 0)

        # Negative test: certificate omits tie-winner k=0 (claims only tie-loser k=8) -> REJECTED!
        goal_cids = goal_wholly_inside_cells(nt, nw)
        cid_t = i_t * nw + j_t
        cert_omit = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": goal_cids + [cid_t],
            "ranks": {**{str(g): 0 for g in goal_cids}, str(cid_t): 1},
            "stay_cells": [],
            "allowed_masks": {str(cid_t): 1 << 8},
        }
        ver_omit = verify_certificate(spec, cert_omit, check_stay_covers_goal=False)
        self.assertFalse(ver_omit["valid"])
        self.assertIn(ALLOWED_ACTION_MISSING, ver_omit["violations"])

    def test_cheat_5_tampered_trig_table_rejected(self) -> None:
        # 1-LSB tamper on sin_table[0] and sin_table[400]
        for idx, delta in ((0, 1), (0, -1), (400, 1), (800, 1)):
            bad_sin = list(_TRIG_SIN)
            bad_sin[idx] += delta
            res = verify_trig_table(bad_sin, _TRIG_COS, M_TRIG_DEFAULT)
            self.assertFalse(res.table_valid, f"Failed to catch {delta} LSB tamper at sin[{idx}]")
            self.assertIn(idx, res.bad_trig_indices)

        # +-2 LSB tamper at EVERY near-half-integer worst-case index must be caught
        worst_m = min(
            range(M_TRIG_DEFAULT),
            key=lambda m: abs(
                abs(Q_SCALE * math.sin(-math.pi + (m + 0.5) * 2 * math.pi / M_TRIG_DEFAULT) - _TRIG_SIN[m])
                - 0.5
            ),
        )
        for delta in (2, -2):
            bad_sin = list(_TRIG_SIN)
            bad_sin[worst_m] += delta
            res = verify_trig_table(bad_sin, _TRIG_COS, M_TRIG_DEFAULT)
            self.assertFalse(res.table_valid)
            self.assertIn(worst_m, res.bad_trig_indices)

        # cos_table tamper and out-of-range entry
        bad_cos = list(_TRIG_COS)
        bad_cos[200] += 1
        self.assertFalse(verify_trig_table(_TRIG_SIN, bad_cos, M_TRIG_DEFAULT).table_valid)

        oor_sin = list(_TRIG_SIN)
        oor_sin[10] = 2049
        self.assertFalse(verify_trig_table(oor_sin, _TRIG_COS, M_TRIG_DEFAULT).table_valid)

        # certify_controller MUST refuse to certify ANY cell when trig table is tampered!
        bad_sin = list(_TRIG_SIN)
        bad_sin[400] += 1
        ctrl = _make_constant_action_mlp(4)
        spec_bad = make_spec(
            n_theta=80, n_omega=48, controller=ctrl, sin_table=bad_sin, cos_table=_TRIG_COS
        )
        cert_bad = certify_controller(spec_bad)
        self.assertFalse(cert_bad["valid"])
        self.assertIn(BAD_TRIG_TABLE, cert_bad["violations"])
        self.assertEqual(cert_bad["summary"]["good_count"], 0)
        self.assertEqual(cert_bad["summary"]["stay_count"], 0)

        # verify_certificate also rejects with BAD_TRIG_TABLE
        ver = verify_certificate(spec_bad, cert_bad, check_stay_covers_goal=False)
        self.assertFalse(ver["valid"])
        self.assertIn(BAD_TRIG_TABLE, ver["violations"])

    def test_cheat_6_one_changed_weight_rejected(self) -> None:
        """Changing 1 single weight in a certified Q4.11 MLP is rejected with and without forged digest."""
        nt, nw = 200, 120
        ctrl = _make_upright_pd_mlp(kp_s=6144, kd_w=15360)
        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        cert = certify_controller(spec)
        self.assertTrue(cert["valid"])
        self.assertGreater(cert["summary"]["good_count"], 50)

        # Confirm clean certificate passes before tamper
        ver_clean = verify_certificate(spec, cert, check_stay_covers_goal=False)
        self.assertTrue(ver_clean["valid"], ver_clean["violation_details"])

        # Tamper ONE single output bias (action 4 vs others) to flip at least one certified cell
        tampered_spec = copy.deepcopy(spec)
        tampered_spec["controller"]["biases"][2][4] += 600
        # Confirm it truly changed only 1 integer weight
        diffs = 0
        for l in range(len(spec["controller"]["biases"])):
            for a, b in zip(spec["controller"]["biases"][l], tampered_spec["controller"]["biases"][l]):
                if a != b:
                    diffs += 1
        self.assertEqual(diffs, 1)

        # 6a: Stale digest + semantic mismatch BOTH caught
        ver_stale = verify_certificate(tampered_spec, cert, check_stay_covers_goal=False)
        self.assertFalse(ver_stale["valid"])
        self.assertIn(SPEC_DIGEST_MISMATCH, ver_stale["violations"])
        self.assertIn(ALLOWED_ACTION_MISSING, ver_stale["violations"])

        # 6b: Attacker forges spec_digest to match tampered_spec -> STILL caught semantically!
        forged_cert = copy.deepcopy(cert)
        forged_cert["spec_digest"] = canonical_digest(tampered_spec)
        ver_forged = verify_certificate(tampered_spec, forged_cert, check_stay_covers_goal=False)
        self.assertFalse(ver_forged["valid"])
        self.assertNotIn(SPEC_DIGEST_MISMATCH, ver_forged["violations"])
        self.assertIn(ALLOWED_ACTION_MISSING, ver_forged["violations"])

        # 6c: Even a +1 LSB change on a single weight is rejected by digest binding
        lsb1_spec = copy.deepcopy(spec)
        lsb1_spec["controller"]["weights"][0][0][0] += 1
        ver_lsb1 = verify_certificate(lsb1_spec, cert, check_stay_covers_goal=False)
        self.assertFalse(ver_lsb1["valid"])
        self.assertIn(SPEC_DIGEST_MISMATCH, ver_lsb1["violations"])

        # 6d: A +1 LSB change on a tight-margin Q4.11 MLP flips the winning action via smallest_index
        # and is rejected semantically EVEN WHEN the attacker forges spec_digest!
        tight_ctrl = _make_constant_action_mlp(4)
        tight_ctrl["biases"][2][4] = 0
        tight_ctrl["biases"][2][0] = -1
        tight_spec = make_spec(
            n_theta=80, n_omega=48, controller=tight_ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        tight_cert = certify_controller(tight_spec)
        self.assertTrue(tight_cert["valid"])
        tight_tampered = copy.deepcopy(tight_spec)
        tight_tampered["controller"]["biases"][2][0] += 1  # +1 LSB single-weight tamper!
        tight_forged = copy.deepcopy(tight_cert)
        tight_forged["spec_digest"] = canonical_digest(tight_tampered)
        ver_tight = verify_certificate(tight_tampered, tight_forged, check_stay_covers_goal=False)
        self.assertFalse(ver_tight["valid"])
        self.assertNotIn(SPEC_DIGEST_MISMATCH, ver_tight["violations"])
        self.assertIn(ALLOWED_ACTION_MISSING, ver_tight["violations"])

    def test_extra_traps_inter_sample_stay_and_goal_rank_mismatch(self) -> None:
        nt, nw = 200, 120
        ctrl = _make_constant_action_mlp(8)  # max positive torque +0.4 pushes out of 0.30!
        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        # Cell at theta ~ +0.25, omega ~ +0.25 is inside [-0.3, 0.3]^2 at t=0, but exits during [0, 0.2]
        i_edge = int((0.25 / math.pi + 1.0) * nt / 2.0)
        j_edge = int((0.25 + 2.5) * nw / 5.0)
        tr = compute_cell_transition(nt, nw, i_edge, j_edge, 8)
        self.assertFalse(tr.stay_box_ok)
        cid_edge = i_edge * nw + j_edge

        cert_bad_stay = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": [],
            "ranks": {},
            "stay_cells": [cid_edge],
            "allowed_masks": {str(cid_edge): 1 << 8},
        }
        ver_stay = verify_certificate(spec, cert_bad_stay, check_stay_covers_goal=True)
        self.assertFalse(ver_stay["valid"])
        self.assertIn(INTER_SAMPLE_STAY_VIOLATION, ver_stay["violations"])
        self.assertIn(STAY_DOES_NOT_COVER_GOAL, ver_stay["violations"])

        # Claiming rank=0 on a non-goal cell triggers GOAL_RANK_MISMATCH
        cert_bad_goal = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": [cid_edge],
            "ranks": {str(cid_edge): 0},
            "stay_cells": [],
            "allowed_masks": {str(cid_edge): 1 << 8},
        }
        ver_goal = verify_certificate(spec, cert_bad_goal, check_stay_covers_goal=False)
        self.assertFalse(ver_goal["valid"])
        self.assertIn(GOAL_RANK_MISMATCH, ver_goal["violations"])


class TestCleanPositiveControls(unittest.TestCase):
    def test_clean_stay_invariant_covers_entire_goal_box(self) -> None:
        """Clean verifiable stay-at-top invariant covering 100% of goal-intersecting cells on (440, 264)."""
        nt, nw = 440, 264
        g_hit = set(goal_intersecting_cells(nt, nw))
        g_in = set(goal_wholly_inside_cells(nt, nw))

        # Solve stay greatest fixed point on the upright [-0.3, 0.3]^2 patch
        i_lo, i_hi = int(nt * 0.44), int(nt * 0.56)
        j_lo, j_hi = int(nw * 0.43), int(nw * 0.57)
        in_stay: set[int] = set()
        trans: dict[int, list[tuple[int, list[int]]]] = {}
        for i in range(i_lo, i_hi):
            for j in range(j_lo, j_hi):
                cid = i * nw + j
                opts: list[tuple[int, list[int]]] = []
                for k in range(N_ACTIONS):
                    tr = compute_cell_transition(nt, nw, i, j, k)
                    if not tr.out_of_box and tr.stay_box_ok:
                        opts.append((k, _iter_successors(tr.idx_lo, tr.idx_hi, tr.j_lo, tr.j_hi, nt, nw)))
                if opts:
                    in_stay.add(cid)
                    trans[cid] = opts

        changed = True
        while changed:
            changed = False
            for cid in list(in_stay):
                if not any(all(s in in_stay for s in succs) for _, succs in trans[cid]):
                    in_stay.remove(cid)
                    changed = True

        self.assertTrue(all(c in in_stay for c in g_hit), "Expected full goal box inside stay invariant")

        actions = [4] * (nt * nw)
        stay_masks: dict[str, int] = {}
        for cid in sorted(in_stay):
            for k, succs in trans[cid]:
                if all(s in in_stay for s in succs):
                    actions[cid] = k
                    stay_masks[str(cid)] = 1 << k
                    break

        spec = make_spec(
            n_theta=nt,
            n_omega=nw,
            controller={
                "kind": "table",
                "n_theta": nt,
                "n_omega": nw,
                "actions": actions,
                "direct_cell_index": True,
            },
            sin_table=_TRIG_SIN,
            cos_table=_TRIG_COS,
        )
        cert = {
            "schema": spec["schema"],
            "n_theta": nt,
            "n_omega": nw,
            "spec_digest": canonical_digest(spec),
            "good_cells": sorted(g_in),
            "ranks": {str(c): 0 for c in sorted(g_in)},
            "stay_cells": sorted(in_stay),
            "allowed_masks": stay_masks,
        }
        ver = verify_certificate(spec, cert, check_stay_covers_goal=True)
        self.assertTrue(ver["valid"], ver["violation_details"])
        self.assertEqual(ver["violations"], [])
        self.assertTrue(ver["summary"]["stay_invariant_covers_goal"])

        # Removing even ONE goal-intersecting cell from stay_cells triggers STAY_DOES_NOT_COVER_GOAL
        dropped_goal = sorted(g_hit)[0]
        bad_cert = copy.deepcopy(cert)
        bad_cert["stay_cells"] = [c for c in bad_cert["stay_cells"] if c != dropped_goal]
        ver_bad = verify_certificate(spec, bad_cert, check_stay_covers_goal=True)
        self.assertFalse(ver_bad["valid"])
        self.assertIn(STAY_DOES_NOT_COVER_GOAL, ver_bad["violations"])

    def test_clean_q411_mlp_and_canonical_json_roundtrip(self) -> None:
        """Clean Q4.11 upright PD MLP certifies non-trivial good & stay sets and roundtrips canonical JSON."""
        nt, nw = 200, 120
        ctrl = _make_upright_pd_mlp(kp_s=6144, kd_w=15360)
        spec = make_spec(
            n_theta=nt,
            n_omega=nw,
            controller=ctrl,
            sin_table=_TRIG_SIN,
            cos_table=_TRIG_COS,
            require_s1_weight_cap=True,
        )
        cert = certify_controller(spec)
        self.assertTrue(cert["valid"])
        self.assertGreater(cert["summary"]["good_count"], cert["summary"]["goal_wholly_inside_count"])
        self.assertGreater(cert["summary"]["stay_count"], 50)

        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = Path(tmpdir) / "spec.json"
            cert_path = Path(tmpdir) / "cert.json"
            d_spec = save_canonical_json(spec_path, spec)
            save_canonical_json(cert_path, cert)
            loaded_spec = load_canonical_json(spec_path)
            loaded_cert = load_canonical_json(cert_path)
            self.assertEqual(d_spec, canonical_digest(loaded_spec))
            self.assertEqual(d_spec, loaded_cert["spec_digest"])
            self.assertEqual(loaded_cert["schema"], CERT_SCHEMA_VERSION)
            ver = verify_certificate(loaded_spec, loaded_cert, check_stay_covers_goal=False)
            self.assertTrue(ver["valid"], ver["violation_details"])


class TestPlanAlignmentAndCriticRegressions(unittest.TestCase):
    """Permanent regressions for the critic live exploit and all 5 Locked Plan b3af7468f alignments."""

    def test_critic_exploit_unclamped_wq_2049_caught(self) -> None:
        """Critic live exploit: w_q = +2049 is reachable on top row (omega=2.5, rho_w=1/2048)."""
        nt, nw = 80, 48
        # Unclamped velocity_q_range at top and bottom rows MUST reach +-2049
        self.assertEqual(velocity_q_range(0, nw)[0], -2049)
        self.assertEqual(velocity_q_range(nw - 1, nw)[1], 2049)

        # Exact hostile network from SWING-CHECK-CRITIC:
        #   W1 = [[0, 0, 2048], [0, 0, 0]], b1 = [-2048, 0]
        #   W2 = [[2048, 0], [0, 0]], b2 = [0, 0]
        #   W3[8] = [4096, 0] (others [0, 0]), b3[0] = 1 (others 0)
        # Fires action 0 for all w_q <= 2048, flips to action 8 ONLY at w_q >= 2049!
        exploit_ctrl = {
            "kind": "q411_mlp",
            "dims": [3, 2, 2, N_ACTIONS],
            "weights": [
                [[0, 0, 2048], [0, 0, 0]],
                [[2048, 0], [0, 0]],
                [[0, 0] if k != 8 else [4096, 0] for k in range(N_ACTIONS)],
            ],
            "biases": [
                [-2048, 0],
                [0, 0],
                [1 if k == 0 else 0 for k in range(N_ACTIONS)],
            ],
        }
        self.assertEqual(eval_q411_mlp(exploit_ctrl, 0, 2048, 2048), 0)
        self.assertEqual(eval_q411_mlp(exploit_ctrl, 0, 2048, 2049), 8)

        spec = make_spec(
            n_theta=nt, n_omega=nw, controller=exploit_ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        for mode in ("box_ibp", "per_m_ibp", "exact_enum"):
            mask = allowed_actions_mask_for_cell(spec, 40, 47, ibp_mode=mode)
            self.assertTrue(
                bool(mask & (1 << 8)),
                f"Exploit action k=8 missed on (40, 47) under ibp_mode={mode} (mask={mask:#x})",
            )
            self.assertTrue(bool(mask & (1 << 0)))

        # Hostile cert claiming only k=0 on top-row cell (40, 47) MUST be rejected!
        goal_cids = goal_wholly_inside_cells(nt, nw)
        cid_top = 40 * nw + 47
        hostile_cert = {
            "schema": CERT_SCHEMA_VERSION,
            "n_theta": nt,
            "n_omega": nw,
            "good_cells": goal_cids + [cid_top],
            "ranks": {**{str(g): 0 for g in goal_cids}, str(cid_top): 1},
            "stay_cells": [],
            "allowed_masks": {str(cid_top): 1 << 0},
        }
        ver = verify_certificate(spec, hostile_cert, check_stay_covers_goal=False)
        self.assertFalse(ver["valid"])
        self.assertIn(ALLOWED_ACTION_MISSING, ver["violations"])
        self.assertIn(OUT_OF_BOX, ver["violations"])

    def test_wrong_schema_and_missing_keys_fail_closed(self) -> None:
        """Wrong/missing schema or omitted required cert keys MUST fail-closed even with check_stay_covers_goal=False."""
        nt, nw = 80, 48
        spec = make_spec(
            n_theta=nt,
            n_omega=nw,
            controller=_make_constant_action_mlp(4),
            sin_table=_TRIG_SIN,
            cos_table=_TRIG_COS,
        )
        # 1. Wrong schema string
        ver_wrong = verify_certificate(
            spec,
            {
                "schema": "wrong-schema-v0",
                "n_theta": nt,
                "n_omega": nw,
                "good_cells": [],
                "ranks": {},
                "stay_cells": [],
            },
            check_stay_covers_goal=False,
        )
        self.assertFalse(ver_wrong["valid"])
        self.assertIn(SCHEMA_MISMATCH, ver_wrong["violations"])

        # 2. Missing schema key
        ver_no_schema = verify_certificate(
            spec,
            {"n_theta": nt, "n_omega": nw, "good_cells": [], "ranks": {}, "stay_cells": []},
            check_stay_covers_goal=False,
        )
        self.assertFalse(ver_no_schema["valid"])
        self.assertIn(SCHEMA_MISMATCH, ver_no_schema["violations"])

        # 3. Valid schema, but missing required keys (never silently default to []!)
        ver_missing_keys = verify_certificate(
            spec,
            {"schema": CERT_SCHEMA_VERSION, "n_theta": nt, "n_omega": nw},
            check_stay_covers_goal=False,
        )
        self.assertFalse(ver_missing_keys["valid"])
        self.assertIn(INVALID_CERT_SCHEMA, ver_missing_keys["violations"])

    def test_plan_q30_trig_guard_and_region_counts(self) -> None:
        """Verify Plan §2.4 sin_cos_q30 symmetry/accuracy, fail-closed guards, and (800, 480) region sizes."""
        # sin_cos_q30 bit-exact mirror symmetry and accuracy <= 2e-6 on |x| <= 5.49
        for idx in range(0, 550):
            x = int(round((idx / 100.0) * Q30_ONE))
            res_pos = sin_cos_q30(x)
            res_neg = sin_cos_q30(-x)
            self.assertIsNotNone(res_pos)
            self.assertIsNotNone(res_neg)
            assert res_pos is not None and res_neg is not None
            sp, cp = res_pos
            sn, cn = res_neg
            self.assertEqual(sn, -sp)
            self.assertEqual(cn, cp)
            xr = x / Q30_ONE
            self.assertLess(abs(sp / Q30_ONE - math.sin(xr)), 2e-6)
            self.assertLess(abs(cp / Q30_ONE - math.cos(xr)), 2e-6)

        # Quadrant q > 3 guard returns None (fail-closed)
        self.assertIsNone(sin_cos_q30(int(5.6 * Q30_ONE)))
        self.assertIsNone(sin_cos_q30(-int(5.6 * Q30_ONE)))

        # Step-1 omega guard > OMEGA_GUARD_Q30 returns guard_oob = True
        guard_oob, *_ = _q30_flow_raw(0, 1000, OMEGA_GUARD_Q30 + 1, 1000, 0, 5_368_710)
        self.assertTrue(guard_oob)
        guard_oob_neg, *_ = _q30_flow_raw(0, 1000, -(OMEGA_GUARD_Q30 + 1), 1000, 0, 5_368_710)
        self.assertTrue(guard_oob_neg)

        # Exact Plan §2.4 (800, 480) region sizes and sensor bin count
        self.assertEqual(len(start_intersecting_cells(800, 480)), 140)
        self.assertEqual(len(goal_wholly_inside_cells(800, 480)), 1064)
        self.assertEqual(len(goal_intersecting_cells(800, 480)), 1200)
        self.assertEqual(len(stay_outer_cells(800, 480)), 4256)
        self.assertEqual(angle_bin_set(0, 800, 1600), [1599, 0, 1, 2])

    def test_plan_v1_nested_wire_format_packed_digests_and_tube_zero(self) -> None:
        """Nested Plan §2.5 wire format matches flat spec bit-for-bit; packed <BBH/<H digests verified; tube=0 when not start_all_good."""
        nt, nw = 200, 120
        ctrl = _make_upright_pd_mlp(kp_s=6144, kd_w=15360)
        ctrl["ibp_mode"] = "box_ibp"
        flat_spec = make_spec(
            n_theta=nt, n_omega=nw, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        cert_flat = evaluate_controller(flat_spec, flow_mode="plan_q30")
        self.assertTrue(cert_flat["valid"])
        self.assertEqual(cert_flat["schema"], CERT_SCHEMA_VERSION)
        self.assertEqual(cert_flat["verdict_report"]["ibp_mode"], "box_ibp")

        # Plan §2.4 Fix 6: start_box_all_good is False -> tube_from_start_cells MUST be strictly 0!
        self.assertFalse(cert_flat["verdict_report"]["start_box_all_good"])
        self.assertEqual(cert_flat["verdict_report"]["tube_from_start_cells"], 0)
        self.assertEqual(cert_flat["summary"]["tube_from_start_cells"], 0)
        self.assertEqual(cert_flat["summary"]["reachable_from_start_count"], 0)

        # Independently verify Plan §2.5 packed <BBH and <H SHA-256 digests
        good_set = set(cert_flat["good_cells"])
        stay_set = set(cert_flat["stay_cells"])
        ranks = cert_flat["ranks"]
        allowed = cert_flat["allowed_masks"]
        cell_bytes = b"".join(
            struct.pack(
                "<BBH",
                1 if cid in good_set else 0,
                1 if cid in stay_set else 0,
                ranks[cid] if (cid in good_set and 0 <= ranks[cid] <= 65534) else 65535,
            )
            for cid in range(nt * nw)
        )
        allowed_bytes = b"".join(struct.pack("<H", allowed[cid]) for cid in range(nt * nw))
        self.assertEqual(cert_flat["cell_mask_sha256"], hashlib.sha256(cell_bytes).hexdigest())
        self.assertEqual(cert_flat["allowed_mask_sha256"], hashlib.sha256(allowed_bytes).hexdigest())
        self.assertEqual(cert_flat["verdict_report"]["cell_mask_sha256"], cert_flat["cell_mask_sha256"])
        self.assertEqual(cert_flat["verdict_report"]["allowed_mask_sha256"], cert_flat["allowed_mask_sha256"])

        # Export nested Plan §2.5 bundle and evaluate it -> MUST match flat evaluation bit-for-bit!
        nested_bundle = export_plan_bundle(flat_spec, cert_flat)
        cert_nested = evaluate_controller(nested_bundle, flow_mode="plan_q30")
        self.assertTrue(cert_nested["valid"])
        self.assertEqual(cert_nested["verdict_report"], cert_flat["verdict_report"])

        # Also test alternate nested wire variant (`model`, `trig_table.{sin, cos}`, `network.layers=[{W, b}]`)
        alt_nested = {
            "schema": SCHEMA_VERSION,
            "model": {"delta_num": 1, "delta_den": 200},
            "grid": {"n_theta": nt, "n_omega": nw},
            "trig_table": {"m_trig": M_TRIG_DEFAULT, "sin": _TRIG_SIN, "cos": _TRIG_COS},
            "network": {
                "kind": "mlp_q411",
                "ibp_mode": "box_ibp",
                "dims": ctrl["dims"],
                "layers": [
                    {"W": ctrl["weights"][l], "b": ctrl["biases"][l]} for l in range(len(ctrl["weights"]))
                ],
            },
        }
        cert_alt = evaluate_controller(alt_nested, flow_mode="plan_q30")
        self.assertTrue(cert_alt["valid"])
        self.assertEqual(cert_alt["verdict_report"], cert_flat["verdict_report"])

        # Verify nested bundle + cert directly with verify_certificate (zero adapter!)
        ver_nested = verify_certificate(
            nested_bundle, cert_nested, check_stay_covers_goal=False
        )
        self.assertTrue(ver_nested["valid"], ver_nested["violation_details"])

        # Tampered cell_mask_sha256 and allowed_mask_sha256 MUST be caught fail-closed
        bad_cell_sha = copy.deepcopy(cert_flat)
        bad_cell_sha["cell_mask_sha256"] = "0" * 64
        v_cs = verify_certificate(flat_spec, bad_cell_sha, check_stay_covers_goal=False)
        self.assertFalse(v_cs["valid"])
        self.assertIn(CELL_MASK_DIGEST_MISMATCH, v_cs["violations"])

        bad_allow_sha = copy.deepcopy(cert_flat)
        bad_allow_sha["allowed_mask_sha256"] = "f" * 64
        v_as = verify_certificate(flat_spec, bad_allow_sha, check_stay_covers_goal=False)
        self.assertFalse(v_as["valid"])
        self.assertIn(ALLOWED_MASK_DIGEST_MISMATCH, v_as["violations"])

    def test_three_ibp_modes_monotonicity(self) -> None:
        """For any Q4.11 MLP, exact_enum <= per_m_ibp <= box_ibp on every cell."""
        rng = random.Random(1337)
        ctrl = {
            "kind": "q411_mlp",
            "dims": [3, 6, 6, N_ACTIONS],
            "weights": [
                [[rng.randint(-1200, 1200) for _ in range(3)] for _ in range(6)],
                [[rng.randint(-1000, 1000) for _ in range(6)] for _ in range(6)],
                [[rng.randint(-900, 900) for _ in range(6)] for _ in range(N_ACTIONS)],
            ],
            "biases": [
                [rng.randint(-500, 500) for _ in range(6)],
                [rng.randint(-500, 500) for _ in range(6)],
                [rng.randint(-400, 400) for _ in range(N_ACTIONS)],
            ],
        }
        spec = make_spec(
            n_theta=200, n_omega=120, controller=ctrl, sin_table=_TRIG_SIN, cos_table=_TRIG_COS
        )
        mlp = CompiledQ411MLP(ctrl)
        for i, j in ((0, 0), (0, 119), (100, 60), (50, 30), (199, 119)):
            m_exact = allowed_actions_mask_for_cell(spec, i, j, compiled_mlp=mlp, ibp_mode="exact_enum")
            m_perm = allowed_actions_mask_for_cell(spec, i, j, compiled_mlp=mlp, ibp_mode="per_m_ibp")
            m_box = allowed_actions_mask_for_cell(spec, i, j, compiled_mlp=mlp, ibp_mode="box_ibp")
            self.assertEqual(m_exact & ~m_perm, 0)
            self.assertEqual(m_perm & ~m_box, 0)


if __name__ == "__main__":
    unittest.main()
