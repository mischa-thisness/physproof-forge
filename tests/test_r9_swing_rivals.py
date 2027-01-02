"""Unit tests and bit-parity verification for Round 9 SWING S2 Fair Competitors."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

from control.r9_swing.exact_check_a import (
    FLAG_OUT_OF_BOX,
    FLAG_STAY_BOX_OK,
    _iter_successors,
    allowed_actions_mask_for_cell,
    certify_controller,
    verify_certificate,
)
from control.r9_swing.rivals_pendulum import (
    DEFAULT_TRIAL_BUDGET,
    DP_INF,
    MLP_S1_CONTROLLER_BYTES,
    MLP_S1_TOTAL_BYTES_INCL_TRIG,
    TRIG_TABLE_BYTES,
    _prune_redundant_tree_nodes,
    allowed_masks_for_controller,
    allowed_masks_for_hand_af_fast,
    allowed_masks_for_hand_fast,
    allowed_masks_for_table_fast,
    allowed_masks_for_tree_fast,
    build_full_table_trial_configs,
    build_grid_context,
    build_hand_trial_specs,
    build_rival_spec,
    build_small_table_trial_configs,
    build_tree_trial_configs,
    compute_canonical_mask_digests,
    compute_memory_accounting,
    cross_verify_with_checker_a,
    eval_hand_af,
    eval_tree_mw,
    evaluate_rival_controller,
    main as rivals_main,
    run_competitor_decision_tree,
    run_competitor_full_table,
    run_competitor_hand,
    run_competitor_small_table,
    sign_int,
    solve_exact_dp,
    validate_rival_controller,
    verify_table_mirror_symmetry,
)
from control.r9_swing.spec import (
    M_TRIG_DEFAULT,
    N_ACTIONS,
    Q_SCALE,
    build_trig_table,
    eval_hand,
    eval_tree,
    load_canonical_json,
    make_spec,
)


def _brute_force_dp_reference(ctx) -> tuple[list[int], list[int], bytearray, list[int]]:
    """Simple reference backward DP without prefix sums or symmetry for parity testing."""
    nt = ctx.n_theta
    nw = ctx.n_omega
    n_cells = ctx.n_cells
    tg = ctx.transitions

    # StayInv* greatest fixed point
    in_stay = bytearray(n_cells)
    for cid in ctx.stay_outer_cand_cells:
        in_stay[cid] = 1
    while True:
        changed = False
        for cid in range(n_cells):
            if not in_stay[cid]:
                continue
            i, j = divmod(cid, nw)
            ok = False
            for k in range(N_ACTIONS):
                oob, stay_ok, _, ilo, ihi, jlo, jhi = tg.get(i, j, k)
                if oob or not stay_ok:
                    continue
                if all(in_stay[s] for s in _iter_successors(ilo, ihi, jlo, jhi, nt, nw)):
                    ok = True
                    break
            if not ok:
                in_stay[cid] = 0
                changed = True
        if not changed:
            break

    stay_mask = [0] * n_cells
    for cid in range(n_cells):
        if not in_stay[cid]:
            continue
        i, j = divmod(cid, nw)
        sm = 0
        for k in range(N_ACTIONS):
            oob, stay_ok, _, ilo, ihi, jlo, jhi = tg.get(i, j, k)
            if oob or not stay_ok:
                continue
            if all(in_stay[s] for s in _iter_successors(ilo, ihi, jlo, jhi, nt, nw)):
                sm |= 1 << k
        stay_mask[cid] = sm

    # V* least fixed point
    v = [DP_INF] * n_cells
    for g in ctx.goal_inside:
        v[g] = 0
    step = 0
    while True:
        step += 1
        upd: list[int] = []
        for cid in range(n_cells):
            if v[cid] != DP_INF:
                continue
            i, j = divmod(cid, nw)
            for k in range(N_ACTIONS):
                oob, _, _, ilo, ihi, jlo, jhi = tg.get(i, j, k)
                if oob:
                    continue
                if all(v[s] < step for s in _iter_successors(ilo, ihi, jlo, jhi, nt, nw)):
                    upd.append(cid)
                    break
        if not upd:
            break
        for cid in upd:
            v[cid] = step

    # Q*
    q = [DP_INF] * (n_cells * N_ACTIONS)
    for cid in range(n_cells):
        i, j = divmod(cid, nw)
        for k in range(N_ACTIONS):
            oob, _, _, ilo, ihi, jlo, jhi = tg.get(i, j, k)
            if oob:
                continue
            succs = _iter_successors(ilo, ihi, jlo, jhi, nt, nw)
            mx = max(v[s] for s in succs)
            if mx < DP_INF - 1:
                q[cid * N_ACTIONS + k] = mx + 1
    return v, q, in_stay, stay_mask


class TestMemoryAccountingAndBudgets(unittest.TestCase):
    def test_exact_20_trial_budgets_and_caps(self) -> None:
        hand_specs = build_hand_trial_specs(DEFAULT_TRIAL_BUDGET)
        self.assertEqual(len(hand_specs), 20)
        for label, ctrl in hand_specs:
            ok, errs = validate_rival_controller(ctrl)
            self.assertTrue(ok, f"{label}: {errs}")
            mem = compute_memory_accounting(ctrl, m_trig=M_TRIG_DEFAULT)
            self.assertTrue(mem["uses_trig_table"])
            self.assertEqual(mem["trig_table_bytes"], TRIG_TABLE_BYTES)
            self.assertLess(mem["controller_bytes"], 32, label)
            self.assertLessEqual(mem["total_bytes_incl_trig"], 6432, label)

        ft_cfgs = build_full_table_trial_configs(DEFAULT_TRIAL_BUDGET)
        self.assertEqual(len(ft_cfgs), 20)

        tree_cfgs = build_tree_trial_configs(DEFAULT_TRIAL_BUDGET)
        self.assertEqual(len(tree_cfgs), 20)
        variants = {c["variant"] for c in tree_cfgs}
        self.assertEqual(
            variants,
            {"3a_scw_param5001", "3b_scw_bytes10k", "3c_mw_bytes10k", "3d_mw_total16k"},
        )
        for c in tree_cfgs:
            n_leaf = c["max_leaves"]
            n_int = n_leaf - 1
            payload_b = 6 * n_int + n_leaf
            trig_b = TRIG_TABLE_BYTES if c["feature_space"] == "scw" else 0
            self.assertLessEqual(payload_b, c["byte_cap_payload"], c["label"])
            self.assertLessEqual(payload_b + trig_b, c["byte_cap_total"], c["label"])

        st_cfgs = build_small_table_trial_configs(n_theta=800, n_omega=480, budget=DEFAULT_TRIAL_BUDGET)
        self.assertEqual(len(st_cfgs), 20)
        st_variants = {c["variant"] for c in st_cfgs}
        self.assertTrue(
            {"4a_uint8_10k", "4b_nibble_10k", "4c_sym_nibble_10k", "4d_nibble_16k"}.issubset(
                st_variants
            )
        )
        for c in st_cfgs:
            entries = c["t_nt"] * c["t_nw"]
            uniq = entries // 2 if c["mirror_symmetric"] else entries
            nbytes = uniq if c["table_encoding"] == "uint8" else (uniq + 1) // 2
            self.assertLessEqual(nbytes, c["byte_cap"], c["label"])

    def test_memory_accounting_exact_values_and_mirror_guard(self) -> None:
        # Full table 800x480: 192,000 B packed 4-bit, zero trig table
        ft_dummy = {"kind": "table", "n_theta": 800, "n_omega": 480, "actions": [4] * (800 * 480)}
        mem_ft = compute_memory_accounting(ft_dummy, m_trig=1600, table_encoding="nibble_4bit")
        self.assertEqual(mem_ft["controller_bytes"], 192000)
        self.assertEqual(mem_ft["total_bytes_incl_trig"], 192000)
        self.assertEqual(mem_ft["trig_table_bytes"], 0)
        self.assertFalse(mem_ft["uses_trig_table"])

        # Mirror-symmetric small table rejects non-symmetric payload fail-closed
        bad_sym = {"kind": "small_table", "n_theta": 4, "n_omega": 4, "actions": [8] * 16}
        self.assertFalse(verify_table_mirror_symmetry(bad_sym["actions"], 4, 4))
        with self.assertRaises(ValueError):
            compute_memory_accounting(bad_sym, table_encoding="nibble_4bit", mirror_symmetric=True)

        # Valid mirror-symmetric small table
        good_sym = {"kind": "small_table", "n_theta": 4, "n_omega": 4, "actions": [4] * 16}
        self.assertTrue(verify_table_mirror_symmetry(good_sym["actions"], 4, 4))
        mem_sym = compute_memory_accounting(
            good_sym, table_encoding="nibble_4bit", mirror_symmetric=True
        )
        self.assertEqual(mem_sym["controller_bytes"], 4)  # 8 unique entries * 0.5 B
        self.assertEqual(mem_sym["total_bytes_incl_trig"], 4)

        # Tree memory accounting: scw adds +6400 B, mw adds +0 B
        t_scw = {
            "kind": "tree",
            "root": 0,
            "nodes": [
                {"feature": 1, "threshold": 0, "left": 1, "right": 2},
                {"action": 0},
                {"action": 8},
            ],
        }
        mem_scw = compute_memory_accounting(t_scw, m_trig=1600)
        self.assertEqual(mem_scw["controller_bytes"], 8)  # 6*1 + 2
        self.assertEqual(mem_scw["total_bytes_incl_trig"], 6408)
        self.assertTrue(mem_scw["uses_trig_table"])

        t_mw = {
            "kind": "tree_mw",
            "root": 0,
            "nodes": [
                {"feature": 0, "threshold": 800, "left": 1, "right": 2},
                {"action": 0},
                {"action": 8},
            ],
        }
        mem_mw = compute_memory_accounting(t_mw, m_trig=1600)
        self.assertEqual(mem_mw["controller_bytes"], 8)
        self.assertEqual(mem_mw["total_bytes_incl_trig"], 8)
        self.assertFalse(mem_mw["uses_trig_table"])

    def test_sign_int_and_hand_af_rest_kick_and_sign_zero(self) -> None:
        self.assertEqual(sign_int(-42), -1)
        self.assertEqual(sign_int(0), 0)
        self.assertEqual(sign_int(42), 1)

        af_specs = dict(build_hand_trial_specs(20))
        ctrl = af_specs["hand_af_11_prop_sign_base"]
        # Hanging still (s_q=0, c_q=-2048, w_q=0) triggers symmetry-breaking rest kick
        self.assertEqual(eval_hand_af(ctrl, 0, -2048, 0), ctrl["kick_action"])
        # Horizontal turning point (s_q=2048, c_q=0, w_q=0): outside catch & kick -> sign(0)=0 -> coast (4)
        self.assertEqual(eval_hand_af(ctrl, 2048, 0, 0), 4)
        # Upright equilibrium (s_q=0, c_q=2048, w_q=0) -> neutral PD torque 4
        self.assertEqual(eval_hand_af(ctrl, 0, 2048, 0), 4)


class TestExactEnumAndCheckerAParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sin_tbl, cls.cos_tbl = build_trig_table(160)
        cls.ctx80 = build_grid_context(
            80, 48, m_trig=160, sin_table=cls.sin_tbl, cos_table=cls.cos_tbl
        )

    def test_hand_fast_matches_checker_a_bit_for_bit(self) -> None:
        ctx = self.ctx80
        specs = build_hand_trial_specs(20)
        # Check native hand trials against exact_check_a._allowed_mask_hand on EVERY cell
        for idx in (0, 2, 5):
            _, ctrl = specs[idx]
            fast_masks = allowed_masks_for_hand_fast(ctx, ctrl)
            spec = build_rival_spec(ctx, ctrl)
            for i in range(ctx.n_theta):
                for j in range(ctx.n_omega):
                    cid = i * ctx.n_omega + j
                    ref = allowed_actions_mask_for_cell(
                        spec, i, j, bins_cache=ctx.bins_cache, w_range_cache=ctx.w_range_cache
                    )
                    self.assertEqual(fast_masks[cid], ref, f"mismatch at ({i},{j}) trial {idx}")

    def test_hand_af_fast_matches_brute_force_all_modes(self) -> None:
        ctx = self.ctx80
        specs = dict(build_hand_trial_specs(20))
        # Cover all 3 pump_modes: proportional_sign, proportional_vel, bang_coast_sign0
        for key in (
            "hand_af_11_prop_sign_base",
            "hand_af_17_prop_vel_base",
            "hand_af_19_bang_sign0_kick",
        ):
            ctrl = specs[key]
            fast_masks = allowed_masks_for_hand_af_fast(ctx, ctrl)
            for i in range(ctx.n_theta):
                bins = ctx.bins_cache[i]
                for j in range(ctx.n_omega):
                    w_lo, w_hi = ctx.w_range_cache[j]
                    gt = 0
                    for m in bins:
                        sq = ctx.sin_table[m]
                        cq = ctx.cos_table[m]
                        for wq in range(w_lo, w_hi + 1):
                            gt |= 1 << eval_hand_af(ctrl, sq, cq, wq)
                    cid = i * ctx.n_omega + j
                    self.assertEqual(fast_masks[cid], gt, f"{key} mismatch at ({i},{j})")

    def test_table_and_small_table_fast_match_checker_a(self) -> None:
        ctx = self.ctx80
        for ctrl in (
            {
                "kind": "table",
                "n_theta": 80,
                "n_omega": 48,
                "actions": [(i * 7 + j * 3) % N_ACTIONS for i in range(80) for j in range(48)],
                "direct_cell_index": False,
            },
            {
                "kind": "table",
                "n_theta": 80,
                "n_omega": 48,
                "actions": [(i * 5 + j * 2) % N_ACTIONS for i in range(80) for j in range(48)],
                "direct_cell_index": True,
            },
            {
                "kind": "small_table",
                "n_theta": 30,
                "n_omega": 19,
                "actions": [(ti * 3 + tj) % N_ACTIONS for ti in range(30) for tj in range(19)],
            },
        ):
            fast_masks = allowed_masks_for_table_fast(ctx, ctrl)
            spec = build_rival_spec(ctx, ctrl)
            for i in range(ctx.n_theta):
                for j in range(ctx.n_omega):
                    cid = i * ctx.n_omega + j
                    ref = allowed_actions_mask_for_cell(spec, i, j)
                    self.assertEqual(fast_masks[cid], ref, f"{ctrl['kind']} mismatch at ({i},{j})")

    def test_tree_scw_and_mw_fast_match_exact_ground_truth(self) -> None:
        ctx = self.ctx80
        tree_scw = {
            "kind": "tree",
            "root": 0,
            "nodes": [
                {"feature": 1, "threshold": 1500, "left": 1, "right": 2},
                {"feature": 2, "threshold": -100, "left": 3, "right": 4},
                {"feature": 0, "threshold": 0, "left": 5, "right": 6},
                {"action": 0},
                {"feature": 2, "threshold": 200, "left": 7, "right": 8},
                {"action": 6},
                {"action": 2},
                {"action": 4},
                {"action": 8},
            ],
        }
        fast_scw = allowed_masks_for_tree_fast(ctx, tree_scw)
        spec_scw = build_rival_spec(ctx, tree_scw)
        for i in range(ctx.n_theta):
            for j in range(ctx.n_omega):
                cid = i * ctx.n_omega + j
                ref = allowed_actions_mask_for_cell(
                    spec_scw, i, j, bins_cache=ctx.bins_cache, w_range_cache=ctx.w_range_cache
                )
                self.assertEqual(fast_scw[cid], ref, f"tree scw mismatch at ({i},{j})")

        tree_mw = {
            "kind": "tree_mw",
            "root": 0,
            "nodes": [
                {"feature": 0, "threshold": 80, "left": 1, "right": 2},
                {"feature": 1, "threshold": 0, "left": 3, "right": 4},
                {"feature": 1, "threshold": 150, "left": 5, "right": 6},
                {"action": 0},
                {"action": 8},
                {"action": 3},
                {"action": 7},
            ],
        }
        fast_mw = allowed_masks_for_tree_fast(ctx, tree_mw)
        for i in range(ctx.n_theta):
            bins = ctx.bins_cache[i]
            for j in range(ctx.n_omega):
                w_lo, w_hi = ctx.w_range_cache[j]
                gt = 0
                for m in bins:
                    for wq in range(w_lo, w_hi + 1):
                        gt |= 1 << eval_tree_mw(tree_mw, m, wq)
                cid = i * ctx.n_omega + j
                self.assertEqual(fast_mw[cid], gt, f"tree_mw mismatch at ({i},{j})")

    def test_tree_post_pruning_preserves_semantics(self) -> None:
        raw_nodes = [
            {"feature": 0, "threshold": 0, "left": 1, "right": 2},
            {"feature": 2, "threshold": 10, "left": 3, "right": 4},
            {"action": 8},
            {"action": 2},
            {"action": 2},  # identical sibling -> should collapse node 1 to leaf 2!
        ]
        pruned, root = _prune_redundant_tree_nodes(raw_nodes, 0)
        self.assertEqual(len(pruned), 3)
        orig = {"kind": "tree", "root": 0, "nodes": raw_nodes}
        comp = {"kind": "tree", "root": root, "nodes": pruned}
        for s_q in (-1000, 0, 1000):
            for w_q in (-500, 10, 500):
                self.assertEqual(eval_tree(orig, s_q, 0, w_q), eval_tree(comp, s_q, 0, w_q))

    def test_tree_q_regret_splits_minority_corner_without_zero_gain_stall(self) -> None:
        """Verify strictly convex Q-variance split isolates a minority pocket where min_k would stall."""
        from control.r9_swing.rivals_pendulum import train_axis_aligned_tree

        # 4x4 grid on (m, w_q): 12 cells prefer action 0, 4 corner cells (m>=2, w>=2) prefer action 8.
        # Any single axis cut leaves action 0 as majority on BOTH sides, so naive min_k has gain=0!
        bins_m: list[int] = []
        bins_w: list[int] = []
        costs: list[int] = []
        weights: list[int] = []
        for m in range(4):
            for w in range(4):
                bins_m.append(m)
                bins_w.append(w)
                weights.append(1)
                want = 8 if (m >= 2 and w >= 2) else 0
                costs.extend([0 if k == want else 200 for k in range(N_ACTIONS)])
        tree = train_axis_aligned_tree(
            [bins_m, bins_w],
            [[0, 1, 2, 3], [0, 1, 2, 3]],
            costs,
            weights,
            feature_space="mw",
            max_leaves=8,
            criterion="q_regret",
            min_samples_leaf=1,
        )
        # Must accurately classify all 16 points (corner -> 8, elsewhere -> 0)
        for m in range(4):
            for w in range(4):
                expected = 8 if (m >= 2 and w >= 2) else 0
                self.assertEqual(eval_tree_mw(tree, m, w), expected, f"wrong at ({m},{w})")

    def test_unclamped_wq_2049_boundary_parity_tree_and_hand(self) -> None:
        """Regression: fast evaluators MUST include unclamped w_q = +/-2049 on boundary rows."""
        ctx = self.ctx80
        self.assertEqual(ctx.w_range_cache[0][0], -2049)
        self.assertEqual(ctx.w_range_cache[-1][1], 2049)

        # Tree splitting right at w_q = 2048 and w_q = -2049: only unclamped w_q reaches leaves 8 and 0!
        tree_edge = {
            "kind": "tree",
            "root": 0,
            "nodes": [
                {"feature": 2, "threshold": 2048, "left": 1, "right": 2},
                {"feature": 2, "threshold": -2049, "left": 3, "right": 4},
                {"action": 8},
                {"action": 0},
                {"action": 4},
            ],
        }
        fast_tree = allowed_masks_for_tree_fast(ctx, tree_edge)
        spec_tree = build_rival_spec(ctx, tree_edge)
        for i in (0, 40, 79):
            for j in (0, 24, 47):
                cid = i * ctx.n_omega + j
                ref = allowed_actions_mask_for_cell(
                    spec_tree, i, j, bins_cache=ctx.bins_cache, w_range_cache=ctx.w_range_cache
                )
                self.assertEqual(fast_tree[cid], ref, f"unclamped tree mismatch at ({i},{j})")
        # Bottom row j=0 must see action 0 (from w_q=-2049) and 4; top row j=47 must see 8 (from w_q=2049) and 4.
        self.assertEqual(fast_tree[40 * ctx.n_omega + 0], (1 << 0) | (1 << 4))
        self.assertEqual(fast_tree[40 * ctx.n_omega + 47], (1 << 4) | (1 << 8))

        # Hand controller whose e_band triggers precisely between |w_q|=2048 and |w_q|=2049!
        # At c_q=2048, e_val = w_q^2: 2048^2 = 4194304 <= e_band=4194304 < 2049^2 = 4198401.
        hand_edge = {
            "kind": "hand",
            "c_catch": 3000,  # disable catch
            "w_catch_max": 0,
            "kp_s": 0,
            "kd_w": 0,
            "catch_thresholds": [-7, -5, -3, -1, 1, 3, 5, 7],
            "e_cos_coeff": 0,
            "e_band": 2048 * 2048,
            "pump_hi_action": 8,
            "pump_lo_action": 0,
            "coast_action": 4,
            "brake_hi_action": 7,
            "brake_lo_action": 1,
        }
        fast_hand = allowed_masks_for_hand_fast(ctx, hand_edge)
        spec_hand = build_rival_spec(ctx, hand_edge)
        for i in (0, 40, 79):
            for j in (0, 24, 47):
                cid = i * ctx.n_omega + j
                ref = allowed_actions_mask_for_cell(
                    spec_hand, i, j, bins_cache=ctx.bins_cache, w_range_cache=ctx.w_range_cache
                )
                self.assertEqual(fast_hand[cid], ref, f"unclamped hand mismatch at ({i},{j})")
        # At w_q=-2049 -> brake_hi (7); at w_q=+2049 -> brake_lo (1).
        self.assertEqual(fast_hand[40 * ctx.n_omega + 0], (1 << 4) | (1 << 7))
        self.assertEqual(fast_hand[40 * ctx.n_omega + 47], (1 << 1) | (1 << 4))


class TestMultiStepDPAndEndToEndRivals(unittest.TestCase):
    def test_exact_dp_matches_brute_force_and_all_competitors_work_multistep(self) -> None:
        # (160, 96) has 24 goal cells and genuine multi-step DP expansion
        sin_tbl, cos_tbl = build_trig_table(320)
        ctx_fine = build_grid_context(
            160, 96, m_trig=320, sin_table=sin_tbl, cos_table=cos_tbl
        )
        ctx_coarse = build_grid_context(
            80, 48, m_trig=320, sin_table=sin_tbl, cos_table=cos_tbl, skip_trig_verify=True
        )
        dp_fine = solve_exact_dp(ctx_fine)
        dp_coarse = solve_exact_dp(ctx_coarse)

        # Verify exact DP parity on ctx_coarse against brute-force reference
        ref_v, ref_q, ref_stay, ref_sm = _brute_force_dp_reference(ctx_coarse)
        self.assertEqual(list(dp_coarse.v_star), ref_v)
        self.assertEqual(list(dp_coarse.q_star), ref_q)
        self.assertEqual(dp_coarse.stay_inv, ref_stay)
        self.assertEqual(list(dp_coarse.stay_safe_mask), ref_sm)

        # Verify multi-step reachability on (160, 96) exceeds goal_inside
        solved_fine = sum(1 for v in dp_fine.v_star if v < DP_INF)
        self.assertGreater(solved_fine, len(ctx_fine.goal_inside))

        # Run all 4 competitors with budget=4 and confirm Checker A cross-checks pass
        res_hand = run_competitor_hand(ctx_fine, ctx_coarse, budget=4)
        self.assertEqual(res_hand["trials_logged"], 4)
        self.assertTrue(res_hand["best_native_hand"]["checker_a_cross_check"]["verified"])

        res_table = run_competitor_full_table(ctx_fine, dp_fine, budget=4)
        self.assertEqual(res_table["trials_logged"], 4)
        self.assertTrue(res_table["checker_a_cross_check"]["verified"])
        self.assertTrue(res_table["oracle_zero_sensor_noise"]["checker_a_cross_check"]["verified"])
        self.assertGreater(
            res_table["oracle_zero_sensor_noise"]["metrics"]["good_cells"],
            len(ctx_fine.goal_inside),
        )

        res_tree = run_competitor_decision_tree(ctx_fine, dp_fine, ctx_coarse, dp_coarse, budget=4)
        self.assertEqual(res_tree["trials_logged"], 4)
        self.assertTrue(res_tree["best_scw"]["checker_a_cross_check"]["verified"])
        self.assertIsNotNone(res_tree["best_mw"])

        res_small = run_competitor_small_table(
            ctx_fine, dp_fine, base_policy=res_table["best_controller"]["actions"], budget=4
        )
        self.assertEqual(res_small["trials_logged"], 4)
        self.assertTrue(res_small["best_within_10002_bytes"]["checker_a_cross_check"]["verified"])

    def test_cli_smoke_fast_and_exports_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "smoke"
            t0 = time.perf_counter()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = rivals_main(["--smoke", "--out-dir", str(out_dir), "--quiet"])
            elapsed = time.perf_counter() - t0
            self.assertEqual(rc, 0)
            brief = json.loads(buf.getvalue())
            self.assertEqual(brief["epistemic_grade"], "computed_not_proved")
            self.assertLess(elapsed, 8.0, f"--smoke took too long: {elapsed:.2f}s")

            summary_path = out_dir / "rivals_summary.json"
            receipt_path = out_dir / "s2_rivals_receipt.json"
            self.assertTrue(summary_path.exists())
            self.assertTrue(receipt_path.exists())

            summary = load_canonical_json(summary_path)
            receipt = load_canonical_json(receipt_path)
            self.assertEqual(summary["epistemic_grade"], "computed_not_proved")
            self.assertEqual(receipt["epistemic_grade"], "computed_not_proved")
            for key in ("rival_hand", "rival_table", "rival_tree", "rival_small_table"):
                self.assertIn(key, summary)
                self.assertIn("controller_bytes", summary[key])
                self.assertIn("total_bytes_incl_trig", summary[key])
                self.assertIn("cell_mask_sha256", summary[key])
                self.assertIn("allowed_mask_sha256", summary[key])

            # Verify exported native specs reload cleanly and pass exact_check_a.certify_controller
            for name in (
                "rival_hand_native",
                "rival_table_fair",
                "rival_table_oracle",
                "rival_tree_scw",
                "rival_small_table_10k",
            ):
                sp_path = out_dir / "specs" / f"{name}_spec.json"
                self.assertTrue(sp_path.exists(), f"missing {sp_path}")
                sp = load_canonical_json(sp_path)
                cert = certify_controller(sp)
                self.assertTrue(cert["valid"], f"{name} failed Checker A: {cert['violations']}")
                ver = verify_certificate(
                    sp, cert, check_stay_covers_goal=False, require_start_covered=False
                )
                self.assertTrue(ver["valid"], f"{name} failed verify_certificate: {ver['violations']}")
                in_stay = bytearray(cert["n_theta"] * cert["n_omega"])
                for cid in cert["stay_cells"]:
                    in_stay[cid] = 1
                c_sha, a_sha = compute_canonical_mask_digests(
                    cert["ranks"], in_stay, cert["allowed_masks"]
                )
                self.assertEqual(c_sha, sp["checker_a_verdict"]["cell_mask_sha256"])
                self.assertEqual(a_sha, sp["checker_a_verdict"]["allowed_mask_sha256"])


if __name__ == "__main__":
    unittest.main()
