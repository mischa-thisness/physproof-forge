"""Unit tests for Q4.11 CROWN Aff2 parity with Lean 4 and BSP sharding soundness."""
import copy
import json
import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from control.emit_lean_shards import (
    DEFAULT_MAX_HEARTBEATS_PER_SHARD,
    ShardHeartbeatBudgetError,
    audit_shard_heartbeat_balance,
    emit_all_lean,
    estimate_leaf_heartbeats,
    estimate_tree_heartbeats,
    main as emit_shards_main,
    partition_into_shards,
)
from control.q411_crown import (
    CompiledLyapSpec,
    DuffingZOHParams,
    DyadicLayer,
    DyadicMLP,
    LyapCertSpec,
    Q_SCALE,
    Q_WEIGHT_STEP,
    QBox1,
    QBox2,
    QuadLyap,
    aff_add,
    aff_lower,
    aff_mul,
    aff_relu,
    aff_scale,
    aff_upper,
    aff_v,
    aff_x,
    build_cert_tree,
    check_ball_in_domain,
    check_ball_trap,
    check_leaf_path,
    check_nonlinear_relu_activity,
    ediv_ceil,
    ediv_floor,
    eval_box_diagnostics_reference,
    eval_boxes_batch,
    is_q4_11_int,
    is_q4_11_mlp,
    quantize_q4_11,
    spec_sha256,
    tighten_eta_and_audit,
    to_real,
    tree_to_dict,
    verify_tree_exact,
)


def _pp0034_spec() -> LyapCertSpec:
    ctrl = DyadicMLP(
        hidden=[
            DyadicLayer(
                weights=[
                    [1271808, -818688],
                    [59904, 202240],
                    [-856576, 3584],
                    [521728, 979456],
                    [156672, 604160],
                    [385024, 802304],
                    [0, 0],
                    [-7680, -56320],
                ],
                bias=[230400, 117248, -14848, 459776, 367104, 377856, -7680, -160256],
            )
        ],
        out_weights=[872448, -152064, 581632, -945664, -422400, -646144, 0, 0],
        out_bias=624128,
    )
    return LyapCertSpec(
        params=DuffingZOHParams(65536, 32768, 1040384, 4194304),
        controller=ctrl,
        quad_lyap=QuadLyap(1793024, 613376, 808448),
        neural_lyap=None,
        domain=QBox2(QBox1(-786432, 786432), QBox1(-1048576, 1048576)),
        ball=QBox2(QBox1(-65536, 65536), QBox1(-65536, 65536)),
        sublevel_c=524288,
        eta=160,
    )


class TestQ411Crown(unittest.TestCase):
    def test_ediv_matches_lean_int_ediv(self):
        for a in (-5000, -2049, -2048, -1, 0, 1, 2048, 5000):
            for s in (2, 512, 2048, Q_SCALE):
                q = ediv_floor(a, s)
                self.assertLessEqual(s * q, a)
                self.assertLess(a, s * (q + 1))
                c = ediv_ceil(a, s)
                self.assertLessEqual(a, s * c)
                self.assertLess(s * (c - 1), a)

    def test_q411_quantization_divisible_by_step(self):
        for val in (-3.5, -0.1234, 0.0, 0.0005, 1.75, 4.0):
            q = quantize_q4_11(val)
            self.assertTrue(is_q4_11_int(q))
            self.assertEqual(q % Q_WEIGHT_STEP, 0)
            self.assertFalse(is_q4_11_int(q + 1))

    def test_aff_mul_and_relu_enclosure(self):
        box = QBox2(QBox1(-262144, 524288), QBox1(-524288, 262144))
        rx, rv = box.x.radius(), box.v.radius()
        ax, av = aff_x(box), aff_v(box)
        prod = aff_mul(rx, rv, ax, av)
        relu = aff_relu(rx, rv, aff_add(ax, aff_scale(rx, rv, Q_SCALE // 2, av)))
        p_lo, p_hi = to_real(aff_lower(rx, rv, prod)), to_real(aff_upper(rx, rv, prod))
        r_lo, r_hi = to_real(aff_lower(rx, rv, relu)), to_real(aff_upper(rx, rv, relu))
        for ix in range(11):
            x = to_real(box.x.lo + (box.x.hi - box.x.lo) * ix // 10)
            for iv in range(11):
                v = to_real(box.v.lo + (box.v.hi - box.v.lo) * iv // 10)
                self.assertLessEqual(p_lo - 1e-12, x * v)
                self.assertLessEqual(x * v, p_hi + 1e-12)
                rv_exact = max(0.0, x + 0.5 * v)
                self.assertLessEqual(r_lo - 1e-12, rv_exact)
                self.assertLessEqual(rv_exact, r_hi + 1e-12)

    def test_pp0034_ball_trap_all_time_emitter_and_mlp_width_guards(self):
        # Malformed MLP row/layer widths must fail closed
        bad_row_mlp = DyadicMLP(
            hidden=[DyadicLayer(weights=[[Q_WEIGHT_STEP]], bias=[0])],
            out_weights=[Q_WEIGHT_STEP],
            out_bias=0,
        )
        self.assertFalse(is_q4_11_mlp(bad_row_mlp))
        bad_out_mlp = DyadicMLP(
            hidden=[DyadicLayer(weights=[[Q_WEIGHT_STEP, 0], [0, Q_WEIGHT_STEP]], bias=[0, 0])],
            out_weights=[Q_WEIGHT_STEP],
            out_bias=0,
        )
        self.assertFalse(is_q4_11_mlp(bad_out_mlp))
        zero_mlp = DyadicMLP(hidden=[], out_weights=[], out_bias=0)
        self.assertTrue(is_q4_11_mlp(zero_mlp))

        # Exact PP-0034 width-8 Q4.11 Duffing controller & Lyapunov certificate replay
        ctrl = DyadicMLP(
            hidden=[
                DyadicLayer(
                    weights=[
                        [1271808, -818688],
                        [59904, 202240],
                        [-856576, 3584],
                        [521728, 979456],
                        [156672, 604160],
                        [385024, 802304],
                        [0, 0],
                        [-7680, -56320],
                    ],
                    bias=[230400, 117248, -14848, 459776, 367104, 377856, -7680, -160256],
                )
            ],
            out_weights=[872448, -152064, 581632, -945664, -422400, -646144, 0, 0],
            out_bias=624128,
        )
        spec = LyapCertSpec(
            params=DuffingZOHParams(65536, 32768, 1040384, 4194304),
            controller=ctrl,
            quad_lyap=QuadLyap(1793024, 613376, 808448),
            neural_lyap=None,
            domain=QBox2(QBox1(-786432, 786432), QBox1(-1048576, 1048576)),
            ball=QBox2(QBox1(-65536, 65536), QBox1(-65536, 65536)),
            sublevel_c=524288,
            eta=160,
        )
        self.assertTrue(check_ball_in_domain(spec))
        self.assertTrue(check_ball_trap(spec, 16384))
        self.assertFalse(check_ball_trap(spec, 100))

        # Invalid neural_lyap must fail check_ball_in_domain
        bad_spec = LyapCertSpec(
            params=spec.params,
            controller=spec.controller,
            quad_lyap=spec.quad_lyap,
            neural_lyap=bad_row_mlp,
            domain=spec.domain,
            ball=spec.ball,
            sublevel_c=spec.sublevel_c,
            eta=spec.eta,
        )
        self.assertFalse(check_ball_in_domain(bad_spec))

        ok, tree, failures = build_cert_tree(spec, max_leaves=4096, min_width=256)
        self.assertTrue(ok)
        self.assertEqual(failures, [])
        self.assertEqual(tree.leaf_count(), 592)
        self.assertTrue(verify_tree_exact(spec, spec.domain, tree))

        tight = tighten_eta_and_audit(spec, tree)
        self.assertEqual(spec.eta, 160)
        self.assertTrue(tight["bias_1lsb_minus_rejected"])
        self.assertTrue(check_leaf_path(spec, [tuple(p) for p in tight["tightest_path"]]))
        relu_stats = check_nonlinear_relu_activity(spec)
        self.assertEqual(relu_stats["switching_neurons_in_basin"], 6)

        # Verify flag-based CLI (--cert, --out-lean, --out-web) & all-time Theorem.lean emission
        bundle = {
            "summary": {
                "leaves": tree.leaf_count(),
                "depth": tree.depth(),
                "counts": tree.counts_by_kind(),
                "sha256": spec_sha256(spec),
                **tight,
                "relu_activity": relu_stats,
                "passive_baseline": {"passive_verified": False},
            },
            "spec": asdict(spec),
            "tree": tree_to_dict(tree),
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cert_p = root / "duffing_cert.json"
            lean_dir = root / "DuffingCert"
            web_p = root / "control-cert.json"
            cert_p.write_text(json.dumps(bundle), encoding="utf-8")
            emit_shards_main(
                [
                    "--cert",
                    str(cert_p),
                    "--out-lean",
                    str(lean_dir),
                    "--out-web",
                    str(web_p),
                    "--shards",
                    "4",
                ]
            )
            spec_lean = (lean_dir / "Spec.lean").read_text(encoding="utf-8")
            thm_lean = (lean_dir / "Theorem.lean").read_text(encoding="utf-8")
            self.assertIn("theorem duffing_ball_trap_ok : checkBallTrap duffingSpec 16384 = true", spec_lean)
            self.assertIn("theorem duffing_tightest_leaf_ok : checkLeafPath duffingSpec duffingTightestPath = true", spec_lean)
            self.assertIn("zoh_practical_stability_all_time", thm_lean)
            self.assertIn("duffing_ball_trap_ok", thm_lean)
            self.assertTrue(web_p.is_file())

    def test_vectorized_compiled_ct_bab_bit_exact_parity(self) -> None:
        spec = _pp0034_spec()
        ok, tree, failures = build_cert_tree(spec, max_leaves=4096, min_width=256)
        self.assertTrue(ok)
        self.assertEqual(failures, [])
        self.assertEqual(tree.leaf_count(), 592)

        # Frontier-batched CT-BaB (single-worker & multi-worker) must produce the bit-identical 592-cell tree
        ok_b, tree_b, f_b = build_cert_tree(spec, max_leaves=4096, min_width=256, batch_size=32)
        self.assertTrue(ok_b)
        self.assertEqual(f_b, [])
        self.assertEqual(tree_to_dict(tree_b), tree_to_dict(tree))

        ok_p, tree_p, f_p = build_cert_tree(spec, max_leaves=4096, min_width=256, batch_size=32, workers=2)
        self.assertTrue(ok_p)
        self.assertEqual(f_p, [])
        self.assertEqual(tree_to_dict(tree_p), tree_to_dict(tree))
        self.assertTrue(verify_tree_exact(spec, spec.domain, tree, workers=2))

        # Collect all 592 leaves + 100 random signed boxes + degenerate/empty boxes
        leaves = []

        def collect(node):
            if node.kind in ("splitX", "splitV"):
                collect(node.left)
                collect(node.right)
            else:
                leaves.append(node.box)

        collect(tree)
        rng = random.Random(20261227)
        probe_boxes = list(leaves)
        for _ in range(100):
            x1, x2 = sorted((rng.randint(-900000, 900000), rng.randint(-900000, 900000)))
            v1, v2 = sorted((rng.randint(-1200000, 1200000), rng.randint(-1200000, 1200000)))
            probe_boxes.append(QBox2(QBox1(x1, x2), QBox1(v1, v2)))
        probe_boxes.append(QBox2(QBox1(100, 100), QBox1(-200, -200)))  # point box
        probe_boxes.append(QBox2(QBox1(100, -100), QBox1(0, 100)))     # empty box

        ref_diags = [eval_box_diagnostics_reference(spec, b) for b in probe_boxes]
        batch_1 = eval_boxes_batch(spec, probe_boxes, workers=1)
        batch_2 = eval_boxes_batch(spec, probe_boxes, workers=2, parallel_threshold=64)
        self.assertEqual(batch_1, ref_diags)
        self.assertEqual(batch_2, ref_diags)

        # Bit-exact parity across 2-layer MLP, non-empty neural_lyap, unclamped & tight clamp, empty hidden
        deep_mlp = DyadicMLP(
            hidden=[
                DyadicLayer(weights=[[51200, -25600], [-10240, 30720]], bias=[5120, -2560]),
                DyadicLayer(weights=[[15360, 20480], [-5120, 10240]], bias=[-1024, 2048]),
            ],
            out_weights=[10240, -15360],
            out_bias=4096,
        )
        zero_mlp = DyadicMLP(hidden=[], out_weights=[], out_bias=5120)
        lin_mlp = DyadicMLP(hidden=[], out_weights=[5120, -10240], out_bias=0)
        for u_cl in (0, 262144, 4194304):
            for c_net in (spec.controller, deep_mlp, zero_mlp, lin_mlp):
                for nl_net in (None, spec.controller, deep_mlp):
                    s2 = LyapCertSpec(
                        params=DuffingZOHParams(65536, 32768, 1040384, u_cl),
                        controller=c_net,
                        quad_lyap=spec.quad_lyap,
                        neural_lyap=nl_net,
                        domain=spec.domain,
                        ball=spec.ball,
                        sublevel_c=spec.sublevel_c,
                        eta=spec.eta,
                    )
                    comp = CompiledLyapSpec.from_spec(s2)
                    for b in probe_boxes[:20]:
                        self.assertEqual(comp.eval_box(b), eval_box_diagnostics_reference(s2, b))

        # Opt-in sensitivity heuristic produces a verified certificate; invalid params fail closed
        ok_s, tree_s, f_s = build_cert_tree(spec, max_leaves=4096, min_width=256, split_heuristic="sensitivity")
        self.assertTrue(ok_s)
        self.assertEqual(f_s, [])
        self.assertTrue(verify_tree_exact(spec, spec.domain, tree_s))
        with self.assertRaises(ValueError):
            build_cert_tree(spec, split_heuristic="unknown_mode")
        with self.assertRaises(ValueError):
            build_cert_tree(spec, batch_size=0)
        with self.assertRaises(ValueError):
            build_cert_tree(spec, workers=0)

    def test_heartbeat_balanced_sharding_bounds_and_fail_closed_guards(self) -> None:
        spec = _pp0034_spec()
        ok, tree, _ = build_cert_tree(spec, max_leaves=4096, min_width=256)
        self.assertTrue(ok)
        tight = tighten_eta_and_audit(spec, tree)
        spec_d = asdict(spec)
        tree_d = tree_to_dict(tree)
        dom_d = spec_d["domain"]

        # Estimator-balanced sharding keeps every shard <= 200,000 estimated hb and conserves all 592 leaves
        _, shards_hb = partition_into_shards(
            tree_d,
            dom_d,
            target_shards=16,
            spec=spec_d,
            max_heartbeats_per_shard=DEFAULT_MAX_HEARTBEATS_PER_SHARD,
            balance_by="heartbeats",
        )
        self.assertEqual(
            audit_shard_heartbeat_balance(
                shards_hb,
                max_heartbeats_per_shard=DEFAULT_MAX_HEARTBEATS_PER_SHARD,
                expected_total_leaves=592,
            ),
            [],
        )
        hb_max = max(sh["estimated_heartbeats"] for sh in shards_hb)
        self.assertLessEqual(hb_max, DEFAULT_MAX_HEARTBEATS_PER_SHARD)

        # Legacy unguarded leaf-count sharding at 16 shards exceeds 200k estimated hb on Shard03
        _, shards_legacy = partition_into_shards(
            tree_d,
            dom_d,
            target_shards=16,
            spec=spec_d,
            max_heartbeats_per_shard=None,
            balance_by="leaves",
        )
        legacy_max = max(sh["estimated_heartbeats"] for sh in shards_legacy)
        self.assertGreater(legacy_max, DEFAULT_MAX_HEARTBEATS_PER_SHARD)
        self.assertLess(hb_max, legacy_max)

        # Asymmetric synthetic tree: 128 outsideSublevel leaves vs 32 decrease leaves (4 shards)
        # Estimator-balanced sharding splits the expensive decrease subtree first, beating leaf-count sharding
        def mk_balanced(kind: str, depth: int, lo: int = 0, hi: int = 1024) -> dict:
            if depth == 0:
                return {"kind": kind}
            mid = (lo + hi) // 2
            return {
                "kind": "splitX",
                "mid": mid,
                "left": mk_balanced(kind, depth - 1, lo, mid),
                "right": mk_balanced(kind, depth - 1, mid, hi),
            }

        asym_tree = {
            "kind": "splitV",
            "mid": 0,
            "left": mk_balanced("outsideSublevel", 7, -1024, 1024),   # 128 cheap leaves (~45k estimated hb)
            "right": mk_balanced("decrease", 5, -1024, 1024),         # 32 expensive leaves (~75k estimated hb)
        }
        asym_dom = {"x": {"lo": -1024, "hi": 1024}, "v": {"lo": -1024, "hi": 1024}}
        _, sh_asym_hb = partition_into_shards(
            asym_tree, asym_dom, target_shards=4, spec=spec_d, max_heartbeats_per_shard=None, balance_by="heartbeats"
        )
        _, sh_asym_lv = partition_into_shards(
            asym_tree, asym_dom, target_shards=4, spec=spec_d, max_heartbeats_per_shard=None, balance_by="leaves"
        )
        self.assertLess(
            max(s["estimated_heartbeats"] for s in sh_asym_hb),
            max(s["estimated_heartbeats"] for s in sh_asym_lv),
        )
        self.assertEqual(estimate_tree_heartbeats(asym_tree, spec_d), sum(s["estimated_heartbeats"] for s in sh_asym_hb) + 3 * 35)

        # Negative controls: impossible heartbeat budget & audit violations fail closed
        single_dec_hb = estimate_leaf_heartbeats("decrease", spec_d)
        self.assertGreater(single_dec_hb, 1000)
        with self.assertRaises(ShardHeartbeatBudgetError):
            partition_into_shards(tree_d, dom_d, target_shards=16, spec=spec_d, max_heartbeats_per_shard=single_dec_hb - 1)
        with self.assertRaises(ShardHeartbeatBudgetError):
            partition_into_shards(tree_d, dom_d, target_shards=16, spec=spec_d, max_heartbeats_per_shard=0)

        self.assertTrue(audit_shard_heartbeat_balance([], max_heartbeats_per_shard=200_000))
        self.assertTrue(audit_shard_heartbeat_balance(shards_legacy, max_heartbeats_per_shard=200_000))
        self.assertTrue(audit_shard_heartbeat_balance(shards_hb, max_heartbeats_per_shard=200_000, expected_total_leaves=591))

        # Full emit_all_lean respects budget & rejects impossible budget and 1-LSB tamper fail-closed
        bundle = {
            "summary": {
                "leaves": tree.leaf_count(),
                "depth": tree.depth(),
                "counts": tree.counts_by_kind(),
                "sha256": spec_sha256(spec),
                **tight,
                "relu_activity": check_nonlinear_relu_activity(spec),
                "passive_baseline": {"passive_verified": False},
            },
            "spec": spec_d,
            "tree": tree_d,
        }
        with tempfile.TemporaryDirectory() as td:
            info = emit_all_lean(bundle, Path(td) / "ok", target_shards=16, max_heartbeats_per_shard=200_000)
            self.assertLessEqual(info["max_shard_heartbeats"], 200_000)
            self.assertEqual(info["leaves"], 592)
            with self.assertRaises(ShardHeartbeatBudgetError):
                emit_all_lean(bundle, Path(td) / "too_tight", target_shards=16, max_heartbeats_per_shard=500)

            bad_bundle = copy.deepcopy(bundle)
            bad_bundle["spec"]["controller"]["out_bias"] -= Q_WEIGHT_STEP
            with self.assertRaises(ValueError):
                emit_all_lean(bad_bundle, Path(td) / "tampered", target_shards=16)


if __name__ == "__main__":
    unittest.main()
