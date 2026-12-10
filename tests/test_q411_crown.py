"""Unit tests for Q4.11 CROWN Aff2 parity with Lean 4 and BSP sharding soundness."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from control.emit_lean_shards import emit_all_lean, main as emit_shards_main
from control.q411_crown import (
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
    is_q4_11_int,
    is_q4_11_mlp,
    quantize_q4_11,
    spec_sha256,
    tighten_eta_and_audit,
    to_real,
    tree_to_dict,
    verify_tree_exact,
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


if __name__ == "__main__":
    unittest.main()
