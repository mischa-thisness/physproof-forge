#!/usr/bin/env python3
"""The wave-2 GPU scripts publish measured verdicts, and charge the KL only for weights that are noisy."""
from __future__ import annotations

import ast
import math
from types import SimpleNamespace
import unittest

from campaigns import overnight_wave2_gpu_sweep as sweep


def _tree(build) -> ast.Module:
    return ast.parse(build(sku_name="T4", cu_hr=1.0))


def _load(tree: ast.Module, name: str, env: dict):
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], []), name, "exec"), env)
    return env[name]


class TestBurstF08GpuSweep(unittest.TestCase):
    def test_false_alarm_verdict_follows_the_measured_rate(self) -> None:
        source = sweep.build_u1_mdl596_script(sku_name="T4", cu_hr=1.0)
        verdict = _load(ast.parse(source), "fpr_verdict", {"ALPHA": 0.05})
        self.assertEqual([verdict(0.01), verdict(0.05), verdict(0.09)], ["SAFE", "SAFE", "BREACH"])
        for fixed in ("(BREACH!)", "(SAFE)", "% SAFE", "% BREACH"):
            self.assertNotIn(fixed, source)

    def test_empty_safe_set_scores_zero(self) -> None:
        tree = _tree(sweep.build_u3_ctrl_crown_script)
        value = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "cbf_pct"
        )
        self.assertIsInstance(value, ast.IfExp)
        self.assertEqual(ast.literal_eval(value.orelse), 0.0)

    def test_noise_reaches_every_weight_that_the_kl_charges(self) -> None:
        calls = []
        torch = SimpleNamespace(
            exp=math.exp,
            clamp=lambda v, lo, hi: max(lo, min(hi, v)),
            randn_like=lambda p: 1.0,
            func=SimpleNamespace(functional_call=lambda *args: calls.append(args) or "logits"),
        )
        forward = _load(_tree(sweep.build_u1_mdl596_script), "forward", {"torch": torch})
        weights = {"log_sigma": -3.5, "emb.weight": 1.0, "pos": 2.0, "head.bias": 3.0}
        net = SimpleNamespace(log_sigma=weights["log_sigma"], named_parameters=lambda: weights.items())
        self.assertEqual(forward(net, "x"), "logits")
        _module, drawn, args, kwargs = calls[0]
        sigma = math.exp(-3.5)
        self.assertEqual(drawn, {n: p + sigma for n, p in weights.items() if n != "log_sigma"})
        self.assertEqual((args, kwargs), (("x",), {"add_noise": False}))


if __name__ == "__main__":
    unittest.main()
