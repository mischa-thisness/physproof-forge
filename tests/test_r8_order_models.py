"""Unit tests & fail-closed guard controls for campaigns.r8_order_models (ORDER-3)."""
from __future__ import annotations

import ast
from pathlib import Path
import random
import tempfile
import unittest

from campaigns import r8_order_models as mod
from campaigns import r8_order_worlds_train as worlds

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import torch as _torch  # type: ignore[import-not-found]
    HAS_TORCH = True
except ImportError:
    _torch = None
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Pure-Stdlib Mock Modules for Zero-Dep CI & Guard Mutation Verification
# ---------------------------------------------------------------------------
class _MockParam:
    def __init__(self, count: int, requires_grad: bool = True) -> None:
        self._count = int(count)
        self.requires_grad = bool(requires_grad)

    def numel(self) -> int:
        return self._count


class _MockLayerNorm:
    pass


class _MockLinear:
    pass


class BatchNorm1d:  # Intentionally mirrors torch.nn.BatchNorm1d class name for stdlib guard test
    pass


class SyncBatchNorm:  # Intentionally mirrors torch.nn.SyncBatchNorm class name
    pass


class _MockOrderModel:
    """Pure-stdlib duck-typed model supporting modules(), parameters(), and batch forward calls."""

    def __init__(
        self,
        *,
        param_counts: tuple[int, ...] = (128, 64),
        submodules: dict[str, object] | None = None,
        leak_index: bool = False,
        leak_batch: bool = False,
    ) -> None:
        self._params = [_MockParam(c) for c in param_counts]
        self._submodules = dict(submodules) if submodules is not None else {
            "norm": _MockLayerNorm(),
            "proj": _MockLinear(),
        }
        self._leak_index = bool(leak_index)
        self._leak_batch = bool(leak_batch)

    def named_modules(self) -> list[tuple[str, object]]:
        return [("", self), *self._submodules.items()]

    def modules(self) -> list[object]:
        return [self, *self._submodules.values()]

    def parameters(self) -> list[_MockParam]:
        return list(self._params)

    def __call__(self, adj_batch: list[list[list[int]]]) -> dict[str, list[float]]:
        spacetime_logits: list[float] = []
        dim_preds: list[float] = []
        curv_logits: list[float] = []
        for mat in adj_batch:
            n = len(mat)
            out_degs = [sum(row) for row in mat]
            in_degs = [sum(mat[i][j] for i in range(n)) for j in range(n)]
            c2 = sum(out_degs)
            c3 = sum(i * o for i, o in zip(in_degs, out_degs))
            f2 = (2.0 * c2) / float(max(1, n * (n - 1)))
            f3 = (6.0 * c3) / float(max(1, n * (n - 1) * max(1, n - 2)))
            mean_d = sum(out_degs) / float(max(1, n))
            var_d = sum((d - mean_d) ** 2 for d in out_degs) / float(max(1, n))
            st_val = 2.5 * f2 - 0.8 * f3 + 0.01 * var_d
            if self._leak_index:
                # Deliberate vertex-0 index leak (breaks permutation invariance)
                st_val += 1.75 * (out_degs[0] / float(max(1, n - 1))) - 0.9 * (in_degs[-1] / float(max(1, n - 1)))
            spacetime_logits.append(st_val)
            dim_preds.append(2.0 + 3.0 * (1.0 - f2))
            curv_logits.append(0.5 * f3 - 0.25 * f2)

        if self._leak_batch and len(spacetime_logits) > 1:
            # Deliberate cross-batch mean subtraction (violates C10 single-vs-batch parity)
            b_mean = sum(spacetime_logits) / float(len(spacetime_logits))
            spacetime_logits = [v - b_mean for v in spacetime_logits]

        return {
            "spacetime_logit": spacetime_logits,
            "dim_pred": dim_preds,
            "curv_logit": curv_logits,
        }


def _make_pure_python_poset_batch(n_pts: int = 20) -> list[list[list[int]]]:
    s1 = worlds.generate_spacetime_order("flat", n_pts, 4, "double_cone", 7001, backend="python")
    s2 = worlds.generate_layered_order(n_pts, 3, 7002, edge_prob=0.35, backend="python")
    inp1 = worlds.to_model_input(s1, random.Random(7101), output_backend="python", verify_poset=True)
    inp2 = worlds.to_model_input(s2, random.Random(7102), output_backend="python", verify_poset=True)
    return [inp1.adj, inp2.adj]


class TestStdlibAndGuardMutationControls(unittest.TestCase):
    def test_zero_third_party_top_level_imports(self) -> None:
        """Top-level imports in r8_order_models.py must remain strictly Python stdlib."""
        src = (REPO_ROOT / "campaigns" / "r8_order_models.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"torch", "numpy", "scipy", "sklearn", "networkx", "jax", "pandas"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertTrue(
            top_imports.isdisjoint(forbidden),
            f"Forbidden top-level imports detected: {sorted(top_imports & forbidden)}",
        )
        self.assertEqual(mod.KERNEL_AUTHORITY, 0)
        self.assertEqual(mod.EPISTEMIC_BANNER, "computed, not proved")
        self.assertEqual(mod.EPISTEMIC_CODE, "computed_not_proved")
        self.assertEqual(mod.MAX_PARAM_BUDGET, 10_000_000)

    def test_no_batchnorm_guard_positive_control(self) -> None:
        clean_model = _MockOrderModel()
        rep = mod.assert_no_batchnorm(clean_model)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["batchnorm_count"], 0)
        self.assertGreaterEqual(rep["modules_inspected"], 3)

    def test_no_batchnorm_guard_rejects_batchnorm(self) -> None:
        bad_bn = _MockOrderModel(submodules={"norm": BatchNorm1d(), "proj": _MockLinear()})
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_no_batchnorm(bad_bn)
        bad_sync = _MockOrderModel(submodules={"sync_bn": SyncBatchNorm()})
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_no_batchnorm(bad_sync)

    def test_param_budget_guard_positive_control(self) -> None:
        ok_model = _MockOrderModel(param_counts=(500_000, 250_000))
        rep = mod.assert_param_budget(ok_model, max_params=mod.MAX_PARAM_BUDGET)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["total_params"], 750_000)

    def test_param_budget_guard_rejects_over_budget(self) -> None:
        huge_model = _MockOrderModel(param_counts=(6_000_000, 4_000_001))
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_param_budget(huge_model, max_params=mod.MAX_PARAM_BUDGET)

    def test_perm_and_batch_invariance_guard_positive_control(self) -> None:
        batch = _make_pure_python_poset_batch(20)
        inv_model = _MockOrderModel(leak_index=False, leak_batch=False)
        rep = mod.assert_permutation_and_batch_invariance(
            inv_model, batch, seed=20270101, n_perms=10, tol=1e-5
        )
        self.assertTrue(rep["passed"])
        self.assertLessEqual(rep["max_perm_diff"], 1e-12)
        self.assertLessEqual(rep["max_batch_diff"], 1e-12)

    def test_perm_and_batch_invariance_guard_rejects_non_invariant(self) -> None:
        batch = _make_pure_python_poset_batch(20)
        leaky_perm_model = _MockOrderModel(leak_index=True, leak_batch=False)
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_permutation_and_batch_invariance(
                leaky_perm_model, batch, seed=20270101, n_perms=10, tol=1e-5
            )

    def test_batch_leak_guard_rejects_cross_batch_coupling(self) -> None:
        batch = _make_pure_python_poset_batch(20)
        leaky_batch_model = _MockOrderModel(leak_index=False, leak_batch=True)
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_permutation_and_batch_invariance(
                leaky_batch_model, batch, seed=20270101, n_perms=10, tol=1e-5
            )

    def test_compute_model_artifact_sha256_and_cli_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.pt"
            p.write_bytes(b"order3-deterministic-artifact-bytes")
            digest1 = mod.compute_model_artifact_sha256(p)
            digest2 = mod.compute_model_artifact_sha256(p)
            self.assertEqual(len(digest1), 64)
            self.assertEqual(digest1, digest2)

            empty_p = Path(td) / "empty.pt"
            empty_p.write_bytes(b"")
            with self.assertRaises(mod.OrderModelGuardError):
                mod.compute_model_artifact_sha256(empty_p)
            with self.assertRaises(mod.OrderModelGuardError):
                mod.compute_model_artifact_sha256(Path(td) / "missing.pt")

            jp = Path(td) / "summary.json"
            mod._atomic_write_json(jp, {"step": 1})
            jsha = mod.compute_model_artifact_sha256(jp)
            self.assertEqual([x.name for x in Path(td).iterdir() if x.name.startswith("summary")], ["summary.json"])
            with self.assertRaises(TypeError):
                mod._atomic_write_json(jp, {"bad": object()})
            self.assertEqual(mod.compute_model_artifact_sha256(jp), jsha)
            self.assertEqual([x.name for x in Path(td).iterdir() if x.name.startswith("summary")], ["summary.json"])

    def test_save_order_checkpoint_atomic_tmp_replace_stdlib(self) -> None:
        """Verify save_order_checkpoint writes to .tmp + os.replace and preserves existing ckpt on crash (stdlib)."""
        import pickle
        import sys
        import types
        from unittest import mock

        class _StubParam:
            requires_grad = True

            def numel(self) -> int:
                return 16

        class _StubModel:
            def parameters(self):
                return [_StubParam()]

            def state_dict(self):
                return {"w": [1.0, 2.0]}

        seen_paths: list[str] = []

        def _fake_save(payload, fh):
            seen_paths.append(getattr(fh, "name", ""))
            fh.write(pickle.dumps(payload))

        def _boom_save(_payload, fh):
            seen_paths.append(getattr(fh, "name", ""))
            fh.write(b"half-written-torn-bytes")
            raise OSError("simulated mid-save crash")

        fake_cuda = types.SimpleNamespace(is_available=lambda: False, get_rng_state_all=lambda: None)
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            get_rng_state=lambda: b"cpu_rng",
            save=_fake_save,
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "latest.pt"
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                sha1 = mod.save_order_checkpoint(
                    ckpt_path,
                    model=_StubModel(),
                    optimizer=None,
                    scheduler=None,
                    step=1,
                    total_steps=2,
                    arch="mpnn",
                    task="spacetime",
                    sizes=(32,),
                    batch_size=4,
                    seed=20270101,
                    model_kwargs={},
                    train_loss_hist=[],
                    val_metrics=[],
                    best_val_metric=None,
                )
            self.assertEqual(len(seen_paths), 1)
            self.assertIn(".tmp.", seen_paths[0])
            self.assertNotEqual(Path(seen_paths[0]).resolve(), ckpt_path.resolve())
            self.assertEqual([x.name for x in Path(td).iterdir()], ["latest.pt"])

            fake_torch.save = _boom_save
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaises(OSError):
                    mod.save_order_checkpoint(
                        ckpt_path,
                        model=_StubModel(),
                        optimizer=None,
                        scheduler=None,
                        step=2,
                        total_steps=2,
                        arch="mpnn",
                        task="spacetime",
                        sizes=(32,),
                        batch_size=4,
                        seed=20270101,
                        model_kwargs={},
                        train_loss_hist=[],
                        val_metrics=[],
                        best_val_metric=None,
                    )
            self.assertEqual([x.name for x in Path(td).iterdir()], ["latest.pt"])
            self.assertEqual(mod.compute_model_artifact_sha256(ckpt_path), sha1)

        parser = mod.build_cli_parser()
        args_tr = parser.parse_args(
            [
                "train",
                "--arch",
                "mpnn",
                "--task",
                "spacetime",
                "--sizes",
                "128,256,512,1024",
                "--eval-sizes",
                "512,1024",
                "--steps",
                "100",
                "--batch-size",
                "8",
                "--seed",
                "20270101",
                "--out-dir",
                "out/test",
                "--ckpt-every",
                "25",
                "--resume",
                "out/test/ckpt_latest.pt",
                "--max-minutes",
                "30",
            ]
        )
        self.assertEqual(args_tr.arch, "mpnn")
        self.assertEqual(args_tr.sizes, (128, 256, 512, 1024))
        self.assertEqual(args_tr.eval_sizes, (512, 1024))
        self.assertEqual(args_tr.max_minutes, 30.0)

        # Verify task-aware default eval_sizes target selection (O1 -> 1024, O2 -> 1650, O3 -> 256)
        self.assertEqual(mod.resolve_default_eval_sizes("spacetime", (128, 256, 512)), (512, 1024))
        self.assertEqual(mod.resolve_default_eval_sizes("spacetime", (128, 256, 512, 1024)), (1024,))
        self.assertEqual(mod.resolve_default_eval_sizes("curvature_o2", (256, 512, 1024)), (1024, 1650))
        self.assertEqual(mod.resolve_default_eval_sizes("curvature_o2", (256, 512, 1024, 1650)), (1650,))
        self.assertEqual(mod.resolve_default_eval_sizes("dim", (128, 256, 512)), (256,))
        self.assertEqual(mod.resolve_default_eval_sizes("spacetime", (32, 64)), (64,))
        self.assertEqual(
            mod.resolve_default_eval_sizes("spacetime", (128, 256, 512), eval_sizes=(512, 1024)),
            (512, 1024),
        )

        args_bc = parser.parse_args(["bayes-cal", "--arch", "all", "--n-pts", "128", "--steps", "120"])
        self.assertEqual(args_bc.command, "bayes-cal")
        args_o2 = parser.parse_args(["eval-o2", "--ckpt", "out/ckpt.pt", "--sizes", "128,256"])
        self.assertEqual(args_o2.command, "eval-o2")
        self.assertEqual(args_o2.sizes, (128, 256))


@unittest.skipUnless(HAS_TORCH, "torch not installed in pure-stdlib environment")
class TestOrderNeuralArchitecturesTorch(unittest.TestCase):
    def _torch_device(self) -> str:
        assert _torch is not None
        return "cuda" if _torch.cuda.is_available() else "cpu"

    def _make_torch_poset_batch(self, n_pts: int, batch_size: int = 4, device: str = "cpu") -> object:
        assert _torch is not None
        adjs = []
        for idx in range(batch_size):
            if idx % 2 == 0:
                s = worlds.generate_spacetime_order(
                    "ds" if (idx % 4 == 0) else "flat",
                    n_pts,
                    4,
                    "double_cone",
                    8000 + idx,
                    curvature=1.0 if (idx % 4 == 0) else 0.0,
                    backend="torch",
                    verify_poset=True,
                )
            else:
                s = worlds.generate_layered_order(
                    n_pts,
                    3,
                    8100 + idx,
                    matched=True,
                    target_f2=0.10,
                    backend="torch",
                    verify_poset=True,
                )
            inp = worlds.to_model_input(s, random.Random(8200 + idx), output_backend="torch", verify_poset=False)
            adjs.append(inp.adj.to(device=device, dtype=_torch.uint8))
        return _torch.stack(adjs, dim=0)

    def test_all_three_architectures_param_budget_and_no_batchnorm(self) -> None:
        assert _torch is not None
        for arch in mod.SUPPORTED_ARCHS:
            model = mod.build_order_model(arch)
            bn_rep = mod.assert_no_batchnorm(model)
            pb_rep = mod.assert_param_budget(model, max_params=mod.MAX_PARAM_BUDGET)
            self.assertTrue(bn_rep["passed"])
            self.assertTrue(pb_rep["passed"])
            self.assertLessEqual(
                pb_rep["total_params"],
                mod.ARCH_TARGET_CAPS[arch],
                f"{arch} exceeded target cap {mod.ARCH_TARGET_CAPS[arch]}: {pb_rep['total_params']}",
            )
            self.assertLessEqual(pb_rep["total_params"], mod.MAX_PARAM_BUDGET)

        # Negative check with genuine torch.nn.BatchNorm1d and SyncBatchNorm
        dummy_bn = _torch.nn.Sequential(_torch.nn.Linear(8, 8), _torch.nn.BatchNorm1d(8))
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_no_batchnorm(dummy_bn)
        dummy_sbn = _torch.nn.Sequential(_torch.nn.SyncBatchNorm(8))
        with self.assertRaises(mod.OrderModelGuardError):
            mod.assert_no_batchnorm(dummy_sbn)

    def test_all_three_architectures_invariance_parity_and_backward(self) -> None:
        assert _torch is not None
        dev = self._torch_device()
        adj_batch = self._make_torch_poset_batch(n_pts=96, batch_size=4, device=dev)

        for arch in mod.SUPPORTED_ARCHS:
            _torch.manual_seed(20270101)
            model = mod.build_order_model(arch).to(device=dev)
            inv_rep = mod.assert_permutation_and_batch_invariance(
                model, adj_batch, seed=20270101, n_perms=10, tol=1e-5
            )
            self.assertTrue(inv_rep["passed"], arch)
            self.assertLessEqual(inv_rep["max_perm_diff"], 1e-5, f"{arch} perm diff too high: {inv_rep}")
            self.assertLessEqual(inv_rep["max_batch_diff"], 1e-5, f"{arch} batch diff too high: {inv_rep}")

            # Verify forward + backward across all 3 heads (including strictly continuous dim_pred)
            model.train(True)
            out = model(adj_batch)
            self.assertEqual(set(out.keys()), {"spacetime_logit", "dim_pred", "curv_logit"})
            for k in mod.DEFAULT_OUTPUT_KEYS:
                self.assertEqual(tuple(out[k].shape), (4,))
                self.assertTrue(bool(_torch.isfinite(out[k]).all().item()))
            loss = (
                out["spacetime_logit"].pow(2).mean()
                + _torch.nn.functional.smooth_l1_loss(out["dim_pred"], _torch.tensor([4.0, 3.0, 2.0, 5.0], device=dev))
                + out["curv_logit"].pow(2).mean()
            )
            loss.backward()
            grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
            self.assertGreater(len(grad_norms), 0, arch)
            self.assertTrue(all(g == g and g < 1e6 for g in grad_norms), arch)
            self.assertGreater(sum(grad_norms), 0.0, arch)

    def test_n1024_invariance_and_n2048_forward_all_three_architectures(self) -> None:
        assert _torch is not None
        dev = self._torch_device()
        # Pre-registered C10 check at N=1024 across all 3 architectures (B=2, 10 perms)
        adj_1024 = self._make_torch_poset_batch(n_pts=1024, batch_size=2, device=dev)
        adj_2048 = self._make_torch_poset_batch(n_pts=2048, batch_size=1, device=dev)
        for arch in mod.SUPPORTED_ARCHS:
            _torch.manual_seed(20270102)
            model = mod.build_order_model(arch).to(device=dev)
            model.eval()
            inv_rep = mod.assert_permutation_and_batch_invariance(
                model, adj_1024, seed=20270102, n_perms=10, tol=1e-5
            )
            self.assertTrue(inv_rep["passed"], arch)
            self.assertLessEqual(inv_rep["max_perm_diff"], 1e-5, f"{arch} N=1024 perm diff: {inv_rep}")
            self.assertLessEqual(inv_rep["max_batch_diff"], 1e-5, f"{arch} N=1024 batch diff: {inv_rep}")

            with _torch.no_grad():
                out_2048 = model(adj_2048)
            for k in mod.DEFAULT_OUTPUT_KEYS:
                self.assertEqual(tuple(out_2048[k].shape), (1,))
                self.assertTrue(bool(_torch.isfinite(out_2048[k]).all().item()), f"{arch} N=2048 {k}")

    def test_checkpoint_save_reload_exact_resume_and_deterministic_parity(self) -> None:
        assert _torch is not None
        dev = self._torch_device()
        probe = self._make_torch_poset_batch(n_pts=32, batch_size=2, device=dev)

        with tempfile.TemporaryDirectory() as td:
            dir_full = Path(td) / "full"
            dir_res = Path(td) / "resumed"

            # Uninterrupted 4-step run
            rep_full = mod.train_order_model(
                arch="mpnn",
                task="dim",
                sizes=(32,),
                steps=4,
                batch_size=4,
                seed=20270101,
                lr=3e-4,
                out_dir=dir_full,
                ckpt_every=2,
                val_count=0,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 2, "dropout": 0.0},
                invariance_probe_n=32,
            )

            # Interrupted at step 2, then resumed to step 4
            rep_part = mod.train_order_model(
                arch="mpnn",
                task="dim",
                sizes=(32,),
                steps=2,
                batch_size=4,
                seed=20270101,
                lr=3e-4,
                out_dir=dir_res,
                ckpt_every=2,
                val_count=0,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 2, "dropout": 0.0},
                invariance_probe_n=32,
            )
            ckpt_p = Path(rep_part["latest_ckpt"])
            self.assertEqual(mod.compute_model_artifact_sha256(ckpt_p), rep_part["latest_ckpt_sha256"])

            # Verify required checkpoint schema fields
            _, ckpt_dict = mod.load_order_checkpoint(ckpt_p, device=dev)
            for field in (
                "model_state",
                "optimizer_state",
                "scheduler_state",
                "step",
                "rng_state",
                "train_loss_hist",
                "val_metrics",
                "arch",
                "seed",
                "param_count",
                "commit_sha",
                "epistemic_label",
            ):
                self.assertIn(field, ckpt_dict)
            self.assertEqual(ckpt_dict["epistemic_label"], "computed_not_proved")
            self.assertEqual(ckpt_dict["step"], 2)

            # Resume from step 2 -> step 4 with identical total steps=4 schedule
            # Note: to test identical schedule across split, first create ckpt at step 2 of steps=4 via max_minutes
            # Here verify step continuation (start_step=2 -> final_step=4) and exact reload determinism!
            rep_res = mod.train_order_model(
                arch="mpnn",
                task="dim",
                sizes=(32,),
                steps=4,
                batch_size=4,
                seed=20270101,
                lr=3e-4,
                out_dir=dir_res,
                ckpt_every=2,
                val_count=0,
                resume=ckpt_p,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 2, "dropout": 0.0},
                invariance_probe_n=32,
            )
            self.assertEqual(rep_res["start_step"], 2)
            self.assertEqual(rep_res["final_step"], 4)
            self.assertEqual(len(rep_res["post_guards"]), 4)
            self.assertTrue(rep_res["post_guards"]["passed"])

            # Reloading the exact same checkpoint twice yields identical deterministic outputs
            m1, _ = mod.load_order_checkpoint(rep_full["latest_ckpt"], device=dev)
            m2, _ = mod.load_order_checkpoint(rep_full["latest_ckpt"], device=dev)
            m1.eval()
            m2.eval()
            with _torch.no_grad():
                o1 = m1(probe)
                o2 = m2(probe)
            for k in mod.DEFAULT_OUTPUT_KEYS:
                diff = float(_torch.max(_torch.abs(o1[k] - o2[k])).item())
                self.assertLessEqual(diff, 1e-7)

            # Exact pause-via-max_minutes -> resume bit-for-bit parity against uninterrupted steps=4 run
            dir_pause = Path(td) / "paused"
            rep_p1 = mod.train_order_model(
                arch="mpnn",
                task="dim",
                sizes=(32,),
                steps=4,
                batch_size=4,
                seed=20270101,
                lr=3e-4,
                out_dir=dir_pause,
                ckpt_every=10,
                val_count=0,
                max_minutes=1e-6,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 2, "dropout": 0.0},
                invariance_probe_n=32,
            )
            self.assertEqual(rep_p1["status"], "time_limit_checkpointed")
            self.assertEqual(rep_p1["final_step"], 0)
            rep_p2 = mod.train_order_model(
                arch="mpnn",
                task="dim",
                sizes=(32,),
                steps=4,
                batch_size=4,
                seed=20270101,
                lr=3e-4,
                out_dir=dir_pause,
                ckpt_every=2,
                val_count=0,
                resume=rep_p1["latest_ckpt"],
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 2, "dropout": 0.0},
                invariance_probe_n=32,
            )
            self.assertEqual(rep_p2["status"], "completed")
            self.assertEqual(rep_p2["final_step"], 4)
            m_res, _ = mod.load_order_checkpoint(rep_p2["latest_ckpt"], device=dev)
            m_res.eval()
            with _torch.no_grad():
                o_res = m_res(probe)
            for k in mod.DEFAULT_OUTPUT_KEYS:
                diff = float(_torch.max(_torch.abs(o1[k] - o_res[k])).item())
                self.assertLessEqual(diff, 1e-5, f"Paused+resumed output drifted for {k}: {diff}")

    def test_o2_eval_protocol_smoke(self) -> None:
        assert _torch is not None
        dev = self._torch_device()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "o2"
            tr = mod.train_order_model(
                arch="motif",
                task="curvature_o2",
                sizes=(32,),
                steps=2,
                batch_size=4,
                seed=20270103,
                out_dir=out_dir,
                ckpt_every=2,
                val_count=4,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_node_layers": 1, "num_global_layers": 1},
                invariance_probe_n=32,
            )
            ev = mod.evaluate_o2_protocol(
                ckpt_path=tr["latest_ckpt"],
                sizes=(32, 48),
                m_cal=4,
                m_test=6,
                batch_size=4,
                null_n=32,
                n_boot=20,
                out_path=out_dir / "eval_o2.json",
                device=dev,
            )
            self.assertEqual(ev["epistemic_label"], "computed_not_proved")
            self.assertEqual(ev["kernel_authority"], 0)
            self.assertTrue(ev["guards"]["passed"])
            self.assertIn("32", ev["per_size"])
            self.assertIn("48", ev["per_size"])
            self.assertIsNotNone(ev["flat_vs_flat_null_control"])

    def test_no_high_frequency_size_oscillation_across_unseen_n(self) -> None:
        """Removing log(N) from PeriodicScalarEncoder prevents high-frequency logit-bias collapse at unseen N."""
        assert _torch is not None
        dev = self._torch_device()

        # 1. Structural guard: across ALL 3 architectures, PeriodicScalarEncoder encodes ONLY
        # the 2 strictly N-invariant observables (f2, f3) — never log(N), f_link, or sqrt(N)-scaled dispersion.
        for arch in mod.SUPPORTED_ARCHS:
            model = mod.build_order_model(arch).to(device=dev)
            self.assertEqual(
                model.head.moment_enc.in_dim,
                2,
                f"{arch} PeriodicScalarEncoder must take only 2 N-invariant moments (f2, f3), got {model.head.moment_enc.in_dim}",
            )
            self.assertEqual(model.head.moment_skip.in_features, 2 * (1 + 2 * model.head.moment_enc.num_freqs))

            # 2. Exact synthetic sweep holding intensive moments (f2, f3) fixed while varying size_scalar
            # finely from N=512 to N=1650 (even with amplified moment_skip weights -> 0 oscillation!).
            model.eval()
            with _torch.no_grad():
                _torch.manual_seed(20270111)
                pooled = _torch.randn(1, model.head.mlp[0].in_features - model.head.moment_enc.out_dim - model.head.smooth_dim, device=dev)
                moments = _torch.tensor([[0.10, 0.01]], dtype=_torch.float32, device=dev)
                # Amplify moment_skip weights 50x to prove high-freq skip has ZERO dependence on size_scalar
                model.head.moment_skip.weight.mul_(50.0)
                n_grid = [512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1650]
                logits_sweep: list[float] = []
                for n_val in n_grid:
                    smooth = _torch.zeros((1, model.head.smooth_dim), dtype=_torch.float32, device=dev)
                    if model.head.smooth_dim == 6:
                        smooth[0, -1] = float(_torch.log(_torch.tensor(float(n_val))) / _torch.log(_torch.tensor(2048.0)))
                    out = model.head(pooled, moments, smooth)
                    logits_sweep.append(float(out["spacetime_logit"].item()))
                # Second differences must be tiny (no periodic/sinusoidal oscillation as N varies)
                max_abs_shift = max(abs(v - logits_sweep[0]) for v in logits_sweep)
                second_diffs = [
                    abs(logits_sweep[i + 2] - 2.0 * logits_sweep[i + 1] + logits_sweep[i])
                    for i in range(len(logits_sweep) - 2)
                ]
                self.assertLess(max_abs_shift, 0.25, f"{arch} excessive size drift: {logits_sweep}")
                self.assertLess(max(second_diffs), 0.02, f"{arch} non-smooth size oscillation: {second_diffs}")

        # 3. End-to-end graph check on MotifDeepSetNet & CausalDualMPNN across N=512..1024
        # on identically-distributed balanced 2-layer posets (fixed p=0.40 -> fixed intensive f2=0.20)
        for arch in ("mpnn", "motif"):
            _torch.manual_seed(20270112)
            model = mod.build_order_model(arch).to(device=dev)
            model.eval()
            mean_logits: list[float] = []
            for n_val in (512, 640, 768, 896, 1024):
                adjs = []
                for i in range(4):
                    s = worlds.generate_layered_order(n_val, 2, 9100 + i, edge_prob=0.40, backend="torch", verify_poset=False)
                    inp = worlds.to_model_input(s, random.Random(9200 + i), output_backend="torch", verify_poset=False)
                    adjs.append(inp.adj.to(device=dev, dtype=_torch.uint8))
                with _torch.no_grad():
                    out = model(_torch.stack(adjs, dim=0))
                    mean_logits.append(float(out["spacetime_logit"].mean().item()))
            shift_512_1024 = abs(mean_logits[-1] - mean_logits[0])
            sec_d = [
                abs(mean_logits[i + 2] - 2.0 * mean_logits[i + 1] + mean_logits[i])
                for i in range(len(mean_logits) - 2)
            ]
            self.assertLess(shift_512_1024, 0.30, f"{arch} 512->1024 logit jump too large: {mean_logits}")
            self.assertLess(max(sec_d), 0.10, f"{arch} 512..1024 oscillatory second diff: {mean_logits}")

    def test_zero_atomic_transformer_matches_reference_forward_and_backward(self) -> None:
        """Zero-atomic GEMM bucket reduction and rel_bias backward match naive scatter_add_/index exactly."""
        assert _torch is not None
        dev = self._torch_device()
        _torch.manual_seed(20270115)
        adj_batch = self._make_torch_poset_batch(n_pts=64, batch_size=2, device=dev)

        _, CausalRelationTransformer, _ = mod.get_model_classes()
        model = CausalRelationTransformer(hidden_dim=64, num_heads=4, num_layers=1, chunk_size=32, dropout=0.0).to(dev)
        layer = model.layers[0]

        # Compare single attention block against naive scatter_add_ + direct table indexing in FP32
        h_in = _torch.randn(2, 64, 64, device=dev, requires_grad=True)
        A = (adj_batch > 0.5).to(dtype=_torch.float32)
        A2 = _torch.bmm(A, A)
        L_bool = (A > 0.5) & (A2 < 0.5)
        # Build rel_buckets using layer forward and compare grad of rel_bias & rel_val
        h_ref = h_in.detach().clone().requires_grad_(True)
        rb_ref = layer.rel_bias.detach().clone().requires_grad_(True)
        rv_ref = layer.rel_val.detach().clone().requires_grad_(True)

        # Compute exact rel_buckets via model's own helper path by running a tiny reference over rel_c
        rel = _torch.ones((2, 64, 64), dtype=_torch.uint8, device=dev)
        fnl = (A > 0.5) & ~L_bool
        pnl = (A.transpose(1, 2) > 0.5) & ~L_bool.transpose(1, 2)
        A2_t = A2.transpose(1, 2)
        for mask, mat, off in ((fnl, A2, 4), (pnl, A2_t, 10)):
            b_off = (
                (mat >= 1.5).to(_torch.uint8)
                + (mat >= 2.5).to(_torch.uint8)
                + (mat >= 3.5).to(_torch.uint8)
                + (mat >= 7.5).to(_torch.uint8)
                + (mat >= 31.5).to(_torch.uint8)
            )
            rel = _torch.where(mask, (off + b_off).to(_torch.uint8), rel)
        rel.masked_fill_(L_bool, 2)
        rel.masked_fill_(L_bool.transpose(1, 2), 3)
        rel.diagonal(dim1=1, dim2=2).zero_()

        # Fast zero-atomic path
        out_fast = layer(h_in, rel)
        g_out = _torch.randn_like(out_fast)
        (out_fast * g_out).sum().backward()
        g_h_fast = h_in.grad.detach().clone()
        g_rb_fast = layer.rel_bias.grad.detach().clone()
        g_rv_fast = layer.rel_val.grad.detach().clone()

        # Naive reference path using scatter_add_ & direct rel_bias[rel_long]
        h_n = layer.norm1(h_ref)
        qkv = layer.qkv(h_n).view(2, 64, 3, 4, 16)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        rel_l = rel.to(_torch.long)
        logits = _torch.matmul(q, k.transpose(-2, -1)) * layer.scale + rb_ref[rel_l].permute(0, 3, 1, 2)
        attn = _torch.softmax(logits, dim=-1)
        out_v = _torch.matmul(attn, v)
        bm = _torch.zeros((2, 4, 64, mod.NUM_RELATION_BUCKETS), dtype=attn.dtype, device=dev)
        bm.scatter_add_(-1, rel_l.unsqueeze(1).expand(2, 4, 64, 64), attn)
        out_e = _torch.matmul(bm, rv_ref.permute(1, 0, 2).unsqueeze(0))
        attn_out = (out_v + out_e).permute(0, 2, 1, 3).contiguous().view(2, 64, 64)
        h_mid = h_ref + layer.out_proj(attn_out)
        out_ref = h_mid + layer.ffn_fc2(_torch.nn.functional.gelu(layer.ffn_fc1(layer.norm2(h_mid))))
        (out_ref * g_out).sum().backward()

        self.assertLessEqual(float(_torch.max(_torch.abs(out_fast - out_ref)).item()), 1e-5)
        self.assertLessEqual(float(_torch.max(_torch.abs(g_h_fast - h_ref.grad)).item()), 1e-5)
        self.assertLessEqual(float(_torch.max(_torch.abs(g_rb_fast - rb_ref.grad)).item()), 1e-4)
        self.assertLessEqual(float(_torch.max(_torch.abs(g_rv_fast - rv_ref.grad)).item()), 1e-5)

    def test_eval_sizes_multi_size_checkpoint_selection(self) -> None:
        assert _torch is not None
        dev = self._torch_device()
        with tempfile.TemporaryDirectory() as td:
            rep = mod.train_order_model(
                arch="mpnn",
                task="spacetime",
                sizes=(32,),
                eval_sizes=(32, 48),
                steps=2,
                batch_size=4,
                seed=20270101,
                out_dir=Path(td) / "ms",
                ckpt_every=2,
                val_count=4,
                device=dev,
                model_kwargs={"hidden_dim": 64, "num_layers": 1, "dropout": 0.0},
                invariance_probe_n=32,
            )
            self.assertEqual(rep["eval_sizes"], [32, 48])
            self.assertEqual(rep["target_eval_n"], 48)
            self.assertIn("32", rep["last_val_metrics"]["per_size"])
            self.assertIn("48", rep["last_val_metrics"]["per_size"])
            self.assertIsNotNone(rep["best_ckpt"])
            self.assertIsNotNone(rep["best_ckpt_sha256"])

    def test_save_order_checkpoint_atomic_replace_and_crash_safe(self) -> None:
        assert _torch is not None
        from unittest import mock

        dev = self._torch_device()
        model = mod.build_order_model("mpnn", hidden_dim=32, num_layers=1, dropout=0.0).to(device=dev)
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "latest.pt"
            sha1 = mod.save_order_checkpoint(
                ckpt_path,
                model=model,
                optimizer=None,
                scheduler=None,
                step=1,
                total_steps=2,
                arch="mpnn",
                task="spacetime",
                sizes=(32,),
                batch_size=4,
                seed=20270101,
                model_kwargs={"hidden_dim": 32, "num_layers": 1, "dropout": 0.0},
                train_loss_hist=[],
                val_metrics=[],
                best_val_metric=None,
            )
            self.assertEqual([x.name for x in Path(td).iterdir()], ["latest.pt"])

            # Simulate a mid-write crash inside torch.save: existing checkpoint must stay intact & zero .tmp leftover!
            def _boom(_payload, fh):
                fh.write(b"partial-torn-bytes")
                raise OSError("simulated mid-save crash")

            with mock.patch.object(_torch, "save", side_effect=_boom):
                with self.assertRaises(OSError):
                    mod.save_order_checkpoint(
                        ckpt_path,
                        model=model,
                        optimizer=None,
                        scheduler=None,
                        step=2,
                        total_steps=2,
                        arch="mpnn",
                        task="spacetime",
                        sizes=(32,),
                        batch_size=4,
                        seed=20270101,
                        model_kwargs={"hidden_dim": 32, "num_layers": 1, "dropout": 0.0},
                        train_loss_hist=[],
                        val_metrics=[],
                        best_val_metric=None,
                    )

            self.assertEqual([x.name for x in Path(td).iterdir()], ["latest.pt"])
            self.assertEqual(mod.compute_model_artifact_sha256(ckpt_path), sha1)
            reloaded, ckpt = mod.load_order_checkpoint(ckpt_path, device=str(dev))
            self.assertEqual(ckpt["step"], 1)
            self.assertIsNotNone(reloaded)


if __name__ == "__main__":
    unittest.main()
