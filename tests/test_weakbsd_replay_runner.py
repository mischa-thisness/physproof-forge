"""Zero-dependency unit & negative-control tests for `campaigns/weakbsd_replay_runner.py`."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from campaigns.colab_runner import SiblingSessionProtectionError  # noqa: E402
from campaigns.weakbsd_replay_runner import (  # noqa: E402
    DEFAULT_JOBS,
    DEFAULT_SESSION_NAME,
    GCE_HIGHMEM_DEFAULT_MACHINE,
    GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
    GLIBC_TUNABLES_MMAP_OFF,
    KERNEL_AUTHORITY,
    OPENAI_MATH_PINNED_SHA,
    PROTECTED_SIBLING_SESSIONS,
    SCHEMA_GCE_HIGHMEM_PLAN,
    K2Metrics,
    RadcomScopingError,
    VMSecretBoundaryError,
    assert_no_vm_secrets_in_payload,
    assert_radcom_scoping_valid,
    assert_weakbsd_session_safe,
    audit_radcom_lakefile_scoping,
    build_engine_rollup_payload,
    build_gce_highmem_create_cmd,
    build_gce_highmem_delete_cmd,
    build_gce_highmem_verify_plan,
    build_replay_plan,
    build_shim_env_vars,
    emit_engine_rollup,
    evaluate_g2_1_canary_gate,
    evaluate_gce_highmem_verdict,
    evaluate_k2_kill_switch,
    generate_olean_nommap_shim_c,
    main as weakbsd_cli_main,
    parse_colab_sessions_output,
    project_replay_eta,
    render_detached_full_replay_script,
    render_module_mode_clay_audit_lean,
    render_stock_leanchecker_fresh_script,
    validate_gce_highmem_vm_name,
    validate_gcs_checkpoint_object,
    verify_gcs_v4_checkpoint_from_host,
)
from guards.pple_receipt import find_pii_or_local_paths  # noqa: E402

_VALID_LAKEFILE_SAMPLE = """
package «oai-math» where
  leanOptions := #[⟨`autoImplicit, false⟩]

def radcomOptions : Array LeanOption := #[
  ⟨`backward.isDefEq.respectTransparency, false⟩
]

lean_lib OAI where
  roots := #[`OAI]

lean_lib OAI.NumberTheory.BSD.RADCOM where
  leanOptions := radcomOptions
  precompileModules := true

lean_lib OAI.NumberTheory.BSD.RADCOM.Chase where
  leanOptions := radcomOptions
  precompileModules := true
"""

_LEAKED_GLOBAL_RADCOM_LAKEFILE = """
package «oai-math» where
  leanOptions := radcomOptions
  precompileModules := true

def radcomOptions : Array LeanOption := #[
  ⟨`backward.isDefEq.respectTransparency, false⟩
]

lean_lib OAI where
  roots := #[`OAI]
  leanOptions := radcomOptions
"""


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestWeakBSDReplayRunner(unittest.TestCase):
    def test_kernel_authority_zero_and_source_file_zero_pii(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        runner_src = (_REPO_ROOT / "campaigns" / "weakbsd_replay_runner.py").read_text(encoding="utf-8")
        self.assertEqual(find_pii_or_local_paths(runner_src), [])
        # Ensure zero hardcoded personal bucket names or secret tokens in source
        self.assertNotIn("pt-cloud-hub-cache-u1", runner_src)
        self.assertNotIn("physproof-cache-u1", runner_src)

    def test_ld_preload_shim_generator_and_env_vars(self) -> None:
        c_src = generate_olean_nommap_shim_c(table_capacity=131072, alignment=4096)
        self.assertIn("posix_memalign", c_src)
        self.assertIn("pread64", c_src)
        self.assertIn("_SC_NPROCESSORS_ONLN", c_src)
        self.assertIn("get_nprocs", c_src)
        self.assertIn("get_nprocs_conf", c_src)
        self.assertIn(".olean", c_src)
        self.assertIn("#define TAB_CAP 131072", c_src)

        with self.assertRaises(ValueError):
            generate_olean_nommap_shim_c(table_capacity=1000)  # not power of 2

        env = build_shim_env_vars(jobs=DEFAULT_JOBS)
        self.assertEqual(env["GLIBC_TUNABLES"], GLIBC_TUNABLES_MMAP_OFF)
        self.assertEqual(env["WEAKBSD_MAX_PROCS"], "16")
        self.assertEqual(env["LEAN_NUM_THREADS"], "16")
        self.assertEqual(env["LD_PRELOAD"], "/tmp/libolean_nommap.so")
        assert_no_vm_secrets_in_payload(c_src, env_vars=env)

        with self.assertRaises(ValueError):
            build_shim_env_vars(jobs=32)  # exceeds TPU v5e-1 24 vCPU ceiling

    def test_radcom_lakefile_scoping_strict_pass_and_leak_reject(self) -> None:
        ok_res = assert_radcom_scoping_valid(_VALID_LAKEFILE_SAMPLE)
        self.assertTrue(ok_res["ok"])
        self.assertEqual(
            ok_res["scoped_radcom_targets"],
            ["OAI.NumberTheory.BSD.RADCOM", "OAI.NumberTheory.BSD.RADCOM.Chase"],
        )
        self.assertEqual(ok_res["global_leak_violations"], [])

        bad_res = audit_radcom_lakefile_scoping(_LEAKED_GLOBAL_RADCOM_LAKEFILE)
        self.assertFalse(bad_res["ok"])
        self.assertTrue(any("leaked_into_package" in v for v in bad_res["global_leak_violations"]))
        self.assertTrue(any("leaked_into_lean_lib:OAI" in v for v in bad_res["global_leak_violations"]))
        with self.assertRaises(RadcomScopingError):
            assert_radcom_scoping_valid(_LEAKED_GLOBAL_RADCOM_LAKEFILE)

    def test_zero_vm_secret_boundary_blocks_cf_gcp_and_op_secrets(self) -> None:
        # Clean VM script passes
        script = render_detached_full_replay_script(
            proj_dir="/content/weakbsd/openai-math/lean",
            run_id="weakbsd-20261220T220000Z",
            jobs=16,
        )
        assert_no_vm_secrets_in_payload(script)
        self.assertIn("OAI.NumberTheory.BSD.WeakBSD", script)
        self.assertIn("ComparatorChallenges.BSD", script)
        self.assertIn("#print axioms WeierstrassCurve.Affine.Rat.weakBSD", script)
        self.assertIn("ABORTED_K2_RSS", script)
        self.assertIn("ABORTED_K2_TIME", script)

        canary_script = render_detached_full_replay_script(
            proj_dir="/content/weakbsd/openai-math/lean",
            run_id="g21-20261220T220000Z",
            targets=("OAI.NumberTheory.BSD.RADCOM.Chase",),
            jobs=16,
            run_axiom_audit=False,
        )
        assert_no_vm_secrets_in_payload(canary_script)
        self.assertNotIn("#print axioms", canary_script)

        # Every forbidden secret class must fail closed
        for bad_snippet in (
            "export LIVE_INGEST_TOKEN=abc123",
            "export ENGINE_INGEST_TOKEN=xyz987",
            "tok = 'ya29.a0AfB_byC1234567890abcdef'",
            "gcloud auth print-access-token",
            "-----BEGIN PRIVATE KEY-----\nMIIE...",
            '{"private_key": "secret"}',
            "export GOOGLE_APPLICATION_CREDENTIALS=/tmp/sa.json",
            "OP_SERVICE_ACCOUNT_TOKEN=ops_secret123",
        ):
            with self.assertRaises(VMSecretBoundaryError, msg=f"Should reject: {bad_snippet}"):
                assert_no_vm_secrets_in_payload(bad_snippet)

    def test_gcs_checkpoint_prefix_and_sha256_roundtrip_verification(self) -> None:
        b, obj = validate_gcs_checkpoint_object("gs://example-cache-bucket", "run-001", "ckpt-001.tar.zst")
        self.assertEqual(b, "example-cache-bucket")
        self.assertEqual(obj, "weakbsd-replay/run-001/ckpt-001.tar.zst")

        # Production cache bucket & path traversal must fail closed
        with self.assertRaises(ValueError):
            validate_gcs_checkpoint_object("my-physproof-cache", "run-001", "ckpt-001.tar.zst")
        with self.assertRaises(ValueError):
            validate_gcs_checkpoint_object("example-cache-bucket", "run-001", "../escape.tar.zst")

        blob = b"weakbsd-tar-zst-canary-payload-bytes" * 64
        sha = hashlib.sha256(blob).hexdigest()
        res_ok = verify_gcs_v4_checkpoint_from_host(
            "https://storage.googleapis.com/example-cache-bucket/weakbsd-replay/run-001/ckpt-001.tar.zst?X-Goog-Signature=deadbeef",
            expected_bytes=len(blob),
            expected_sha256=sha,
            full_sha256_roundtrip=True,
            urlopen_fn=lambda req, timeout=300: _FakeHTTPResponse(blob, status=200),
        )
        self.assertTrue(res_ok["ok"])
        self.assertTrue(res_ok["sha256_match"])

        res_corrupt = verify_gcs_v4_checkpoint_from_host(
            "https://storage.googleapis.com/example-cache-bucket/weakbsd-replay/run-001/ckpt-001.tar.zst?X-Goog-Signature=deadbeef",
            expected_bytes=len(blob),
            expected_sha256="0" * 64,
            full_sha256_roundtrip=True,
            urlopen_fn=lambda req, timeout=300: _FakeHTTPResponse(blob, status=200),
        )
        self.assertFalse(res_corrupt["ok"])
        self.assertFalse(res_corrupt["sha256_match"])

    def test_engine_room_rollup_enforces_room_engine_only_and_zero_pii(self) -> None:
        payload = build_engine_rollup_payload(
            run_id="g21-20261220T220000Z",
            phase="g2-1-canary",
            built_modules=640,
            total_modules=14694,
            rss_gib=24.5,
            ram_gib=47.05,
            max_lean_vma=92,
            elapsed_s=720.0,
            est_cu=0.69,
            last_job="640/1024 OAI.NumberTheory.BSD.RADCOM",
        )
        self.assertEqual(payload["session_id"], "weakbsd-g21-20261220T220000Z")
        res = emit_engine_rollup(payload, room="engine", dry_run=True)
        self.assertTrue(res["ok"])
        self.assertIn("room=engine", res["url"])

        for forbidden_room in ("lab", "main", "soc", "control", "lean-os"):
            with self.assertRaises(ValueError):
                build_engine_rollup_payload(
                    run_id="g21-20261220T220000Z",
                    phase="g2-1-canary",
                    built_modules=500,
                    total_modules=14694,
                    rss_gib=20.0,
                    ram_gib=47.05,
                    max_lean_vma=88,
                    elapsed_s=600.0,
                    est_cu=0.57,
                    room=forbidden_room,
                )
            with self.assertRaises(ValueError):
                emit_engine_rollup(payload, room=forbidden_room, dry_run=True)

    def test_k2_kill_switch_and_g2_1_gate_evaluation(self) -> None:
        clean_k2 = evaluate_k2_kill_switch(
            K2Metrics(
                peak_rss_gib=31.2,
                radcom_precompile_failed=False,
                elapsed_hours=0.5,
                projected_total_hours=4.8,
                est_cu=1.72,
                projected_total_cu=16.5,
                net_gcp_usd=0.0,
            )
        )
        self.assertFalse(clean_k2["triggered"])
        self.assertEqual(clean_k2["action"], "CONTINUE")

        # Each K2 trigger fires independently
        for label, m in (
            ("rss", K2Metrics(peak_rss_gib=44.1)),
            ("radcom", K2Metrics(radcom_precompile_failed=True)),
            ("hours", K2Metrics(projected_total_hours=10.2)),
            ("cu", K2Metrics(projected_total_cu=40.5)),
            ("gcp", K2Metrics(net_gcp_usd=0.51)),
        ):
            r = evaluate_k2_kill_switch(m)
            self.assertTrue(r["triggered"], msg=f"K2 should trigger on {label}")
            self.assertEqual(r["action"], "ABORT_AND_STOP_VM")

        eta = project_replay_eta(built_modules=750, total_modules=14694, elapsed_s=900.0, cu_per_hr=3.43)
        self.assertAlmostEqual(eta["sec_per_module"], 1.2, places=3)
        self.assertLess(eta["projected_total_hours"], 5.0)

        # Resume ETA accounts for initial_built modules accurately
        eta_res = project_replay_eta(
            built_modules=3295,
            total_modules=8295,
            elapsed_s=600.0,
            cu_per_hr=3.43,
            initial_built=2795,
        )
        self.assertAlmostEqual(eta_res["sec_per_module"], 1.2, places=3)
        self.assertAlmostEqual(eta_res["projected_remaining_hours"], 5000 * 1.2 / 3600.0, places=3)

        g_pass = evaluate_g2_1_canary_gate(
            build_rc=0,
            built_modules=750,
            peak_rss_gib=31.5,
            peak_lean_vma=94,
            radcom_scoping_ok=True,
            radcom_precompile_failed=False,
            checkpoint_sha256_verified=True,
            zero_vm_secrets_verified=True,
            engine_room_heartbeat_ok=True,
            projected_total_hours=eta["projected_total_hours"],
            projected_total_cu=eta["projected_total_cu"],
            net_gcp_usd=0.0,
        )
        self.assertTrue(g_pass["passed"])
        self.assertEqual(g_pass["status"], "G2_1_PASSED")

        g_fail_rss = evaluate_g2_1_canary_gate(
            build_rc=0,
            built_modules=750,
            peak_rss_gib=41.2,  # exceeds G2-1 40 GiB soft gate
            peak_lean_vma=94,
            radcom_scoping_ok=True,
            radcom_precompile_failed=False,
            checkpoint_sha256_verified=True,
            zero_vm_secrets_verified=True,
            engine_room_heartbeat_ok=True,
            projected_total_hours=4.9,
            projected_total_cu=16.8,
        )
        self.assertFalse(g_fail_rss["passed"])
        self.assertTrue(any("peak_rss_exceeded_g2_1" in f for f in g_fail_rss["failures"]))

    def test_sibling_session_protection_guards_u1_cpu_session(self) -> None:
        self.assertIn("m-hm-ase1a0-18vxs6hp1w5sh", PROTECTED_SIBLING_SESSIONS)
        parsed = parse_colab_sessions_output(
            "[?] m-hm-ase1a0-18vxs6hp1w5sh | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
            "[exp-uv-fp64-u1-18d-v2] m-hm-use1d0-32yxsg590m6yr | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
        )
        self.assertEqual(
            parsed,
            (
                "m-hm-ase1a0-18vxs6hp1w5sh",
                "exp-uv-fp64-u1-18d-v2",
                "m-hm-use1d0-32yxsg590m6yr",
            ),
        )

        for act in ("new", "exec", "stop"):
            with self.assertRaises(SiblingSessionProtectionError):
                assert_weakbsd_session_safe(
                    "m-hm-ase1a0-18vxs6hp1w5sh",
                    action=act,
                    pre_existing_sessions=parsed,
                )
            with self.assertRaises(SiblingSessionProtectionError):
                assert_weakbsd_session_safe("weakbsd-replay", action=act, pre_existing_sessions=parsed)
            with self.assertRaises(SiblingSessionProtectionError):
                assert_weakbsd_session_safe("physproof-main", action=act, pre_existing_sessions=parsed)

        # Dedicated exp-weakbsd-replay-u1 is safe alongside protected sibling
        assert_weakbsd_session_safe(DEFAULT_SESSION_NAME, action="new", pre_existing_sessions=parsed)
        assert_weakbsd_session_safe(
            DEFAULT_SESSION_NAME,
            action="stop",
            pre_existing_sessions=parsed,
            owned_sessions=(DEFAULT_SESSION_NAME,),
        )
        # Stopping an unowned pre-existing exp-weakbsd-* session still fails closed
        with self.assertRaises(SiblingSessionProtectionError):
            assert_weakbsd_session_safe(
                DEFAULT_SESSION_NAME,
                action="stop",
                pre_existing_sessions=(DEFAULT_SESSION_NAME,),
                owned_sessions=(),
            )

    def test_build_replay_plan_schema_and_zero_pii(self) -> None:
        plan = build_replay_plan(
            run_id="weakbsd-20261220T220000Z",
            slot="u1",
            session_name=DEFAULT_SESSION_NAME,
            jobs=16,
            gcs_bucket="example-cache-bucket",
            pre_existing_sessions=("m-hm-ase1a0-18vxs6hp1w5sh",),
        )
        self.assertEqual(plan["kernel_authority"], 0)
        self.assertEqual(plan["pinned_sources"]["commit_sha"], OPENAI_MATH_PINNED_SHA)
        self.assertEqual(plan["security"]["telemetry_room"], "engine")
        self.assertEqual(
            plan["security"]["checkpoint_prefix"],
            "gs://example-cache-bucket/weakbsd-replay/weakbsd-20261220T220000Z/*",
        )
        self.assertEqual(find_pii_or_local_paths(json.dumps(plan)), [])

    def test_gce_highmem_zero_sa_commands_and_vm_prefix_guard(self) -> None:
        create_cmd = build_gce_highmem_create_cmd(
            gcloud_config="example-pool-cfg",
            vm_name="exp-weakbsd-lc256-001",
            zone="us-central1-a",
            machine_type=GCE_HIGHMEM_DEFAULT_MACHINE,
            boot_disk_gb=120,
            max_run_duration_s=12600,
        )
        self.assertIn("--no-service-account", create_cmd)
        self.assertIn("--no-scopes", create_cmd)
        self.assertIn("--boot-disk-auto-delete", create_cmd)
        self.assertIn("--max-run-duration=12600s", create_cmd)
        self.assertIn("--instance-termination-action=DELETE", create_cmd)
        self.assertEqual(find_pii_or_local_paths(" ".join(create_cmd)), [])

        del_cmd = build_gce_highmem_delete_cmd(
            gcloud_config="example-pool-cfg",
            vm_name="exp-weakbsd-lc256-001",
            zone="us-central1-a",
        )
        self.assertIn("delete", del_cmd)
        self.assertIn("exp-weakbsd-lc256-001", del_cmd)

        # Non-owned VM names and protected sibling prefixes must fail closed on both create & delete
        for bad_vm in ("prod-worker-01", "physproof-main", "m-hm-ase1a0-18vxs6hp1w5sh", "weakbsd-replay"):
            with self.assertRaises(SiblingSessionProtectionError):
                validate_gce_highmem_vm_name(bad_vm)
            with self.assertRaises(SiblingSessionProtectionError):
                build_gce_highmem_delete_cmd(
                    gcloud_config="example-pool-cfg",
                    vm_name=bad_vm,
                    zone="us-central1-a",
                )

        # Low vm.max_map_count (<262144), excessive duration (>14400s), or small disk (<100 GB) fail closed
        with self.assertRaises(ValueError):
            build_gce_highmem_create_cmd(
                gcloud_config="example-pool-cfg",
                vm_name="exp-weakbsd-lc256-001",
                zone="us-central1-a",
                vm_max_map_count=65530,
            )
        with self.assertRaises(ValueError):
            build_gce_highmem_create_cmd(
                gcloud_config="example-pool-cfg",
                vm_name="exp-weakbsd-lc256-001",
                zone="us-central1-a",
                max_run_duration_s=28800,
            )
        with self.assertRaises(ValueError):
            build_gce_highmem_create_cmd(
                gcloud_config="example-pool-cfg",
                vm_name="exp-weakbsd-lc256-001",
                zone="us-central1-a",
                boot_disk_gb=50,
            )

    def test_stock_leanchecker_script_zero_ld_preload_and_verdict_evaluator(self) -> None:
        script = render_stock_leanchecker_fresh_script(
            proj_dir="/var/tmp/weakbsd/openai-math/lean",
            target="OAI.NumberTheory.BSD.WeakBSD",
            vm_max_map_count=GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
        )
        assert_no_vm_secrets_in_payload(script)
        self.assertIn("env -u LD_PRELOAD -u GLIBC_TUNABLES lake env leanchecker --fresh OAI.NumberTheory.BSD.WeakBSD", script)
        self.assertNotIn("LD_PRELOAD=", script)
        self.assertNotIn("GLIBC_TUNABLES=", script)
        self.assertNotIn("libolean_nommap", script)
        self.assertNotIn("lake build", script)

        with self.assertRaises(ValueError):
            render_stock_leanchecker_fresh_script(
                proj_dir="/var/tmp/weakbsd/openai-math/lean",
                vm_max_map_count=65530,
            )

        audit_lean = render_module_mode_clay_audit_lean()
        self.assertIn("public import OAI.NumberTheory.BSD.WeakBSD", audit_lean)
        self.assertIn("theorem weakBSD_matches_clay_statement", audit_lean)
        self.assertIn("#print axioms WeierstrassCurve.Affine.Rat.weakBSD", audit_lean)

        clean_stdout = (
            "'WeierstrassCurve.Affine.Rat.weakBSD' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
            "'weakBSD_matches_clay_statement' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
        )
        v_pass = evaluate_gce_highmem_verdict(
            leanchecker_rc=0,
            axiom_defeq_rc=0,
            axiom_defeq_stdout=clean_stdout,
            comparator_bsd_rc=0,
            weakbsd_src_rc=0,
        )
        self.assertTrue(v_pass["passed"])
        self.assertEqual(v_pass["status"], "KERNEL_REPLAYED_LEANCHECKER_FRESH_PASS")

        # Forbidden axioms or non-zero rc fail closed
        for label, kwargs in (
            ("sorryAx", dict(leanchecker_rc=0, axiom_defeq_rc=0, axiom_defeq_stdout=clean_stdout + "sorryAx", comparator_bsd_rc=0, weakbsd_src_rc=0)),
            ("ofReduceBool", dict(leanchecker_rc=0, axiom_defeq_rc=0, axiom_defeq_stdout=clean_stdout + "Lean.ofReduceBool", comparator_bsd_rc=0, weakbsd_src_rc=0)),
            ("lc_nonzero", dict(leanchecker_rc=137, axiom_defeq_rc=0, axiom_defeq_stdout=clean_stdout, comparator_bsd_rc=0, weakbsd_src_rc=0)),
            ("comp_fail", dict(leanchecker_rc=0, axiom_defeq_rc=0, axiom_defeq_stdout=clean_stdout, comparator_bsd_rc=1, weakbsd_src_rc=0)),
        ):
            v_fail = evaluate_gce_highmem_verdict(**kwargs)
            self.assertFalse(v_fail["passed"], msg=f"Verdict should fail on {label}")

    def test_gce_highmem_verify_plan_and_cli_dry_run_zero_pii(self) -> None:
        fake_sha = "3fd9c8075880a73b386f1d571d6b5d85ef4d5c93647fd2e7a0e007cc4d05c39e"
        plan = build_gce_highmem_verify_plan(
            run_id="weakbsd-gce256-20261221",
            gcloud_config="example-pool-cfg",
            vm_name="exp-weakbsd-lc256-001",
            gcs_bucket="example-cache-bucket",
            source_run_id="weakbsd-full-20261220",
            source_ckpt="ckpt-006.tar.zst",
            expected_sha256=fake_sha,
        )
        self.assertEqual(plan["schema"], SCHEMA_GCE_HIGHMEM_PLAN)
        self.assertEqual(plan["kernel_authority"], 0)
        self.assertTrue(plan["security"]["zero_vm_secrets"])
        self.assertTrue(plan["security"]["no_service_account"])
        self.assertTrue(plan["security"]["no_ld_preload"])
        self.assertEqual(find_pii_or_local_paths(json.dumps(plan)), [])

        # Verify CLI --dry-run exits 0 and emits valid zero-PII JSON without touching cloud
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            rc = weakbsd_cli_main(
                [
                    "gce-highmem-verify",
                    "--run-id", "weakbsd-gce256-dryrun",
                    "--gcloud-config", "example-pool-cfg",
                    "--vm-name", "exp-weakbsd-lc256-dry",
                    "--gcs-bucket", "example-cache-bucket",
                    "--source-run-id", "weakbsd-full-20261220",
                    "--source-ckpt", "ckpt-006.tar.zst",
                    "--expected-sha256", fake_sha,
                    "--receipt", "/tmp/dryrun_receipt.json",
                    "--dry-run",
                ]
            )
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["schema"], SCHEMA_GCE_HIGHMEM_PLAN)
        self.assertEqual(find_pii_or_local_paths(buf.getvalue()), [])

        # Ensure source still contains zero hardcoded personal gcloud config names
        runner_src = (_REPO_ROOT / "campaigns" / "weakbsd_replay_runner.py").read_text(encoding="utf-8")
        self.assertNotIn("ultra-secondary", runner_src)
        self.assertNotIn("ultra-tertiary", runner_src)


if __name__ == "__main__":
    unittest.main()
