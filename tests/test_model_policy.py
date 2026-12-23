"""Unit tests for `guards.model_policy` Constitutional Neon Model-Floor Gate."""
from __future__ import annotations

import unittest

from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    DEFAULT_RESEARCH_MODEL,
    MIN_CORPUS_SWARM_MODULES,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)


class TestModelPolicy(unittest.TestCase):
    def test_neon_models_allowed_across_standard_and_corpus_scopes(self) -> None:
        valid_cases = [
            ("Gemini Neon (XHigh)", "Gemini Neon (XHigh)", "xhigh"),
            ("Gemini Neon (Extra High)", "Gemini Neon (XHigh)", "xhigh"),
            ("Gemini Neon (High)", "Gemini Neon (High)", "high"),
            ("Gemini Neon (Medium)", "Gemini Neon (Medium)", "medium"),
            ("Gemini Neon (Low)", "Gemini Neon (Low)", "low"),
            ("Orchestrator (Neon)", "Orchestrator (Neon)", "orchestrator"),
            ("orchestrator-neon", "Orchestrator (Neon)", "orchestrator"),
            ("gemini-neon", "Gemini Neon (XHigh)", "xhigh"),
            ("gemini-neon-high", "Gemini Neon (High)", "high"),
            ("gemini-neon-xhigh", "Gemini Neon (XHigh)", "xhigh"),
            ("gemini-4-neon-high", "Gemini Neon (High)", "high"),
            ("gemini-4-neon-xhigh", "Gemini Neon (XHigh)", "xhigh"),
            ("gemini-4-neon-medium", "Gemini Neon (Medium)", "medium"),
            ("gemini-4-neon-low", "Gemini Neon (Low)", "low"),
        ]
        for raw, expected_canonical, expected_tier in valid_cases:
            for scope, mods in (("standard", 1), ("research", 1), ("corpus_module_swarm", 1787)):
                spec = assert_physproof_model_allowed(raw, run_scope=scope, target_module_count=mods)
                self.assertEqual(spec.family, "neon")
                self.assertEqual(spec.canonical_id, expected_canonical)
                self.assertEqual(spec.tier, expected_tier)
                self.assertFalse(spec.is_corpus_swarm_exception)

        self.assertEqual(DEFAULT_PHYSPROOF_MODEL, "Gemini Neon (XHigh)")
        self.assertEqual(DEFAULT_RESEARCH_MODEL, "Gemini Carbon (High)")

    def test_carbon_allowed_strictly_in_research_scope(self) -> None:
        for raw, expected_canonical, expected_tier in (
            ("Gemini Carbon (High)", "Gemini Carbon (High)", "high"),
            ("Gemini Carbon (Medium)", "Gemini Carbon (Medium)", "medium"),
            ("Gemini Carbon (Low)", "Gemini Carbon (Low)", "low"),
            ("Orchestrator (Carbon)", "Orchestrator (Carbon)", "orchestrator"),
            ("gemini-carbon-high", "Gemini Carbon (High)", "high"),
            ("gemini-4-carbon-high", "Gemini Carbon (High)", "high"),
            ("gemini-carbon", "Gemini Carbon (High)", "high"),
        ):
            spec = assert_physproof_model_allowed(raw, run_scope="research", target_module_count=1)
            self.assertEqual(spec.family, "carbon")
            self.assertEqual(spec.canonical_id, expected_canonical)
            self.assertEqual(spec.tier, expected_tier)
            self.assertFalse(spec.is_corpus_swarm_exception)

    def test_carbon_rejected_in_standard_and_corpus_swarm_scopes(self) -> None:
        for raw in (
            "Gemini Carbon (High)",
            "Gemini Carbon (Medium)",
            "Gemini Carbon (Low)",
            "Orchestrator (Carbon)",
            "gemini-carbon-high",
        ):
            for scope, mods in (("standard", 1), ("corpus_module_swarm", 1787)):
                with self.assertRaises(ModelPolicyViolationError) as ctx:
                    assert_physproof_model_allowed(raw, run_scope=scope, target_module_count=mods)
                self.assertEqual(ctx.exception.reason_code, "carbon_forbidden_outside_research_scope")

        with self.assertRaises(ModelPolicyViolationError) as ctx_fix:
            assert_physproof_model_allowed("Gemini Carbon (High)", legacy_offline_fixture_only=True)
        self.assertEqual(ctx_fix.exception.reason_code, "carbon_forbidden_outside_research_scope")

    def test_helium_allowed_strictly_for_large_corpus_module_swarm(self) -> None:
        for raw, expected_canonical in (
            ("Gemini Helium (High)", "Gemini Helium (High)"),
            ("Gemini Helium (XHigh)", "Gemini Helium (XHigh)"),
            ("Gemini Helium (Medium)", "Gemini Helium (Medium)"),
            ("Gemini Helium (Low)", "Gemini Helium (Low)"),
            ("gemini-helium-high", "Gemini Helium (High)"),
            ("gemini-4-helium-xhigh", "Gemini Helium (XHigh)"),
        ):
            spec = assert_physproof_model_allowed(
                raw,
                run_scope="corpus_module_swarm",
                target_module_count=MIN_CORPUS_SWARM_MODULES,
            )
            self.assertEqual(spec.family, "helium")
            self.assertEqual(spec.canonical_id, expected_canonical)
            self.assertTrue(spec.is_corpus_swarm_exception)
            self.assertEqual(spec.target_module_count, MIN_CORPUS_SWARM_MODULES)

        spec_full = assert_physproof_model_allowed(
            "Gemini Helium (XHigh)",
            run_scope="corpus_module_swarm",
            target_module_count=1787,
        )
        self.assertEqual(spec_full.canonical_id, "Gemini Helium (XHigh)")

    def test_flash_models_hard_banned_everywhere(self) -> None:
        for raw in (
            "flash",
            "flash_lite",
            "flash-lite",
            "Gemini 2.5 Flash",
            "gemini-3-flash",
            "Gemini 4 Flash-Lite",
        ):
            for scope, mods in (("standard", 1), ("research", 1), ("corpus_module_swarm", 1787)):
                with self.assertRaises(ModelPolicyViolationError) as ctx:
                    assert_physproof_model_allowed(raw, run_scope=scope, target_module_count=mods)
                self.assertEqual(ctx.exception.reason_code, "hard_ban_flash")

    def test_argon_models_hard_banned_everywhere(self) -> None:
        for raw in (
            "argon",
            "Gemini 4 Argon",
            "gemini-argon-high",
            "gemini-4-argon-xhigh",
            "Gemini Argon (High)",
        ):
            for scope, mods in (("standard", 1), ("research", 1), ("corpus_module_swarm", 1787)):
                with self.assertRaises(ModelPolicyViolationError) as ctx:
                    assert_physproof_model_allowed(raw, run_scope=scope, target_module_count=mods)
                self.assertEqual(ctx.exception.reason_code, "hard_ban_argon")

    def test_sub_neon_and_open_weights_models_hard_banned(self) -> None:
        for raw in (
            "Gemini Hydrogen (XHigh)",
            "gemini-hydrogen-high",
            "deepseek-ai/DeepSeek-Prover-V2-7B",
            "Goedel-LM/Goedel-Prover-SFT",
            "AI-MO/Kimina-Prover-Preview-Distill-7B",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
        ):
            for scope, mods in (("standard", 1), ("research", 1), ("corpus_module_swarm", 1787)):
                with self.assertRaises(ModelPolicyViolationError) as ctx:
                    assert_physproof_model_allowed(raw, run_scope=scope, target_module_count=mods)
                self.assertEqual(ctx.exception.reason_code, "hard_ban_sub_neon")

        # Offline fixture flag allows historical 7B IDs strictly inside unit tests, never Hydrogen
        fixture_spec = assert_physproof_model_allowed(
            "deepseek-ai/DeepSeek-Prover-V2-7B",
            legacy_offline_fixture_only=True,
        )
        self.assertEqual(fixture_spec.family, "legacy_offline_fixture")
        with self.assertRaises(ModelPolicyViolationError) as ctx_hydrogen:
            assert_physproof_model_allowed("Gemini Hydrogen (High)", legacy_offline_fixture_only=True)
        self.assertEqual(ctx_hydrogen.exception.reason_code, "hard_ban_sub_neon")

    def test_helium_rejected_in_standard_scope_or_below_min_modules(self) -> None:
        for forbidden_scope in ("standard", "research"):
            with self.assertRaises(ModelPolicyViolationError) as ctx_std:
                assert_physproof_model_allowed(
                    "Gemini Helium (High)",
                    run_scope=forbidden_scope,
                    target_module_count=500,
                )
            self.assertEqual(ctx_std.exception.reason_code, "helium_forbidden_in_standard_scope")

        for too_few in (1, 10, 49):
            with self.assertRaises(ModelPolicyViolationError) as ctx_small:
                assert_physproof_model_allowed(
                    "Gemini Helium (High)",
                    run_scope="corpus_module_swarm",
                    target_module_count=too_few,
                )
            self.assertEqual(ctx_small.exception.reason_code, "helium_below_min_modules")

    def test_blank_inherit_and_unrecognized_rejected_fail_closed(self) -> None:
        for raw in ("", "   ", "inherit", "default", "auto", "pro"):
            with self.assertRaises(ModelPolicyViolationError) as ctx:
                assert_physproof_model_allowed(raw)
            self.assertEqual(ctx.exception.reason_code, "ambiguous_or_blank_model")

        with self.assertRaises(ModelPolicyViolationError) as ctx_unk:
            assert_physproof_model_allowed("mystery-model-9000")
        self.assertEqual(ctx_unk.exception.reason_code, "unrecognized_model")

        with self.assertRaises(ModelPolicyViolationError) as ctx_scope:
            assert_physproof_model_allowed("Gemini Neon (High)", run_scope="unknown_scope")
        self.assertEqual(ctx_scope.exception.reason_code, "invalid_run_scope")


if __name__ == "__main__":
    unittest.main()
