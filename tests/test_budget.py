"""Tests for declarative gpu-budget.toml parsing and schema validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.budget import BudgetConfigError, load_budget_config


class TestBudgetConfig(unittest.TestCase):
    def test_missing_file_returns_empty_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_budget_config(Path(tmp) / "gpu-budget.toml")
            self.assertIsNone(cfg.source_path)
            rule = cfg.rule_for_test("test_anything")
            self.assertIsNone(rule.vram_limit_mb)
            self.assertFalse(rule.forbid_cpu_fallback)

    def test_valid_budget_merges_global_and_test_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gpu-budget.toml"
            p.write_text(
                """
[global]
vram_limit_mb = 8192
max_leak_mb = 16
frag_max = 0.35

[test.test_train]
vram_limit_mb = 4096
forbid_cpu_fallback = true
""",
                encoding="utf-8",
            )
            cfg = load_budget_config(p)
            train_rule = cfg.rule_for_test("test_train")
            self.assertEqual(train_rule.vram_limit_mb, 4096.0)
            self.assertEqual(train_rule.max_leak_mb, 16.0)
            self.assertEqual(train_rule.frag_max, 0.35)
            self.assertTrue(train_rule.forbid_cpu_fallback)

    def test_rejects_invalid_frag_max(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gpu-budget.toml"
            p.write_text("[global]\nfrag_max = 1.5\n", encoding="utf-8")
            with self.assertRaises(BudgetConfigError):
                load_budget_config(p)

    def test_rejects_unknown_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gpu-budget.toml"
            p.write_text("[global]\nunknown_option = 123\n", encoding="utf-8")
            with self.assertRaises(BudgetConfigError):
                load_budget_config(p)
