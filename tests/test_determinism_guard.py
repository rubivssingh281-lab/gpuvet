"""Unit tests for determinism environment contract auditor and leak helper."""

from __future__ import annotations

import unittest

from gpuvet.pytest_plugin.determinism import (
    audit_determinism_env,
    format_vram_leak_message,
)


class TestDeterminismGuard(unittest.TestCase):
    def test_passing_deterministic_environment(self) -> None:
        report = audit_determinism_env(
            {
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "PYTHONHASHSEED": "0",
                "NVIDIA_TF32_OVERRIDE": "0",
            }
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, [])

    def test_flags_missing_cublas_random_hashseed_and_tf32_override(self) -> None:
        report = audit_determinism_env(
            {
                "PYTHONHASHSEED": "random",
                "NVIDIA_TF32_OVERRIDE": "1",
            }
        )
        self.assertFalse(report.ok)
        self.assertEqual(len(report.issues), 3)
        self.assertEqual(len(report.recommendations), 3)

    def test_format_vram_leak_message_includes_delta_and_hints(self) -> None:
        msg = format_vram_leak_message(
            "test_forward_pass",
            before_mb=100.0,
            after_mb=185.5,
            max_leak_mb=16.0,
        )
        self.assertIn("+85.5 MiB", msg)
        self.assertIn("budget=16.0 MiB", msg)
        self.assertIn("autograd", msg)


if __name__ == "__main__":
    unittest.main()
