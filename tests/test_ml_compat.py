"""Unit tests for ML ecosystem ABI and dependency compatibility auditor."""

from __future__ import annotations

import unittest

from gpuvet.doctor.ml_compat import evaluate_ml_compatibility
from gpuvet.models import WheelInfo


class TestMLCompat(unittest.TestCase):
    def test_flags_numpy2_with_torch_lt_23(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.2.2+cu121", local_tag="cu121"),
            WheelInfo(name="numpy", version="2.0.1"),
        ]
        findings = evaluate_ml_compatibility(wheels, os_name="Linux")
        self.assertEqual([f.code for f in findings], ["GPUVET017"])
        self.assertEqual(findings[0].severity, "error")

    def test_flags_torch_companion_tag_mismatch(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128"),
            WheelInfo(name="torchvision", version="0.21.0+cu124", local_tag="cu124"),
            WheelInfo(name="numpy", version="2.1.3"),
        ]
        findings = evaluate_ml_compatibility(wheels, os_name="Windows")
        self.assertEqual([f.code for f in findings], ["GPUVET018"])
        self.assertEqual(findings[0].severity, "error")

    def test_flags_gpu_packages_with_cpu_torch_and_windows_flash_attn(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.6.0+cpu", local_tag="cpu"),
            WheelInfo(name="bitsandbytes", version="0.45.0"),
            WheelInfo(name="flash-attn", version="2.7.2"),
        ]
        findings = evaluate_ml_compatibility(wheels, os_name="Windows")
        self.assertTrue(all(f.code == "GPUVET019" for f in findings))
        severities = [f.severity for f in findings]
        self.assertIn("warn", severities)
        self.assertIn("info", severities)

    def test_clean_modern_stack_returns_no_findings(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128"),
            WheelInfo(name="torchvision", version="0.26.0+cu128", local_tag="cu128"),
            WheelInfo(name="torchaudio", version="2.11.0+cu128", local_tag="cu128"),
            WheelInfo(name="numpy", version="2.2.0"),
        ]
        self.assertEqual(evaluate_ml_compatibility(wheels, os_name="Windows"), [])


if __name__ == "__main__":
    unittest.main()
