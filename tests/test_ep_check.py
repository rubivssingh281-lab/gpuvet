"""Unit tests for ONNX Runtime and TensorRT execution provider checker."""

from __future__ import annotations

import unittest

from gpuvet.doctor.ep_check import evaluate_execution_providers
from gpuvet.models import WheelInfo


class TestEPCheck(unittest.TestCase):
    def test_flags_dual_onnxruntime_install_as_error(self) -> None:
        wheels = [
            WheelInfo(name="onnxruntime", version="1.20.0"),
            WheelInfo(name="onnxruntime-gpu", version="1.20.0"),
        ]
        findings = evaluate_execution_providers(wheels, backend="cuda")
        self.assertEqual([f.code for f in findings], ["GPUVET020"])
        self.assertEqual(findings[0].severity, "error")

    def test_flags_cpu_ort_on_cuda_and_tensorrt_without_cuda(self) -> None:
        f1 = evaluate_execution_providers(
            [WheelInfo(name="onnxruntime", version="1.20.0")], backend="cuda"
        )
        self.assertEqual(f1[0].severity, "warn")

        f2 = evaluate_execution_providers(
            [WheelInfo(name="tensorrt", version="10.4.0")], backend="cpu"
        )
        self.assertEqual([f.code for f in f2], ["GPUVET021"])


if __name__ == "__main__":
    unittest.main()
