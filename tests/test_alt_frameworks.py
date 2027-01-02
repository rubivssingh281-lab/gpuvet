"""Unit tests for JAX and CuPy CUDA ABI compatibility diagnostics."""

from __future__ import annotations

import unittest

from gpuvet.doctor.alt_frameworks import evaluate_alt_frameworks
from gpuvet.models import WheelInfo


class TestAltFrameworks(unittest.TestCase):
    def test_flags_cpu_jax_on_cuda_and_conflicting_cupy(self) -> None:
        wheels = [
            WheelInfo(name="jax", version="0.4.35"),
            WheelInfo(name="jaxlib", version="0.4.35"),
            WheelInfo(name="cupy-cuda11x", version="13.2.0"),
            WheelInfo(name="cupy-cuda12x", version="13.3.0"),
        ]
        findings = evaluate_alt_frameworks(wheels, backend="cuda", driver_max_cuda="12.8")
        codes = {f.code for f in findings}
        self.assertEqual(codes, {"GPUVET024", "GPUVET025"})
        self.assertTrue(any(f.code == "GPUVET025" and f.severity == "error" for f in findings))

    def test_flags_jax_cuda12_on_cuda11_driver(self) -> None:
        wheels = [
            WheelInfo(name="jax", version="0.4.35"),
            WheelInfo(name="jax-cuda12-plugin", version="0.4.35"),
        ]
        findings = evaluate_alt_frameworks(wheels, backend="cuda", driver_max_cuda="11.8")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "GPUVET024")
        self.assertEqual(findings[0].severity, "error")

    def test_clean_jax_and_cupy_stack_returns_no_findings(self) -> None:
        wheels = [
            WheelInfo(name="jax", version="0.4.35"),
            WheelInfo(name="jax-cuda12-plugin", version="0.4.35"),
            WheelInfo(name="cupy-cuda12x", version="13.3.0"),
        ]
        findings = evaluate_alt_frameworks(wheels, backend="cuda", driver_max_cuda="12.8")
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
