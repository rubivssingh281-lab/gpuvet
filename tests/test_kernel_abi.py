"""Unit tests for compiled GPU kernel ABI compatibility diagnostics."""

from __future__ import annotations

import unittest

from gpuvet.doctor.kernel_abi import evaluate_kernel_abi
from gpuvet.models import GPUDevice, WheelInfo


class TestKernelABI(unittest.TestCase):
    def test_flags_flash_attn_on_turing_and_triton_on_windows(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.6.0+cu124", local_tag="cu124"),
            WheelInfo(name="flash-attn", version="2.7.3"),
            WheelInfo(name="triton", version="3.2.0"),
        ]
        turing = [
            GPUDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 2060",
                vram_total_mb=6144,
                compute_capability="7.5",
            )
        ]
        findings = evaluate_kernel_abi(wheels, backend="cuda", devices=turing, os_name="Windows")
        codes = [f.code for f in findings]
        self.assertEqual(codes.count("GPUVET022"), 2)
        self.assertTrue(any("sm_75" in f.detail for f in findings))
        self.assertTrue(any("triton-windows" in f.detail for f in findings))

    def test_flags_cuda_major_abi_skew_between_torch_and_xformers(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128"),
            WheelInfo(name="xformers", version="0.0.29+cu118", local_tag="cu118"),
        ]
        blackwell = [
            GPUDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 5070 Laptop GPU",
                vram_total_mb=8151,
                compute_capability="12.0",
            )
        ]
        findings = evaluate_kernel_abi(wheels, backend="cuda", devices=blackwell, os_name="Linux")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "GPUVET023")
        self.assertEqual(findings[0].severity, "error")

    def test_clean_blackwell_stack_returns_no_findings(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128"),
            WheelInfo(name="triton-windows", version="3.2.0"),
            WheelInfo(name="bitsandbytes", version="0.45.2"),
        ]
        blackwell = [
            GPUDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 5070 Laptop GPU",
                vram_total_mb=8151,
                compute_capability="12.0",
            )
        ]
        findings = evaluate_kernel_abi(wheels, backend="cuda", devices=blackwell, os_name="Windows")
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
