"""Tests for diagnostic rules including the 3-CUDA-versions guardrail and Blackwell sm_120."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.backends.cuda import CudaBackend
from gpuvet.doctor.rules import evaluate_environment
from gpuvet.doctor.wheels import resolve_site_packages_for_python
from gpuvet.models import DLLCheckResult, GPUDevice, WheelInfo


class TestDoctorRules(unittest.TestCase):
    def test_detects_cpu_only_torch_on_cuda_machine(self) -> None:
        findings = evaluate_environment(
            backend="cuda",
            driver_version="566.14",
            driver_max_cuda="12.7",
            nvcc_version=None,
            wheels=[WheelInfo(name="torch", version="2.6.0", local_tag=None, cuda_version=None)],
            dll_checks=[],
        )
        codes = [f.code for f in findings]
        self.assertIn("GPUVET002", codes)
        self.assertTrue(findings[0].auto_fixable)
        self.assertIn("cu126", findings[0].fix_command or "")

    def test_blackwell_rtx5070_recommends_cu128_even_if_max_cuda_missing(self) -> None:
        rtx5070 = GPUDevice(index=0, name="NVIDIA GeForce RTX 5070 Laptop GPU", vendor="NVIDIA")
        findings = evaluate_environment(
            backend="cuda",
            driver_version="621.47",
            driver_max_cuda=None,
            nvcc_version=None,
            wheels=[],
            dll_checks=[],
            devices=[rtx5070],
        )
        self.assertEqual(findings[0].code, "GPUVET001")
        self.assertIn("cu128", findings[0].fix_command or "")

    def test_blackwell_flags_pre_cu128_torch_wheel(self) -> None:
        rtx5070 = GPUDevice(
            index=0,
            name="NVIDIA GeForce RTX 5070 Laptop GPU",
            vendor="NVIDIA",
            compute_capability="12.0",
        )
        findings = evaluate_environment(
            backend="cuda",
            driver_version="621.47",
            driver_max_cuda="13.0",
            nvcc_version=None,
            wheels=[
                WheelInfo(
                    name="torch", version="2.6.0+cu124", local_tag="cu124", cuda_version="12.4"
                )
            ],
            dll_checks=[],
            devices=[rtx5070],
        )
        self.assertIn("GPUVET008", [f.code for f in findings])

    def test_cuda_backend_falls_back_to_nvidia_smi_q_for_max_cuda(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd == ["nvidia-smi"]:
                return 0, "Driver Version: 621.47\n", ""
            if cmd == ["nvidia-smi", "-q"]:
                return 0, "Driver Version : 621.47\nCUDA Version   : 13.0\n", ""
            return 1, "", ""

        probe = CudaBackend().probe(fake_runner)
        self.assertEqual(probe.driver_version, "621.47")
        self.assertEqual(probe.driver_max_cuda, "13.0")

    def test_resolve_site_packages_for_external_venv_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "Lib" / "site-packages"
            sp.mkdir(parents=True)
            resolved = resolve_site_packages_for_python(Path(tmp))
            self.assertEqual(resolved, [str(sp)])

    def test_detects_mixed_cuda_wheel_generations(self) -> None:
        findings = evaluate_environment(
            backend="cuda",
            driver_version="580.12",
            driver_max_cuda="12.8",
            nvcc_version=None,
            wheels=[
                WheelInfo(
                    name="torch", version="2.6.0+cu124", local_tag="cu124", cuda_version="12.4"
                ),
                WheelInfo(
                    name="torchvision",
                    version="0.21.0+cu128",
                    local_tag="cu128",
                    cuda_version="12.8",
                ),
            ],
            dll_checks=[],
        )
        codes = [f.code for f in findings]
        self.assertIn("GPUVET004", codes)

    def test_three_cuda_versions_guardrail_no_false_alarm_by_default(self) -> None:
        findings = evaluate_environment(
            backend="cuda",
            driver_version="580.12",
            driver_max_cuda="12.8",
            nvcc_version="12.1",
            wheels=[
                WheelInfo(
                    name="torch", version="2.6.0+cu124", local_tag="cu124", cuda_version="12.4"
                )
            ],
            dll_checks=[],
            check_nvcc=False,
        )
        self.assertEqual([f.code for f in findings], ["GPUVET000"])

    def test_three_cuda_versions_warns_when_check_nvcc_enabled(self) -> None:
        findings = evaluate_environment(
            backend="cuda",
            driver_version="580.12",
            driver_max_cuda="12.8",
            nvcc_version="12.1",
            wheels=[
                WheelInfo(
                    name="torch", version="2.6.0+cu124", local_tag="cu124", cuda_version="12.4"
                )
            ],
            dll_checks=[],
            check_nvcc=True,
        )
        self.assertIn("GPUVET005", [f.code for f in findings])

    def test_missing_msvc_dll_flags_non_auto_fixable_winget_hint(self) -> None:
        findings = evaluate_environment(
            backend="cuda",
            driver_version="580.12",
            driver_max_cuda="12.8",
            nvcc_version=None,
            wheels=[
                WheelInfo(
                    name="torch", version="2.6.0+cu124", local_tag="cu124", cuda_version="12.4"
                )
            ],
            dll_checks=[
                DLLCheckResult(
                    binary_path="torch_cuda.dll",
                    imports=["msvcp140.dll"],
                    missing=["msvcp140.dll"],
                )
            ],
        )
        f = next(x for x in findings if x.code == "GPUVET006")
        self.assertFalse(f.auto_fixable)
        self.assertIn("VCRedist", f.fix_command or "")
