"""Unit tests for WSL2 and Docker/NVIDIA Container Toolkit diagnostics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.doctor.container_env import (
    ContainerProbeSnapshot,
    evaluate_container_environment,
    probe_container_runtime,
)


class TestContainerEnv(unittest.TestCase):
    def test_wsl2_native_driver_conflict_emits_gpuvet012_error(self) -> None:
        snap = ContainerProbeSnapshot(
            is_wsl2=True,
            is_container=False,
            wsl_libcuda_present=True,
            linux_nvidia_driver_conflict=True,
            dev_nvidia_present=False,
            nvidia_visible_devices=None,
        )
        findings = evaluate_container_environment(snap, backend="cpu")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "GPUVET012")
        self.assertEqual(findings[0].severity, "error")

    def test_container_missing_dev_nvidia_with_visible_env_emits_gpuvet013_error(self) -> None:
        snap = ContainerProbeSnapshot(
            is_wsl2=False,
            is_container=True,
            wsl_libcuda_present=False,
            linux_nvidia_driver_conflict=False,
            dev_nvidia_present=False,
            nvidia_visible_devices="all",
        )
        findings = evaluate_container_environment(snap, backend="cpu")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "GPUVET013")
        self.assertEqual(findings[0].severity, "error")
        self.assertIn("nvidia-ctk", findings[0].fix_command or "")

    def test_probe_container_runtime_reads_mock_proc_and_dockerenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_ver = root / "version"
            proc_ver.write_text(
                "Linux version 5.15.153.1-microsoft-standard-WSL2", encoding="utf-8"
            )
            dockerenv = root / ".dockerenv"
            dockerenv.write_text("", encoding="utf-8")
            dev_dir = root / "dev"
            dev_dir.mkdir()
            (dev_dir / "nvidia0").write_text("", encoding="utf-8")

            snap = probe_container_runtime(
                proc_version_path=proc_ver,
                dockerenv_path=dockerenv,
                cgroup_path=root / "missing_cgroup",
                wsl_libcuda_path=root / "missing_wsl_cuda",
                linux_nvidia_lib_path=root / "missing_linux_cuda",
                dev_dir=dev_dir,
                env={"NVIDIA_VISIBLE_DEVICES": "all"},
            )
            self.assertTrue(snap.is_wsl2)
            self.assertTrue(snap.is_container)
            self.assertTrue(snap.dev_nvidia_present)
            self.assertEqual(snap.nvidia_visible_devices, "all")
