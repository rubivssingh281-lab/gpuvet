"""Tests for AMD ROCm 6/7 backend telemetry and HIP wheel diagnostics."""

from __future__ import annotations

import json
import unittest

from gpuvet.backends.rocm import RocmBackend
from gpuvet.doctor.rules import evaluate_environment
from gpuvet.models import WheelInfo


class TestRocmBackend(unittest.TestCase):
    def test_parses_rocm_smi_json_and_hipconfig(self) -> None:
        payload = {
            "system": {"Driver version": "6.10.5"},
            "card0": {
                "Card series": "AMD Radeon RX 7900 XTX",
                "GFX Version": "gfx1100",
                "VRAM Total Memory (B)": str(24576 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(1024 * 1024 * 1024),
                "Temperature (Sensor edge) (C)": "46.0",
                "Average Graphics Package Power (W)": "85.5",
            },
        }

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "rocm-smi":
                return 0, json.dumps(payload), ""
            if cmd[0] == "hipconfig":
                return 0, "7.0.42131-abcd\n", ""
            return 1, "", ""

        probe = RocmBackend().probe(fake_runner)
        self.assertEqual(probe.backend, "rocm")
        self.assertEqual(probe.driver_version, "6.10.5")
        self.assertEqual(probe.driver_max_cuda, "7.0.42131")
        self.assertEqual(len(probe.devices), 1)
        dev = probe.devices[0]
        self.assertEqual(dev.name, "AMD Radeon RX 7900 XTX")
        self.assertEqual(dev.vram_total_mb, 24576)
        self.assertEqual(dev.temperature_c, 46)
        self.assertEqual(dev.compute_capability, "gfx1100")

    def test_flags_cuda_or_cpu_torch_on_rocm_machine(self) -> None:
        findings = evaluate_environment(
            backend="rocm",
            driver_version="6.10.5",
            driver_max_cuda="7.0",
            nvcc_version=None,
            wheels=[
                WheelInfo(
                    name="torch",
                    version="2.6.0+cu124",
                    local_tag="cu124",
                    cuda_version="12.4",
                )
            ],
            dll_checks=[],
        )
        self.assertIn("GPUVET011", [f.code for f in findings])
