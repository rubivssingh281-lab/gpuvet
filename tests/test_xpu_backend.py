"""Unit tests for the Intel XPU / Arc hardware backend probe."""

from __future__ import annotations

import json
import unittest

from gpuvet.backends.xpu import probe_xpu


class TestXpuBackend(unittest.TestCase):
    def test_parses_xpu_smi_discovery_json(self) -> None:
        payload = json.dumps(
            {
                "device_list": [
                    {
                        "device_id": 0,
                        "device_name": "Intel(R) Arc(TM) A770 Graphics",
                        "pci_bdf_address": "0000:03:00.0",
                        "uuid": "00000000-0000-0003-0000-000000000000",
                        "memory_physical_size_byte": 16 * 1024 * 1024 * 1024,
                        "driver_version": "1.3.29735",
                    }
                ]
            }
        )

        def runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[:2] == ["xpu-smi", "discovery"]:
                return (0, payload, "")
            return (1, "", "not found")

        devs = probe_xpu(runner=runner)
        self.assertEqual(len(devs), 1)
        self.assertEqual(devs[0].name, "Intel(R) Arc(TM) A770 Graphics")
        self.assertEqual(devs[0].vram_total_mb, 16384)
        self.assertEqual(devs[0].driver_version, "1.3.29735")

    def test_falls_back_to_sycl_ls_and_handles_missing_tools(self) -> None:
        def sycl_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd == ["sycl-ls"]:
                return (0, "[level_zero:gpu] Intel(R) Level-Zero, Intel(R) Arc(TM) B580\n", "")
            return (127, "", "not found")

        devs = probe_xpu(runner=sycl_runner)
        self.assertEqual(len(devs), 1)
        self.assertIn("Arc(TM) B580", devs[0].name)

        empty = probe_xpu(runner=lambda _cmd: (127, "", "missing"))
        self.assertEqual(empty, [])


if __name__ == "__main__":
    unittest.main()
