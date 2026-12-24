"""Unit tests for PCIe link health, Resizable BAR, and ECC diagnostics."""

from __future__ import annotations

import unittest

from gpuvet.doctor.hardware_health import (
    evaluate_hardware_health,
    parse_nvidia_smi_health_xml,
    probe_hardware_health,
)

_SAMPLE_XML = """<?xml version="1.0" ?>
<nvidia_smi_log>
  <gpu id="00000000:01:00.0">
    <product_name>NVIDIA GeForce RTX 5070 Laptop GPU</product_name>
    <compute_mode>Default</compute_mode>
    <persistence_mode>Disabled</persistence_mode>
    <pci>
      <pci_gpu_link_info>
        <pcie_gen>
          <max_link_gen>5</max_link_gen>
          <current_link_gen>1</current_link_gen>
        </pcie_gen>
        <link_widths>
          <max_link_width>8x</max_link_width>
          <current_link_width>4x</current_link_width>
        </link_widths>
      </pci_gpu_link_info>
    </pci>
    <fb_memory_usage>
      <total>8151 MiB</total>
    </fb_memory_usage>
    <bar1_memory_usage>
      <total>256 MiB</total>
    </bar1_memory_usage>
    <ecc_mode>
      <current_ecc>Enabled</current_ecc>
    </ecc_mode>
    <ecc_errors>
      <volatile>
        <dram_uncorrectable>2</dram_uncorrectable>
      </volatile>
      <aggregate>
        <dram_uncorrectable>0</dram_uncorrectable>
      </aggregate>
    </ecc_errors>
  </gpu>
</nvidia_smi_log>
"""


class TestHardwareHealth(unittest.TestCase):
    def test_parses_xml_and_flags_pcie_ecc_and_rebar(self) -> None:
        records = parse_nvidia_smi_health_xml(_SAMPLE_XML)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.pcie_gen_max, 5)
        self.assertEqual(rec.pcie_gen_current, 1)
        self.assertEqual(rec.bar1_total_mb, 256)
        self.assertTrue(rec.ecc_enabled)

        self.assertEqual(rec.pcie_width_max, 8)
        self.assertEqual(rec.pcie_width_current, 4)
        findings = evaluate_hardware_health([rec])
        codes = {f.code: f.severity for f in findings}
        self.assertEqual(codes.get("GPUVET014"), "warn")
        self.assertEqual(codes.get("GPUVET015"), "error")
        self.assertEqual(codes.get("GPUVET016"), "info")

    def test_idle_gen_downgrade_is_info_only(self) -> None:
        records = parse_nvidia_smi_health_xml(
            _SAMPLE_XML.replace(
                "<dram_uncorrectable>2</dram_uncorrectable>",
                "<dram_uncorrectable>0</dram_uncorrectable>",
            )
            .replace("<total>256 MiB</total>", "<total>8192 MiB</total>")
            .replace(
                "<current_link_width>4x</current_link_width>",
                "<current_link_width>8x</current_link_width>",
            )
        )
        findings = evaluate_hardware_health(records)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "GPUVET014")
        self.assertEqual(findings[0].severity, "info")

    def test_probe_handles_missing_nvidia_smi(self) -> None:
        def failing_runner(cmd: list[str]) -> tuple[int, str, str]:
            return (1, "", "nvidia-smi not found")

        self.assertEqual(probe_hardware_health(runner=failing_runner), [])
        self.assertEqual(parse_nvidia_smi_health_xml("not xml"), [])


if __name__ == "__main__":
    unittest.main()
