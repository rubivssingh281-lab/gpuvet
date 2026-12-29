"""Unit tests for GPU power limit and throttling advisor."""

from __future__ import annotations

import unittest

from gpuvet.power_advisor import (
    evaluate_power_profile,
    parse_power_csv,
    probe_power_snapshots,
)


class TestPowerAdvisor(unittest.TestCase):
    def test_detects_laptop_quiet_mode_tgp_cap_and_thermal_slowdown(self) -> None:
        csv = (
            "0, NVIDIA GeForce RTX 5070 Laptop GPU, 44.5, 55.0, 100.0, 115.0, 88, Active, Active\n"
        )
        snaps = parse_power_csv(csv)
        self.assertEqual(len(snaps), 1)
        self.assertTrue(snaps[0].hw_thermal_slowdown)
        self.assertTrue(snaps[0].sw_power_cap)

        report = evaluate_power_profile(snaps)
        self.assertEqual(report.verdict, "throttled")
        self.assertEqual(len(report.advisories), 3)

    def test_optimal_power_profile_has_no_advisories(self) -> None:
        csv = (
            "0, NVIDIA GeForce RTX 5070 Laptop GPU, 28.0, 115.0, 100.0, 115.0, "
            "45, Not Active, Not Active\n"
        )
        report = evaluate_power_profile(parse_power_csv(csv))
        self.assertEqual(report.verdict, "optimal")
        self.assertEqual(report.advisories, [])

    def test_unavailable_when_nvidia_smi_fails(self) -> None:
        snaps = probe_power_snapshots(runner=lambda cmd: (1, "", "missing"))
        report = evaluate_power_profile(snaps)
        self.assertEqual(report.verdict, "unavailable")


if __name__ == "__main__":
    unittest.main()
