"""Unit tests for VRAM memory bandwidth and PCIe transfer ceiling evaluator."""

from __future__ import annotations

import unittest

from gpuvet.bench_bandwidth import (
    evaluate_bandwidth,
    lookup_rated_vram_bandwidth,
    theoretical_pcie_bandwidth_gbps,
)


class TestBenchBandwidth(unittest.TestCase):
    def test_distinguishes_laptop_vs_desktop_rtx_5070(self) -> None:
        self.assertEqual(lookup_rated_vram_bandwidth("NVIDIA GeForce RTX 5070 Laptop GPU"), 384.0)
        self.assertEqual(lookup_rated_vram_bandwidth("NVIDIA GeForce RTX 5070"), 672.0)

    def test_pcie_bandwidth_ceilings(self) -> None:
        self.assertAlmostEqual(theoretical_pcie_bandwidth_gbps(4, 16) or 0.0, 31.5, places=1)
        self.assertAlmostEqual(theoretical_pcie_bandwidth_gbps(5, 8) or 0.0, 31.5, places=1)
        self.assertIsNone(theoretical_pcie_bandwidth_gbps(99, 16))

    def test_evaluate_bandwidth_verdicts(self) -> None:
        ok = evaluate_bandwidth(
            "NVIDIA GeForce RTX 5070 Laptop GPU",
            measured_vram_gbps=315.0,
            pcie_gen=5,
            pcie_width=8,
        )
        self.assertEqual(ok.verdict, "healthy")
        self.assertGreater(ok.vram_efficiency_pct or 0.0, 80.0)

        low = evaluate_bandwidth(
            "NVIDIA GeForce RTX 5070 Laptop GPU",
            measured_vram_gbps=160.0,
        )
        self.assertEqual(low.verdict, "throttled")


if __name__ == "__main__":
    unittest.main()
