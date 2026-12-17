"""Tests for gpuvet bench FLOPS/Watt efficiency calculations and spec matching."""

from __future__ import annotations

import unittest

from gpuvet.bench import compute_bench_result, lookup_rated_tflops


class TestBench(unittest.TestCase):
    def test_lookup_distinguishes_laptop_from_desktop_rtx5070(self) -> None:
        self.assertEqual(lookup_rated_tflops("NVIDIA GeForce RTX 5070 Laptop GPU"), 42.0)
        self.assertEqual(lookup_rated_tflops("NVIDIA GeForce RTX 5070"), 61.7)
        self.assertEqual(lookup_rated_tflops("NVIDIA GeForce RTX 4090"), 165.2)
        self.assertIsNone(lookup_rated_tflops("Unknown Prototype Accelerator"))

    def test_compute_tflops_and_efficiency_card(self) -> None:
        # 2 * 4096^3 * 40 = ~5.497558e12 FLOPs -> in 0.15s = ~36.65 TFLOPS
        res = compute_bench_result(
            gpu_name="NVIDIA GeForce RTX 5070 Laptop GPU",
            backend="cuda",
            dtype="fp16",
            matrix_size=4096,
            iterations=40,
            elapsed_sec=0.15,
            power_draw_w=100.0,
        )
        self.assertAlmostEqual(res.achieved_tflops, 36.65, places=1)
        self.assertIsNotNone(res.spec_efficiency_pct)
        assert res.spec_efficiency_pct is not None
        self.assertGreater(res.spec_efficiency_pct, 80.0)
        self.assertIsNotNone(res.tflops_per_watt)
        card = res.format_card()
        self.assertIn("TFLOPS", card)
        self.assertIn("TFLOPS/W", card)
