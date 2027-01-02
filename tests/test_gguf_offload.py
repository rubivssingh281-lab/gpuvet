"""Unit tests for the GGUF / llama.cpp GPU layer-offload calculator."""

from __future__ import annotations

import unittest

from gpuvet.gguf_offload import plan_gguf_offload


class TestGGUFOffload(unittest.TestCase):
    def test_8b_q4_km_fits_fully_on_8gb_gpu(self) -> None:
        plan = plan_gguf_offload(
            params_b=8.0,
            total_layers=32,
            quant="Q4_K_M",
            vram_gb=8.0,
            context_length=8192,
        )
        self.assertTrue(plan.full_offload)
        self.assertEqual(plan.gpu_layers, 32)
        self.assertEqual(plan.cpu_layers, 0)
        self.assertIn("-ngl 999", plan.llama_cli_hint)

    def test_14b_q4_km_partially_offloads_on_8gb_gpu(self) -> None:
        plan = plan_gguf_offload(
            params_b=14.0,
            total_layers=40,
            quant="Q4_K_M",
            vram_gb=8.0,
            context_length=4096,
        )
        self.assertFalse(plan.full_offload)
        self.assertGreater(plan.gpu_layers, 0)
        self.assertLess(plan.gpu_layers, 40)
        self.assertEqual(plan.gpu_layers + plan.cpu_layers, 40)
        self.assertGreater(plan.estimated_ram_offload_gb, 0.0)

    def test_rejects_invalid_quant_or_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            plan_gguf_offload(params_b=8.0, total_layers=32, quant="Q99_Z")
        with self.assertRaises(ValueError):
            plan_gguf_offload(params_b=0.0, total_layers=32)


if __name__ == "__main__":
    unittest.main()
