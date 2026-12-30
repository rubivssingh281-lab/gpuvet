"""Unit tests for power-of-two micro-batch and gradient accumulation planner."""

from __future__ import annotations

import unittest

from gpuvet.batch_planner import plan_batch_size


class TestBatchPlanner(unittest.TestCase):
    def test_selects_largest_power_of_two_micro_batch_on_8gb_gpu(self) -> None:
        plan = plan_batch_size(
            vram_total_mb=8151,
            static_memory_mb=4200,
            per_sample_mb=450,
            target_effective_batch=32,
            headroom_pct=12.0,
        )
        self.assertTrue(plan.fits)
        self.assertEqual(plan.micro_batch_size, 4)
        self.assertEqual(plan.grad_accum_steps, 8)
        self.assertEqual(plan.effective_batch_size, 32)

    def test_reports_does_not_fit_when_static_plus_one_exceeds_usable(self) -> None:
        plan = plan_batch_size(
            vram_total_mb=8151,
            static_memory_mb=7000,
            per_sample_mb=500,
            target_effective_batch=16,
        )
        self.assertFalse(plan.fits)
        self.assertEqual(plan.micro_batch_size, 0)
        self.assertIn("gradient checkpointing", plan.note)


if __name__ == "__main__":
    unittest.main()
