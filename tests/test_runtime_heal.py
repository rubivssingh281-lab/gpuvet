"""Tests for the 3-tier runtime OOM self-healing ladder (@gpuvet.self_heal)."""

from __future__ import annotations

import unittest

from gpuvet.runtime_heal import RuntimeHealReport, is_gpu_oom_error, run_with_self_heal, self_heal


class _FakeCudaOOM(RuntimeError):
    pass


class _MockDiffusionPipeline:
    def __init__(self) -> None:
        self.checkpointing = False
        self.attention_slicing = False
        self.vae_tiling = False

    def gradient_checkpointing_enable(self) -> None:
        self.checkpointing = True

    def enable_attention_slicing(self) -> None:
        self.attention_slicing = True

    def enable_vae_tiling(self) -> None:
        self.vae_tiling = True


class TestRuntimeHeal(unittest.TestCase):
    def test_oom_detection_matches_cuda_and_hip_errors(self) -> None:
        self.assertTrue(
            is_gpu_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
        )
        self.assertTrue(is_gpu_oom_error(RuntimeError("HIP out of memory")))
        self.assertFalse(is_gpu_oom_error(ValueError("bad tensor shape")))

    def test_full_three_tier_recovery_ladder(self) -> None:
        pipe = _MockDiffusionPipeline()
        reports: list[RuntimeHealReport] = []

        def train_step(
            model: _MockDiffusionPipeline,
            *,
            batch_size: int = 16,
            grad_accum_steps: int = 1,
        ) -> tuple[int, int]:
            # Fail until Tier 2 knobs AND Tier 3 batch halving have both fired
            if not (model.checkpointing and batch_size <= 8):
                raise _FakeCudaOOM("CUDA out of memory")
            return batch_size, grad_accum_steps

        out = run_with_self_heal(
            train_step,
            pipe,
            batch_size=16,
            grad_accum_steps=1,
            max_retries=4,
            report_out=reports,
        )
        self.assertEqual(out, (8, 2))
        self.assertTrue(pipe.checkpointing)
        self.assertTrue(pipe.attention_slicing)
        self.assertTrue(pipe.vae_tiling)
        self.assertEqual(len(reports), 1)
        self.assertTrue(reports[0].succeeded)
        tiers = {e.tier for e in reports[0].events}
        self.assertEqual(tiers, {1, 2, 3})

    def test_non_oom_error_propagates_immediately(self) -> None:
        calls = 0

        @self_heal(max_retries=3)
        def broken() -> None:
            nonlocal calls
            calls += 1
            raise ValueError("shape mismatch")

        with self.assertRaises(ValueError):
            broken()
        self.assertEqual(calls, 1)
