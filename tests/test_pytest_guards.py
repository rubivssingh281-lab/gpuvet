"""Tests for pytest runtime VRAM budget, leak, fragmentation, and CPU-fallback guards."""

from __future__ import annotations

import unittest

from gpuvet.models import BudgetRule
from gpuvet.pytest_plugin.guards import (
    BYTES_PER_MB,
    GPUMemoryViolation,
    GPURuntimeGuard,
    compute_fragmentation_ratio,
)


class _FakeTorchAdapter:
    def __init__(
        self,
        *,
        cuda_ok: bool = True,
        before_mb: float = 0.0,
        after_mb: float = 0.0,
        peak_alloc_mb: float = 100.0,
        peak_res_mb: float = 120.0,
        retries: int = 0,
    ) -> None:
        self._cuda_ok = cuda_ok
        self._mem_calls = 0
        self._before = int(before_mb * BYTES_PER_MB)
        self._after = int(after_mb * BYTES_PER_MB)
        self._peak_alloc = int(peak_alloc_mb * BYTES_PER_MB)
        self._peak_res = int(peak_res_mb * BYTES_PER_MB)
        self._retries = retries

    def cuda_available(self) -> bool:
        return self._cuda_ok

    def empty_cache(self) -> None:
        pass

    def reset_peak_memory_stats(self) -> None:
        pass

    def memory_allocated(self) -> int:
        self._mem_calls += 1
        return self._before if self._mem_calls == 1 else self._after

    def max_memory_allocated(self) -> int:
        return self._peak_alloc

    def memory_stats(self) -> dict[str, int]:
        return {
            "allocated_bytes.all.peak": self._peak_alloc,
            "reserved_bytes.all.peak": self._peak_res,
            "num_alloc_retries": self._retries,
        }


class TestPytestGuards(unittest.TestCase):
    def test_fragmentation_ignored_below_64mb_floor(self) -> None:
        ratio = compute_fragmentation_ratio(
            allocated_bytes=int(4 * BYTES_PER_MB),
            reserved_bytes=int(32 * BYTES_PER_MB),
            min_reserved_mb=64.0,
        )
        self.assertIsNone(ratio)

    def test_fragmentation_fails_above_threshold(self) -> None:
        adapter = _FakeTorchAdapter(peak_alloc_mb=200.0, peak_res_mb=500.0)
        rule = BudgetRule(frag_max=0.35, frag_min_reserved_mb=64.0)
        with (
            self.assertRaises(GPUMemoryViolation) as ctx,
            GPURuntimeGuard(rule=rule, adapter=adapter),
        ):
            pass
        self.assertIn("fragmentation ratio 0.60", str(ctx.exception))

    def test_vram_budget_and_leak_and_retries_all_checked(self) -> None:
        adapter = _FakeTorchAdapter(
            before_mb=10.0,
            after_mb=40.0,
            peak_alloc_mb=512.0,
            peak_res_mb=520.0,
            retries=2,
        )
        rule = BudgetRule(vram_limit_mb=256.0, max_leak_mb=16.0, max_alloc_retries=0)
        with (
            self.assertRaises(GPUMemoryViolation) as ctx,
            GPURuntimeGuard(rule=rule, adapter=adapter),
        ):
            pass
        msg = str(ctx.exception)
        self.assertIn("Peak VRAM", msg)
        self.assertIn("memory leak", msg)
        self.assertIn("retry/retries", msg)

    def test_forbid_cpu_fallback_fails_when_cuda_unavailable(self) -> None:
        adapter = _FakeTorchAdapter(cuda_ok=False)
        rule = BudgetRule(forbid_cpu_fallback=True)
        with (
            self.assertRaises(GPUMemoryViolation),
            GPURuntimeGuard(rule=rule, adapter=adapter),
        ):
            pass
