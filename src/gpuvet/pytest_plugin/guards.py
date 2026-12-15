"""Runtime PyTorch GPU guards (VRAM budget, leak, fragmentation, and CPU-fallback trap)."""

from __future__ import annotations

import gc
import traceback
from dataclasses import dataclass, field
from typing import Any, Protocol

from gpuvet.models import BudgetRule

BYTES_PER_MB = 1024.0 * 1024.0

# Heavy compute ops that should never silently run on CPU when forbid_cpu_fallback=True
HEAVY_COMPUTE_OPS = frozenset(
    {
        "aten::mm",
        "aten::bmm",
        "aten::addmm",
        "aten::matmul",
        "aten::convolution",
        "aten::conv2d",
        "aten::_convolution",
        "aten::scaled_dot_product_attention",
        "aten::linear",
    }
)


class GPUMemoryViolation(AssertionError):
    """Raised when a test violates a gpuvet VRAM, leak, fragmentation, or fallback contract."""


class TorchAdapter(Protocol):
    """Minimal adapter over torch.cuda so all guards are 100% unit-testable without a GPU."""

    def cuda_available(self) -> bool: ...

    def empty_cache(self) -> None: ...

    def reset_peak_memory_stats(self) -> None: ...

    def memory_allocated(self) -> int: ...

    def max_memory_allocated(self) -> int: ...

    def memory_stats(self) -> dict[str, int]: ...


class RealTorchAdapter:
    """Adapter backed by live PyTorch CUDA APIs."""

    def __init__(self, torch_module: Any) -> None:
        self._torch = torch_module

    def cuda_available(self) -> bool:
        return bool(self._torch.cuda.is_available())

    def empty_cache(self) -> None:
        self._torch.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        self._torch.cuda.reset_peak_memory_stats()

    def memory_allocated(self) -> int:
        return int(self._torch.cuda.memory_allocated())

    def max_memory_allocated(self) -> int:
        return int(self._torch.cuda.max_memory_allocated())

    def memory_stats(self) -> dict[str, int]:
        return dict(self._torch.cuda.memory_stats())


@dataclass(slots=True)
class GuardMetrics:
    peak_allocated_mb: float = 0.0
    peak_reserved_mb: float = 0.0
    leak_delta_mb: float = 0.0
    fragmentation_ratio: float | None = None
    alloc_retries: int = 0
    cpu_compute_fallbacks: list[str] = field(default_factory=list)


def compute_fragmentation_ratio(
    allocated_bytes: int,
    reserved_bytes: int,
    min_reserved_mb: float = 64.0,
) -> float | None:
    """Compute caching-allocator fragmentation only above the minimum reserved floor.

    Uses real PyTorch memory_stats keys (allocated_bytes.all.peak vs reserved_bytes.all.peak).
    Returns None when reserved_bytes is below the floor to prevent false positives on tiny tests.
    """
    if reserved_bytes <= 0 or (reserved_bytes / BYTES_PER_MB) < min_reserved_mb:
        return None
    ratio = 1.0 - (allocated_bytes / reserved_bytes)
    return max(0.0, min(1.0, ratio))


def make_cpu_fallback_dispatch_mode(torch_module: Any, violations: list[str]) -> Any:
    """Build a TorchDispatchMode that traps heavy compute ops executing on CPU tensors."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _CPUFallbackGuardMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None):
            kwargs = kwargs or {}
            op_name = getattr(func, "_overloadpacket", func)
            op_str = str(op_name)
            if any(op_str.startswith(prefix) for prefix in HEAVY_COMPUTE_OPS):
                tensors = [a for a in args if hasattr(a, "device")]
                if tensors and all(str(t.device).startswith("cpu") for t in tensors):
                    stack = "".join(traceback.format_stack(limit=4)[:-1]).strip()
                    violations.append(f"{op_str} executed on CPU\n{stack}")
            return func(*args, **kwargs)

    return _CPUFallbackGuardMode()


class GPURuntimeGuard:
    """Context manager enforcing BudgetRule contracts on a live or mocked PyTorch adapter."""

    def __init__(
        self,
        rule: BudgetRule,
        adapter: TorchAdapter,
        torch_module: Any | None = None,
    ) -> None:
        self.rule = rule
        self.adapter = adapter
        self.torch_module = torch_module
        self.metrics = GuardMetrics()
        self._baseline_bytes = 0
        self._dispatch_ctx: Any | None = None

    def __enter__(self) -> GPURuntimeGuard:
        if not self.adapter.cuda_available():
            if self.rule.forbid_cpu_fallback:
                raise GPUMemoryViolation(
                    "forbid_cpu_fallback=True, but torch.cuda.is_available() is False."
                )
            return self

        gc.collect()
        self.adapter.empty_cache()
        self.adapter.reset_peak_memory_stats()
        self._baseline_bytes = self.adapter.memory_allocated()

        if self.rule.forbid_cpu_fallback and self.torch_module is not None:
            self._dispatch_ctx = make_cpu_fallback_dispatch_mode(
                self.torch_module, self.metrics.cpu_compute_fallbacks
            )
            self._dispatch_ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._dispatch_ctx is not None:
            self._dispatch_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._dispatch_ctx = None

        if exc_type is not None or not self.adapter.cuda_available():
            return

        stats = self.adapter.memory_stats()
        peak_alloc_bytes = int(
            stats.get("allocated_bytes.all.peak", self.adapter.max_memory_allocated())
        )
        peak_res_bytes = int(stats.get("reserved_bytes.all.peak", peak_alloc_bytes))
        alloc_retries = int(stats.get("num_alloc_retries", 0))

        gc.collect()
        self.adapter.empty_cache()
        after_bytes = self.adapter.memory_allocated()
        leak_bytes = max(0, after_bytes - self._baseline_bytes)

        self.metrics.peak_allocated_mb = peak_alloc_bytes / BYTES_PER_MB
        self.metrics.peak_reserved_mb = peak_res_bytes / BYTES_PER_MB
        self.metrics.leak_delta_mb = leak_bytes / BYTES_PER_MB
        self.metrics.alloc_retries = alloc_retries
        self.metrics.fragmentation_ratio = compute_fragmentation_ratio(
            peak_alloc_bytes,
            peak_res_bytes,
            min_reserved_mb=self.rule.frag_min_reserved_mb,
        )

        failures: list[str] = []
        if (
            self.rule.vram_limit_mb is not None
            and self.metrics.peak_allocated_mb > self.rule.vram_limit_mb
        ):
            failures.append(
                f"Peak VRAM {self.metrics.peak_allocated_mb:.1f} MB exceeded budget "
                f"{self.rule.vram_limit_mb:.1f} MB."
            )

        if (
            self.rule.max_leak_mb is not None
            and self.metrics.leak_delta_mb > self.rule.max_leak_mb
        ):
            failures.append(
                f"CUDA memory leak of {self.metrics.leak_delta_mb:.1f} MB exceeded "
                f"max_leak_mb={self.rule.max_leak_mb:.1f} MB."
            )

        if (
            self.rule.frag_max is not None
            and self.metrics.fragmentation_ratio is not None
            and self.metrics.fragmentation_ratio > self.rule.frag_max
        ):
            failures.append(
                f"VRAM fragmentation ratio {self.metrics.fragmentation_ratio:.2f} exceeded "
                f"frag_max={self.rule.frag_max:.2f} "
                f"(allocated={self.metrics.peak_allocated_mb:.1f} MB, "
                f"reserved={self.metrics.peak_reserved_mb:.1f} MB)."
            )

        if (
            self.rule.max_alloc_retries is not None
            and self.metrics.alloc_retries > self.rule.max_alloc_retries
        ):
            failures.append(
                f"CUDA caching allocator triggered {self.metrics.alloc_retries} retry/retries "
                f"(max_alloc_retries={self.rule.max_alloc_retries})."
            )

        if self.rule.forbid_cpu_fallback and self.metrics.cpu_compute_fallbacks:
            first = self.metrics.cpu_compute_fallbacks[0]
            failures.append(f"Silent CPU compute fallback detected: {first}")

        if failures:
            raise GPUMemoryViolation(" | ".join(failures))
