"""Runtime OOM self-healing ladder (@gpuvet.self_heal) for PyTorch training and inference."""

from __future__ import annotations

import functools
import gc
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

_OOM_SIGNATURES = (
    "cuda out of memory",
    "out of memory",
    "cublas_status_alloc_failed",
    "hip out of memory",
    "mps backend out of memory",
)


def is_gpu_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents a GPU out-of-memory failure."""
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name:
        return True
    msg = str(exc).lower()
    return any(sig in msg for sig in _OOM_SIGNATURES)


@dataclass(slots=True)
class RecoveryEvent:
    attempt: int
    tier: int
    action: str
    detail: str


@dataclass(slots=True)
class RuntimeHealReport:
    succeeded: bool
    attempts: int
    events: list[RecoveryEvent] = field(default_factory=list)
    final_batch_size: int | None = None
    final_grad_accum_steps: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clear_gpu_cache(torch_module: Any | None = None) -> str:
    gc.collect()
    mod = torch_module
    if mod is None:
        try:
            import torch  # type: ignore[import-not-found]

            mod = torch
        except ImportError:
            mod = None
    if mod is not None and hasattr(mod, "cuda") and mod.cuda.is_available():
        mod.cuda.empty_cache()
        if hasattr(mod.cuda, "ipc_collect"):
            mod.cuda.ipc_collect()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return "gc.collect() + empty_cache() + expandable_segments:True"


def _apply_safe_memory_knobs(objects: list[Any]) -> list[str]:
    """Enable zero-code memory-saving hooks on PyTorch models or Diffusers pipelines."""
    applied: list[str] = []
    for obj in objects:
        if obj is None:
            continue
        if callable(getattr(obj, "gradient_checkpointing_enable", None)):
            obj.gradient_checkpointing_enable()
            applied.append(f"{type(obj).__name__}.gradient_checkpointing_enable()")
        if callable(getattr(obj, "enable_attention_slicing", None)):
            obj.enable_attention_slicing()
            applied.append(f"{type(obj).__name__}.enable_attention_slicing()")
        if callable(getattr(obj, "enable_vae_tiling", None)):
            obj.enable_vae_tiling()
            applied.append(f"{type(obj).__name__}.enable_vae_tiling()")
    return applied


def run_with_self_heal(
    fn: Callable[..., R],
    *args: Any,
    max_retries: int = 3,
    min_batch_size: int = 1,
    torch_module: Any | None = None,
    on_recover: Callable[[RecoveryEvent], None] | None = None,
    report_out: list[RuntimeHealReport] | None = None,
    **kwargs: Any,
) -> R:
    """Execute `fn(*args, **kwargs)` with a 3-tier deterministic OOM recovery ladder.

    Tier 1: Cache cleanup (gc.collect + cuda.empty_cache + expandable_segments:True).
    Tier 2: Safe model/pipeline knobs (gradient_checkpointing, attention_slicing, vae_tiling).
    Tier 3: Halve `batch_size` and double `grad_accum_steps` (preserving effective batch size).
    """
    call_kwargs = dict(kwargs)
    events: list[RecoveryEvent] = []
    knobs_applied = False
    attempts = 0

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        try:
            result = fn(*args, **call_kwargs)
            if report_out is not None:
                report_out.append(
                    RuntimeHealReport(
                        succeeded=True,
                        attempts=attempts,
                        events=events,
                        final_batch_size=call_kwargs.get("batch_size"),
                        final_grad_accum_steps=call_kwargs.get("grad_accum_steps"),
                    )
                )
            return result
        except BaseException as exc:
            if not is_gpu_oom_error(exc) or attempt >= max_retries:
                if report_out is not None:
                    report_out.append(
                        RuntimeHealReport(
                            succeeded=False,
                            attempts=attempts,
                            events=events,
                            final_batch_size=call_kwargs.get("batch_size"),
                            final_grad_accum_steps=call_kwargs.get("grad_accum_steps"),
                        )
                    )
                raise

            # Tier 1 always runs first on OOM
            t1_detail = _clear_gpu_cache(torch_module=torch_module)
            ev1 = RecoveryEvent(
                attempt=attempts,
                tier=1,
                action="cache_clear",
                detail=t1_detail,
            )
            events.append(ev1)
            if on_recover:
                on_recover(ev1)

            if attempt == 0:
                continue

            # Tier 2: enable safe model/pipeline memory knobs once
            if not knobs_applied:
                candidates = list(args) + list(call_kwargs.values())
                knob_actions = _apply_safe_memory_knobs(candidates)
                knobs_applied = True
                if knob_actions:
                    ev2 = RecoveryEvent(
                        attempt=attempts,
                        tier=2,
                        action="memory_knobs",
                        detail=", ".join(knob_actions),
                    )
                    events.append(ev2)
                    if on_recover:
                        on_recover(ev2)
                    continue

            # Tier 3: halve batch_size and double grad_accum_steps
            bs = call_kwargs.get("batch_size")
            if isinstance(bs, int) and bs > min_batch_size:
                new_bs = max(min_batch_size, bs // 2)
                call_kwargs["batch_size"] = new_bs
                detail = f"batch_size: {bs} -> {new_bs}"
                ga = call_kwargs.get("grad_accum_steps")
                if isinstance(ga, int) and ga >= 1:
                    new_ga = ga * 2
                    call_kwargs["grad_accum_steps"] = new_ga
                    detail += f", grad_accum_steps: {ga} -> {new_ga}"
                ev3 = RecoveryEvent(
                    attempt=attempts,
                    tier=3,
                    action="batch_halving",
                    detail=detail,
                )
                events.append(ev3)
                if on_recover:
                    on_recover(ev3)
                continue

    raise RuntimeError("Unreachable OOM recovery state")


def self_heal(
    *,
    max_retries: int = 3,
    min_batch_size: int = 1,
    on_recover: Callable[[RecoveryEvent], None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator wrapping a PyTorch training/inference function with the 3-tier OOM ladder."""

    def _decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            raw_kwargs: dict[str, Any] = dict(kwargs)
            return run_with_self_heal(
                fn,
                *args,
                max_retries=max_retries,
                min_batch_size=min_batch_size,
                on_recover=on_recover,
                **raw_kwargs,
            )

        return _wrapper

    return _decorator
