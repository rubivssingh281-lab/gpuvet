"""Power-of-two micro-batch and gradient accumulation planner under a VRAM budget."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class BatchPlan:
    vram_total_mb: float
    usable_vram_mb: float
    static_memory_mb: float
    per_sample_mb: float
    micro_batch_size: int
    grad_accum_steps: int
    effective_batch_size: int
    estimated_peak_mb: float
    fits: bool
    note: str


def plan_batch_size(
    *,
    vram_total_mb: float,
    static_memory_mb: float,
    per_sample_mb: float,
    target_effective_batch: int = 32,
    headroom_pct: float = 12.0,
) -> BatchPlan:
    """Choose the largest power-of-two micro-batch size fitting within usable VRAM."""
    if vram_total_mb <= 0 or per_sample_mb <= 0 or target_effective_batch <= 0:
        raise ValueError("vram_total_mb, per_sample_mb, and target_effective_batch must be > 0.")
    if not (0.0 <= headroom_pct < 50.0):
        raise ValueError("headroom_pct must be in [0, 50).")

    usable = vram_total_mb * (1.0 - headroom_pct / 100.0)
    remaining = usable - static_memory_mb
    if remaining < per_sample_mb:
        return BatchPlan(
            vram_total_mb=round(vram_total_mb, 1),
            usable_vram_mb=round(usable, 1),
            static_memory_mb=round(static_memory_mb, 1),
            per_sample_mb=round(per_sample_mb, 1),
            micro_batch_size=0,
            grad_accum_steps=0,
            effective_batch_size=0,
            estimated_peak_mb=round(static_memory_mb + per_sample_mb, 1),
            fits=False,
            note=(
                "Even micro_batch_size=1 exceeds usable VRAM. Enable gradient checkpointing, "
                "switch to QLoRA/INT4, or lower sequence length/resolution."
            ),
        )

    raw_max = int(remaining // per_sample_mb)
    capped = min(raw_max, target_effective_batch)
    micro_bs = max(1, 1 << (capped.bit_length() - 1))
    grad_accum = math.ceil(target_effective_batch / micro_bs)
    effective = micro_bs * grad_accum
    peak = static_memory_mb + micro_bs * per_sample_mb

    note = (
        f"Use micro_batch_size={micro_bs} with grad_accum_steps={grad_accum} "
        f"(effective batch {effective}, leaving ~{usable - peak:.0f} MiB safety margin)."
    )
    return BatchPlan(
        vram_total_mb=round(vram_total_mb, 1),
        usable_vram_mb=round(usable, 1),
        static_memory_mb=round(static_memory_mb, 1),
        per_sample_mb=round(per_sample_mb, 1),
        micro_batch_size=micro_bs,
        grad_accum_steps=grad_accum,
        effective_batch_size=effective,
        estimated_peak_mb=round(peak, 1),
        fits=True,
        note=note,
    )
