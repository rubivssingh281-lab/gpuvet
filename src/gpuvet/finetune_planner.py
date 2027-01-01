"""Offline LoRA, QLoRA, and full fine-tuning VRAM memory breakdown planner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

_VALID_METHODS = ("full", "lora", "qlora")
_VALID_OPTIMIZERS = ("adamw", "adamw8bit", "sgd")


@dataclass(frozen=True)
class FineTunePlan:
    """Detailed VRAM budget breakdown for a fine-tuning configuration."""

    method: str
    params_b: float
    optimizer: str
    lora_rank: int
    seq_len: int
    micro_batch_size: int
    grad_checkpointing: bool
    weights_gb: float
    trainable_params_m: float
    gradients_gb: float
    optimizer_gb: float
    activations_gb: float
    overhead_gb: float
    total_gb: float
    vram_gb: float | None = None
    fits: bool | None = None
    headroom_gb: float | None = None
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_finetune_memory(
    *,
    params_b: float,
    method: str = "qlora",
    optimizer: str = "adamw8bit",
    lora_rank: int = 16,
    seq_len: int = 2048,
    micro_batch_size: int = 1,
    grad_checkpointing: bool = True,
    vram_gb: float | None = None,
) -> FineTunePlan:
    """Estimate VRAM breakdown for Full FT, LoRA, or QLoRA fine-tuning."""
    norm_method = method.strip().lower()
    norm_opt = optimizer.strip().lower()
    if norm_method not in _VALID_METHODS:
        raise ValueError(f"Unsupported method '{method}'. Choose from: {', '.join(_VALID_METHODS)}")
    if norm_opt not in _VALID_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer '{optimizer}'. Choose from: {', '.join(_VALID_OPTIMIZERS)}"
        )
    if params_b <= 0 or lora_rank <= 0 or seq_len <= 0 or micro_batch_size <= 0:
        raise ValueError("params_b, lora_rank, seq_len, and micro_batch_size must be > 0")
    if vram_gb is not None and vram_gb <= 0:
        raise ValueError("vram_gb must be > 0 when provided")

    # 1. Base model weights (GB)
    weights_gb = params_b * 0.55 if norm_method == "qlora" else params_b * 2.0

    # 2. Trainable parameter count (billions & millions)
    if norm_method == "full":
        trainable_b = params_b
    else:
        adapter_frac = min(0.08, 0.0025 * (lora_rank / 16.0))
        trainable_b = params_b * adapter_frac
    trainable_m = trainable_b * 1000.0

    # 3. Gradients (BF16/FP16 = 2 bytes/trainable param)
    gradients_gb = trainable_b * 2.0

    # 4. Optimizer states (bytes/trainable param; full FT AdamW also keeps FP32 master copy)
    if norm_opt == "adamw":
        opt_bytes = 12.0 if norm_method == "full" else 8.0
    elif norm_opt == "adamw8bit":
        opt_bytes = 2.0
    else:
        opt_bytes = 4.0
    optimizer_gb = trainable_b * opt_bytes

    # 5. Activations (checkpointing cuts retained activations ~70%)
    base_act = micro_batch_size * (seq_len / 2048.0) * (params_b**0.5) * 0.9
    activations_gb = base_act * 0.30 if grad_checkpointing else base_act

    # 6. CUDA context + allocator slack
    overhead_gb = 0.6

    total_gb = weights_gb + gradients_gb + optimizer_gb + activations_gb + overhead_gb

    fits: bool | None = None
    headroom_gb: float | None = None
    recs: list[str] = []

    if vram_gb is not None:
        headroom_gb = round(vram_gb - total_gb, 2)
        fits = total_gb <= vram_gb
        if not fits:
            if norm_method == "full":
                recs.append("Switch from full fine-tuning to `qlora` (4-bit NF4 base weights).")
            elif norm_method == "lora":
                recs.append("Switch from 16-bit `lora` to 4-bit `qlora` to cut base weights ~72%.")
            if not grad_checkpointing:
                recs.append("Enable gradient checkpointing to cut activation memory by ~70%.")
            if norm_opt == "adamw":
                recs.append("Use `adamw8bit` (paged_adamw_8bit) to shrink optimizer state VRAM.")
            if micro_batch_size > 1:
                recs.append("Lower micro-batch size to 1 and use gradient accumulation.")
            if seq_len > 1024:
                recs.append("Reduce sequence length (e.g., 1024) or use a larger-VRAM GPU.")

    return FineTunePlan(
        method=norm_method,
        params_b=round(params_b, 2),
        optimizer=norm_opt,
        lora_rank=lora_rank,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        grad_checkpointing=grad_checkpointing,
        weights_gb=round(weights_gb, 2),
        trainable_params_m=round(trainable_m, 2),
        gradients_gb=round(gradients_gb, 3),
        optimizer_gb=round(optimizer_gb, 3),
        activations_gb=round(activations_gb, 2),
        overhead_gb=overhead_gb,
        total_gb=round(total_gb, 2),
        vram_gb=vram_gb,
        fits=fits,
        headroom_gb=headroom_gb,
        recommendations=recs,
    )
