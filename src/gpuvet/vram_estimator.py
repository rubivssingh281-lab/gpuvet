"""Zero-dependency VRAM & model-fit estimator for LLM inference, LoRA/QLoRA, and diffusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

QuantType = Literal["fp32", "fp16", "bf16", "fp8", "int8", "int4"]
WorkloadMode = Literal["inference", "qlora", "lora", "full-ft"]

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.05,
    "int4": 0.56,  # NF4 / Q4_K_M average including quantization scales
}


@dataclass(frozen=True, slots=True)
class ModelProfile:
    key: str
    display_name: str
    params_b: float
    kind: Literal["llm", "diffusion"] = "llm"
    n_layers: int = 32
    hidden_size: int = 4096
    kv_heads_ratio: float = 0.25  # GQA ratio (n_kv_heads / n_heads)


MODEL_CATALOG: dict[str, ModelProfile] = {
    "llama-3.1-8b": ModelProfile("llama-3.1-8b", "Llama 3.1 8B", 8.03, "llm", 32, 4096, 0.25),
    "qwen2.5-7b": ModelProfile("qwen2.5-7b", "Qwen 2.5 7B", 7.62, "llm", 28, 3584, 0.143),
    "qwen2.5-14b": ModelProfile("qwen2.5-14b", "Qwen 2.5 14B", 14.77, "llm", 48, 5120, 0.2),
    "mistral-7b": ModelProfile("mistral-7b", "Mistral 7B v0.3", 7.25, "llm", 32, 4096, 0.25),
    "deepseek-r1-8b": ModelProfile("deepseek-r1-8b", "DeepSeek-R1 8B", 8.03, "llm", 32, 4096, 0.25),
    "gemma-2-9b": ModelProfile("gemma-2-9b", "Gemma 2 9B", 9.24, "llm", 42, 3584, 0.5),
    "llama-3.1-70b": ModelProfile("llama-3.1-70b", "Llama 3.1 70B", 70.6, "llm", 80, 8192, 0.125),
    "sdxl-base": ModelProfile("sdxl-base", "Stable Diffusion XL 1.0", 3.5, "diffusion", 0, 0, 0.0),
    "flux.1-dev": ModelProfile("flux.1-dev", "FLUX.1-dev (12B DiT)", 12.0, "diffusion", 0, 0, 0.0),
}


@dataclass(slots=True)
class VRAMEstimate:
    model_name: str
    params_b: float
    quant: str
    mode: str
    batch_size: int
    seq_len: int
    vram_gb: float
    weights_gb: float
    kv_cache_gb: float
    optimizer_and_grads_gb: float
    activations_and_overhead_gb: float
    total_required_gb: float
    headroom_gb: float
    fit_status: Literal["fits", "tight", "oom"]
    recommended_max_batch_size: int
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            f"Model: {self.model_name} ({self.params_b:.2f}B) | {self.quant.upper()} | {self.mode}",
            f"GPU Budget: {self.vram_gb:.2f} GB | Required: {self.total_required_gb:.2f} GB "
            f"| Headroom: {self.headroom_gb:+.2f} GB | Verdict: {self.fit_status.upper()}",
            f"Breakdown: Weights={self.weights_gb:.2f} GB, KV Cache={self.kv_cache_gb:.2f} GB, "
            f"Opt/Grads={self.optimizer_and_grads_gb:.2f} GB, "
            f"Activations/CUDA={self.activations_and_overhead_gb:.2f} GB",
            f"Recommended Max Batch Size: {self.recommended_max_batch_size}",
        ]
        for rec in self.recommendations:
            lines.append(f"  - {rec}")
        return "\n".join(lines)


def _compute_breakdown(
    profile: ModelProfile,
    *,
    quant: str,
    mode: str,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
) -> tuple[float, float, float, float]:
    bytes_p = BYTES_PER_PARAM.get(quant.lower(), 2.0)
    weights_gb = (profile.params_b * 1e9 * bytes_p) / (1024**3)

    if profile.kind == "diffusion":
        kv_gb = 0.0
        # Latent/UNet/DiT activation footprint at 1024x1024 scales with batch size
        act_base = 1.6 if profile.params_b >= 10.0 else 1.1
        act_gb = 0.65 + (act_base * batch_size * (0.6 if gradient_checkpointing else 1.0))
    else:
        # KV cache in FP16: 2 * n_layers * hidden * kv_ratio * seq_len * batch * 2 bytes
        kv_bytes = (
            2
            * profile.n_layers
            * profile.hidden_size
            * profile.kv_heads_ratio
            * seq_len
            * batch_size
            * 2
        )
        kv_gb = kv_bytes / (1024**3) if mode == "inference" else 0.0
        # CUDA context (~0.55 GB) + activations
        act_factor = 0.35 if gradient_checkpointing else 1.0
        if mode == "inference":
            act_gb = 0.55 + (0.12 * batch_size * (seq_len / 4096.0))
        else:
            act_gb = 0.65 + (
                act_factor * batch_size * (seq_len / 2048.0) * (profile.params_b / 8.0) * 1.8
            )

    if mode == "inference":
        opt_grad_gb = 0.0
    elif mode == "qlora":
        # ~1.5% trainable adapter params in FP16 + 8-bit AdamW states
        opt_grad_gb = (profile.params_b * 1e9 * 0.015 * 10.0) / (1024**3) + 0.35
    elif mode == "lora":
        opt_grad_gb = (profile.params_b * 1e9 * 0.02 * 16.0) / (1024**3) + 0.45
    else:
        # Full fine-tuning with mixed-precision AdamW (FP32 master + m + v + grads ~= 16 B/param)
        opt_grad_gb = (profile.params_b * 1e9 * 16.0) / (1024**3)

    return weights_gb, kv_gb, opt_grad_gb, act_gb


def estimate_vram(
    *,
    model: str | None = None,
    params_b: float | None = None,
    quant: str = "int4",
    mode: str = "inference",
    vram_gb: float = 8.0,
    batch_size: int = 1,
    seq_len: int = 4096,
    gradient_checkpointing: bool = False,
) -> VRAMEstimate:
    """Estimate VRAM usage and fit verdict for a named model or custom parameter count."""
    if model and model.lower() in MODEL_CATALOG:
        profile = MODEL_CATALOG[model.lower()]
    elif params_b is not None and params_b > 0:
        layers = max(12, int(round(params_b * 4)))
        hidden = 4096 if params_b <= 10 else (5120 if params_b <= 20 else 8192)
        profile = ModelProfile(
            key="custom",
            display_name=model or f"Custom {params_b:.1f}B Model",
            params_b=params_b,
            kind="llm",
            n_layers=layers,
            hidden_size=hidden,
            kv_heads_ratio=0.25,
        )
    else:
        available = ", ".join(sorted(MODEL_CATALOG))
        raise ValueError(
            f"Unknown model {model!r}. Provide --params-b or choose one of: {available}"
        )

    quant_norm = quant.lower()
    if quant_norm not in BYTES_PER_PARAM:
        raise ValueError(f"Unsupported quant {quant!r}. Choose from {sorted(BYTES_PER_PARAM)}.")
    mode_norm = mode.lower()
    if mode_norm not in {"inference", "qlora", "lora", "full-ft"}:
        raise ValueError(f"Unsupported mode {mode!r}. Choose inference, qlora, lora, or full-ft.")

    w_gb, kv_gb, og_gb, act_gb = _compute_breakdown(
        profile,
        quant=quant_norm,
        mode=mode_norm,
        batch_size=max(1, batch_size),
        seq_len=max(128, seq_len),
        gradient_checkpointing=gradient_checkpointing,
    )
    total = w_gb + kv_gb + og_gb + act_gb
    headroom = vram_gb - total

    if headroom < 0:
        verdict: Literal["fits", "tight", "oom"] = "oom"
    elif headroom < max(0.75, vram_gb * 0.12):
        verdict = "tight"
    else:
        verdict = "fits"

    # Compute largest safe batch_size (leaving >= 0.5 GB safety cushion)
    max_bs = 0
    for candidate_bs in (1, 2, 4, 8, 16, 32, 64):
        cw, ckv, cog, cact = _compute_breakdown(
            profile,
            quant=quant_norm,
            mode=mode_norm,
            batch_size=candidate_bs,
            seq_len=max(128, seq_len),
            gradient_checkpointing=gradient_checkpointing,
        )
        if (cw + ckv + cog + cact) <= (vram_gb - 0.5):
            max_bs = candidate_bs
        else:
            break

    recs: list[str] = []
    if verdict in {"oom", "tight"}:
        if quant_norm in {"fp32", "fp16", "bf16"}:
            recs.append("Quantize weights to int4 (NF4/Q4_K_M) or fp8 to cut weight VRAM by 2x-4x.")
        if mode_norm == "full-ft":
            recs.append("Switch from full-ft to qlora to eliminate FP32 AdamW optimizer states.")
        if mode_norm != "inference" and not gradient_checkpointing:
            recs.append("Enable gradient_checkpointing to reduce activation memory by ~65%.")
        if profile.kind == "llm" and seq_len > 2048:
            recs.append("Reduce seq_len (e.g. 2048) or enable paged/quantized KV cache.")
        recs.append("Wrap your step with @gpuvet.self_heal(min_batch_size=1) for OOM recovery.")
    else:
        recs.append(
            f"Comfortable fit with {headroom:.2f} GB headroom (safe up to batch_size={max_bs})."
        )

    return VRAMEstimate(
        model_name=profile.display_name,
        params_b=profile.params_b,
        quant=quant_norm,
        mode=mode_norm,
        batch_size=max(1, batch_size),
        seq_len=max(128, seq_len),
        vram_gb=round(vram_gb, 2),
        weights_gb=round(w_gb, 2),
        kv_cache_gb=round(kv_gb, 2),
        optimizer_and_grads_gb=round(og_gb, 2),
        activations_and_overhead_gb=round(act_gb, 2),
        total_required_gb=round(total, 2),
        headroom_gb=round(headroom, 2),
        fit_status=verdict,
        recommended_max_batch_size=max_bs,
        recommendations=recs,
    )
