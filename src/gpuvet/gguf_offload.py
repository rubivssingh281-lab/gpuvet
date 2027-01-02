"""Offline GGUF / llama.cpp GPU layer-offload (-ngl) calculator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Average bits per weight (including quant metadata overhead) for standard GGUF formats
GGUF_BPW: dict[str, float] = {
    "Q2_K": 3.00,
    "Q3_K_M": 3.90,
    "Q4_K_S": 4.58,
    "Q4_K_M": 4.85,
    "Q5_K_S": 5.54,
    "Q5_K_M": 5.69,
    "Q6_K": 6.57,
    "Q8_0": 8.50,
    "F16": 16.00,
}


@dataclass(frozen=True)
class GGUFOffloadPlan:
    """Computed GPU vs CPU layer split for llama.cpp / Ollama / LM Studio."""

    params_b: float
    total_layers: int
    quant: str
    context_length: int
    vram_gb: float
    model_size_gb: float
    kv_and_overhead_gb: float
    per_layer_gb: float
    gpu_layers: int
    cpu_layers: int
    estimated_vram_used_gb: float
    estimated_ram_offload_gb: float
    full_offload: bool
    llama_cli_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_gguf_offload(
    *,
    params_b: float,
    total_layers: int,
    quant: str = "Q4_K_M",
    vram_gb: float = 8.0,
    context_length: int = 8192,
    reserve_vram_gb: float = 0.75,
) -> GGUFOffloadPlan:
    """Compute how many GGUF transformer layers fit safely on GPU (`-ngl`)."""
    norm_q = quant.strip().upper()
    if norm_q not in GGUF_BPW:
        raise ValueError(
            f"Unsupported GGUF quant '{quant}'. Choose from: {', '.join(sorted(GGUF_BPW))}"
        )
    if params_b <= 0 or total_layers <= 0 or vram_gb <= 0 or context_length <= 0:
        raise ValueError("params_b, total_layers, vram_gb, and context_length must be > 0")
    if reserve_vram_gb < 0:
        raise ValueError("reserve_vram_gb must be >= 0")

    bpw = GGUF_BPW[norm_q]
    model_size_gb = (params_b * 1e9 * (bpw / 8.0)) / (1024.0**3)
    # Embeddings + output head ~10% of weights; remaining 90% spread across transformer layers
    non_layer_gb = model_size_gb * 0.10
    per_layer_gb = (model_size_gb * 0.90) / total_layers
    # Approximate FP16 GQA KV-cache + compute buffer
    kv_gb = (context_length / 8192.0) * (params_b**0.5) * 0.35
    kv_and_overhead_gb = kv_gb + reserve_vram_gb

    usable_for_layers = max(0.0, vram_gb - kv_and_overhead_gb - non_layer_gb)
    if usable_for_layers <= 0.0:
        gpu_layers = 0
    else:
        gpu_layers = min(total_layers, int(usable_for_layers // per_layer_gb))

    cpu_layers = total_layers - gpu_layers
    full_offload = gpu_layers == total_layers
    if gpu_layers == 0:
        est_vram = round(min(vram_gb, reserve_vram_gb), 2)
        est_ram = round(model_size_gb + kv_gb, 2)
    else:
        est_vram = round(non_layer_gb + gpu_layers * per_layer_gb + kv_and_overhead_gb, 2)
        est_ram = round(cpu_layers * per_layer_gb, 2)

    ngl_arg = 999 if full_offload else gpu_layers
    hint = f"llama-cli -m model-{norm_q}.gguf -ngl {ngl_arg} -c {context_length}"

    return GGUFOffloadPlan(
        params_b=round(params_b, 2),
        total_layers=total_layers,
        quant=norm_q,
        context_length=context_length,
        vram_gb=round(vram_gb, 2),
        model_size_gb=round(model_size_gb, 2),
        kv_and_overhead_gb=round(kv_and_overhead_gb, 2),
        per_layer_gb=round(per_layer_gb, 3),
        gpu_layers=gpu_layers,
        cpu_layers=cpu_layers,
        estimated_vram_used_gb=est_vram,
        estimated_ram_offload_gb=est_ram,
        full_offload=full_offload,
        llama_cli_hint=hint,
    )
