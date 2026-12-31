"""Pure-Python LLM KV-cache memory growth calculator (MHA/GQA, fp16/fp8/int8/int4)."""

from __future__ import annotations

from dataclasses import dataclass

_BYTES_PER_DTYPE: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass(slots=True)
class KVCacheEstimate:
    layers: int
    kv_heads: int
    head_dim: int
    context_length: int
    batch_size: int
    dtype: str
    kv_cache_mb: float
    kv_cache_gb: float
    max_context_for_budget: int | None = None


def estimate_kv_cache(
    *,
    layers: int,
    kv_heads: int,
    head_dim: int,
    context_length: int = 8192,
    batch_size: int = 1,
    dtype: str = "fp16",
    budget_mb: float | None = None,
) -> KVCacheEstimate:
    """Compute exact K+V cache size in MiB/GiB for a transformer workload."""
    key = dtype.strip().lower()
    if key not in _BYTES_PER_DTYPE:
        raise ValueError(
            f"Unsupported KV dtype {dtype!r}. Expected one of: {', '.join(_BYTES_PER_DTYPE)}."
        )
    if min(layers, kv_heads, head_dim, context_length, batch_size) <= 0:
        raise ValueError("layers, kv_heads, head_dim, context_length, and batch_size must be > 0.")

    bytes_per_elem = _BYTES_PER_DTYPE[key]
    # Factor of 2 accounts for both Key and Value tensors.
    bytes_per_token = 2.0 * layers * kv_heads * head_dim * batch_size * bytes_per_elem
    total_bytes = bytes_per_token * context_length
    mb = total_bytes / (1024 * 1024)
    gb = mb / 1024.0

    max_ctx: int | None = None
    if budget_mb is not None and budget_mb > 0:
        max_ctx = int((budget_mb * 1024 * 1024) // bytes_per_token)

    return KVCacheEstimate(
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        context_length=context_length,
        batch_size=batch_size,
        dtype=key,
        kv_cache_mb=round(mb, 2),
        kv_cache_gb=round(gb, 3),
        max_context_for_budget=max_ctx,
    )
