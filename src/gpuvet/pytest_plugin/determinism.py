"""Determinism environment contract auditor and leak summary helpers for pytest."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(slots=True)
class DeterminismCheckReport:
    ok: bool
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


_VALID_CUBLAS_CONFIGS = frozenset({":4096:8", ":16:8"})


def audit_determinism_env(
    env: Mapping[str, str] | None = None,
) -> DeterminismCheckReport:
    """Validate process env variables required for reproducible CUDA/PyTorch runs."""
    source = os.environ if env is None else env
    issues: list[str] = []
    recs: list[str] = []

    cublas = source.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
    if cublas not in _VALID_CUBLAS_CONFIGS:
        issues.append(
            "CUBLAS_WORKSPACE_CONFIG is missing or non-standard "
            f"(got {cublas!r}; expected ':4096:8' or ':16:8')."
        )
        recs.append("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching Python.")

    hashseed = source.get("PYTHONHASHSEED", "").strip()
    if not hashseed or hashseed.lower() == "random":
        issues.append(f"PYTHONHASHSEED is non-deterministic (got {hashseed or 'unset'!r}).")
        recs.append(
            "Set PYTHONHASHSEED=0 (or a fixed integer seed) for reproducible dict ordering."
        )

    tf32_override = source.get("NVIDIA_TF32_OVERRIDE", "").strip()
    if tf32_override == "1":
        issues.append(
            "NVIDIA_TF32_OVERRIDE=1 forces TF32 globally, reducing FP32 numerical reproducibility."
        )
        recs.append("Unset NVIDIA_TF32_OVERRIDE or set it to 0 for strict FP32 tests.")

    return DeterminismCheckReport(ok=not issues, issues=issues, recommendations=recs)


def format_vram_leak_message(
    test_name: str,
    *,
    before_mb: float,
    after_mb: float,
    max_leak_mb: float,
) -> str:
    """Format an actionable failure message when a test exceeds its VRAM leak budget."""
    delta = after_mb - before_mb
    return (
        f"GPU VRAM leak in {test_name}: +{delta:.1f} MiB retained "
        f"(before={before_mb:.1f} MiB, after={after_mb:.1f} MiB, budget={max_leak_mb:.1f} MiB). "
        "Check for tensors held on module attributes, autograd graphs not detached, "
        "or unclosed DataLoader workers."
    )
