"""VRAM memory bandwidth and PCIe host-to-device transfer ceiling evaluator."""

from __future__ import annotations

from dataclasses import dataclass

# Approximate theoretical unidirectional PCIe bandwidth per lane (GB/s, post-encoding).
_PCIE_GBPS_PER_LANE: dict[int, float] = {
    1: 0.25,
    2: 0.50,
    3: 0.985,
    4: 1.969,
    5: 3.938,
    6: 7.563,
}

# Rated peak memory bandwidth (GB/s) for common GPUs (substring match, lowercase).
_RATED_VRAM_BW_GBPS: list[tuple[str, float]] = [
    ("rtx 5090 laptop", 896.0),
    ("rtx 5090", 1792.0),
    ("rtx 5080 laptop", 768.0),
    ("rtx 5080", 960.0),
    ("rtx 5070 ti laptop", 672.0),
    ("rtx 5070 ti", 896.0),
    ("rtx 5070 laptop", 384.0),
    ("rtx 5070", 672.0),
    ("rtx 5060", 448.0),
    ("rtx 4090", 1008.0),
    ("rtx 4080", 716.8),
    ("rtx 4070 laptop", 256.0),
    ("rtx 4070", 504.2),
    ("rtx 4060", 272.0),
    ("rtx 3090", 936.2),
    ("rtx 3080", 760.3),
    ("rtx 3060", 360.0),
    ("h100", 3350.0),
    ("a100", 1935.0),
    ("l40s", 864.0),
    ("t4", 300.0),
]


@dataclass(slots=True)
class BandwidthScore:
    gpu_name: str
    rated_vram_gbps: float | None
    measured_vram_gbps: float | None
    vram_efficiency_pct: float | None
    pcie_ceiling_gbps: float | None
    verdict: str


def lookup_rated_vram_bandwidth(gpu_name: str) -> float | None:
    """Return rated peak VRAM bandwidth (GB/s) for a known GPU model name."""
    lower = gpu_name.lower()
    for pattern, gbps in _RATED_VRAM_BW_GBPS:
        if pattern in lower:
            return gbps
    return None


def theoretical_pcie_bandwidth_gbps(gen: int, width: int) -> float | None:
    """Calculate theoretical unidirectional PCIe payload bandwidth in GB/s."""
    per_lane = _PCIE_GBPS_PER_LANE.get(gen)
    if per_lane is None or width <= 0:
        return None
    return round(per_lane * width, 2)


def evaluate_bandwidth(
    gpu_name: str,
    *,
    measured_vram_gbps: float | None = None,
    pcie_gen: int | None = None,
    pcie_width: int | None = None,
) -> BandwidthScore:
    """Score measured memory bandwidth against rated specs and PCIe ceiling."""
    rated = lookup_rated_vram_bandwidth(gpu_name)
    ceiling = (
        theoretical_pcie_bandwidth_gbps(pcie_gen, pcie_width)
        if pcie_gen is not None and pcie_width is not None
        else None
    )
    eff: float | None = None
    verdict = "spec_only"

    if rated and measured_vram_gbps is not None:
        eff = round((measured_vram_gbps / rated) * 100.0, 1)
        if eff >= 75.0:
            verdict = "healthy"
        elif eff >= 55.0:
            verdict = "suboptimal"
        else:
            verdict = "throttled"
    elif measured_vram_gbps is not None:
        verdict = "measured_unknown_spec"

    return BandwidthScore(
        gpu_name=gpu_name,
        rated_vram_gbps=rated,
        measured_vram_gbps=measured_vram_gbps,
        vram_efficiency_pct=eff,
        pcie_ceiling_gbps=ceiling,
        verdict=verdict,
    )
