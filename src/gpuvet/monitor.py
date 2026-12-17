"""GPU monitoring: multi-GPU consistency, live-slope thermal headroom, and VRAM contention."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from gpuvet.backends import detect_hardware
from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.models import DiagnosticFinding, GPUDevice

_SLOWDOWN_TEMP_RE = re.compile(r"GPU\s+Slowdown\s+Temp\s*:\s*(\d+)\s*C", re.IGNORECASE)


@dataclass(slots=True)
class ThermalPrediction:
    current_temp_c: float
    slowdown_temp_c: float
    slope_c_per_min: float
    minutes_to_throttle: float | None
    status: str  # "stable", "warming", "throttling"
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        if self.status == "throttling":
            return (
                f"THROTTLING: {self.current_temp_c:.1f}°C >= slowdown threshold "
                f"{self.slowdown_temp_c:.0f}°C."
            )
        if self.status == "stable" or self.minutes_to_throttle is None:
            return (
                f"STABLE: {self.current_temp_c:.1f}°C (slowdown at {self.slowdown_temp_c:.0f}°C, "
                f"slope {self.slope_c_per_min:+.2f}°C/min across {self.sample_count} samples)."
            )
        return (
            f"WARMING: {self.current_temp_c:.1f}°C -> slowdown ({self.slowdown_temp_c:.0f}°C) "
            f"in ~{self.minutes_to_throttle:.1f} min "
            f"(slope {self.slope_c_per_min:+.2f}°C/min across {self.sample_count} samples)."
        )


@dataclass(slots=True)
class GPUProcessUsage:
    pid: int
    name: str
    used_mb: int


@dataclass(slots=True)
class ContentionReport:
    total_vram_mb: int
    used_vram_mb: int
    free_vram_mb: int
    processes: list[GPUProcessUsage] = field(default_factory=list)
    starvation_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            f"VRAM Usage: {self.used_vram_mb} / {self.total_vram_mb} MB "
            f"(free: {self.free_vram_mb} MB)",
        ]
        if not self.processes:
            lines.append("  No active GPU compute processes reported.")
        else:
            for proc in self.processes:
                pct = (proc.used_mb / self.total_vram_mb * 100.0) if self.total_vram_mb > 0 else 0.0
                lines.append(f"  - PID {proc.pid} ({proc.name}): {proc.used_mb} MB ({pct:.1f}%)")
        if self.starvation_warning:
            lines.append(f"  [WARN] {self.starvation_warning}")
        return "\n".join(lines)


def check_multi_gpu_consistency(devices: list[GPUDevice]) -> list[DiagnosticFinding]:
    """Detect mixed GPU models, compute capabilities, or VRAM asymmetry across devices."""
    if len(devices) <= 1:
        return [
            DiagnosticFinding(
                code="GPUVET000",
                severity="ok",
                title="Single-GPU or CPU configuration (no multi-GPU asymmetry)",
                detail=f"Detected {len(devices)} GPU device(s).",
            )
        ]

    findings: list[DiagnosticFinding] = []
    names = {d.name for d in devices}
    caps = {d.compute_capability for d in devices if d.compute_capability}
    vrams = {d.vram_total_mb for d in devices if d.vram_total_mb is not None}

    if len(names) > 1 or len(caps) > 1:
        summary = ", ".join(
            f"GPU{d.index}: {d.name} (cc={d.compute_capability or '?'}, "
            f"{d.vram_total_mb or '?'} MB)"
            for d in devices
        )
        findings.append(
            DiagnosticFinding(
                code="GPUVET010",
                severity="warn",
                title="Heterogeneous multi-GPU box detected (DDP/NCCL non-determinism risk)",
                detail=(
                    f"Mixed architectures/models found: {summary}. "
                    "DistributedDataParallel allreduce will bottleneck on the slowest GPU, "
                    "and mixed compute capabilities can cause subtle numerical drift."
                ),
            )
        )
    elif len(vrams) > 1:
        findings.append(
            DiagnosticFinding(
                code="GPUVET010",
                severity="warn",
                title="Asymmetric VRAM capacities across GPUs",
                detail=(
                    f"Detected varying VRAM sizes ({sorted(vrams)} MB); "
                    "shard batch sizes accordingly."
                ),
            )
        )
    else:
        findings.append(
            DiagnosticFinding(
                code="GPUVET000",
                severity="ok",
                title=f"Homogeneous {len(devices)}x {devices[0].name} multi-GPU configuration",
                detail="All GPUs match in model, compute capability, and VRAM capacity.",
            )
        )
    return findings


def predict_thermal_headroom(
    samples: list[tuple[float, float]],
    *,
    slowdown_temp_c: float = 87.0,
) -> ThermalPrediction:
    """Fit live dT/dt slope from (elapsed_sec, temp_c) samples against the slowdown threshold."""
    if not samples:
        raise ValueError("At least one temperature sample is required.")

    current_temp = samples[-1][1]
    if current_temp >= slowdown_temp_c:
        return ThermalPrediction(
            current_temp_c=current_temp,
            slowdown_temp_c=slowdown_temp_c,
            slope_c_per_min=0.0,
            minutes_to_throttle=0.0,
            status="throttling",
            sample_count=len(samples),
        )

    if len(samples) < 2:
        return ThermalPrediction(
            current_temp_c=current_temp,
            slowdown_temp_c=slowdown_temp_c,
            slope_c_per_min=0.0,
            minutes_to_throttle=None,
            status="stable",
            sample_count=1,
        )

    # Ordinary least squares slope (deg C per second)
    n = len(samples)
    mean_t = sum(t for t, _ in samples) / n
    mean_c = sum(c for _, c in samples) / n
    denom = sum((t - mean_t) ** 2 for t, _ in samples)
    slope_per_sec = (
        sum((t - mean_t) * (c - mean_c) for t, c in samples) / denom if denom > 0 else 0.0
    )
    slope_per_min = slope_per_sec * 60.0

    # Treat <= 0.15 deg C/min as thermally steady-state
    if slope_per_min <= 0.15:
        return ThermalPrediction(
            current_temp_c=current_temp,
            slowdown_temp_c=slowdown_temp_c,
            slope_c_per_min=slope_per_min,
            minutes_to_throttle=None,
            status="stable",
            sample_count=n,
        )

    remaining_c = max(0.0, slowdown_temp_c - current_temp)
    mins = remaining_c / slope_per_min
    return ThermalPrediction(
        current_temp_c=current_temp,
        slowdown_temp_c=slowdown_temp_c,
        slope_c_per_min=slope_per_min,
        minutes_to_throttle=mins,
        status="warming",
        sample_count=n,
    )


def sample_thermal_headroom(
    *,
    duration_sec: float = 6.0,
    interval_sec: float = 2.0,
    runner: CommandRunner | None = None,
) -> ThermalPrediction:
    """Sample live GPU temperature over a short window and fit the thermal slope."""
    run = runner or default_command_runner
    slowdown = 87.0
    q_code, q_out, _ = run(["nvidia-smi", "-q", "-d", "TEMPERATURE"])
    if q_code == 0 and (m := _SLOWDOWN_TEMP_RE.search(q_out)):
        slowdown = float(m.group(1))

    samples: list[tuple[float, float]] = []
    start = time.monotonic()
    steps = max(2, int(duration_sec / max(interval_sec, 0.5)) + 1)
    for idx in range(steps):
        hw = detect_hardware(runner=run)
        if hw.devices and hw.devices[0].temperature_c is not None:
            samples.append((time.monotonic() - start, float(hw.devices[0].temperature_c)))
        if idx < steps - 1:
            time.sleep(interval_sec)

    if not samples:
        raise RuntimeError("Could not read live GPU temperature telemetry.")
    return predict_thermal_headroom(samples, slowdown_temp_c=slowdown)


def analyze_vram_contention(
    total_vram_mb: int,
    processes: list[GPUProcessUsage],
) -> ContentionReport:
    """Rank per-PID VRAM holders and identify starvation on shared GPUs."""
    ranked = sorted(processes, key=lambda p: p.used_mb, reverse=True)
    used_mb = sum(p.used_mb for p in ranked)
    free_mb = max(0, total_vram_mb - used_mb)

    warning: str | None = None
    if total_vram_mb > 0 and len(ranked) >= 2:
        top = ranked[0]
        top_share = top.used_mb / total_vram_mb
        if top_share >= 0.60 and free_mb < int(total_vram_mb * 0.25):
            others = ", ".join(f"PID {p.pid} ({p.name})" for p in ranked[1:])
            warning = (
                f"PID {top.pid} ({top.name}) holds {top.used_mb} MB ({top_share * 100:.0f}%), "
                f"leaving only {free_mb} MB free for {others}."
            )

    return ContentionReport(
        total_vram_mb=total_vram_mb,
        used_vram_mb=used_mb,
        free_vram_mb=free_mb,
        processes=ranked,
        starvation_warning=warning,
    )


def probe_vram_contention(runner: CommandRunner | None = None) -> ContentionReport:
    """Query active GPU processes via nvidia-smi and build a contention report."""
    run = runner or default_command_runner
    hw = detect_hardware(runner=run)
    if not hw.devices or hw.devices[0].vram_total_mb is None:
        raise RuntimeError("No GPU VRAM telemetry available.")

    total_mb = hw.devices[0].vram_total_mb
    code, out, _ = run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    procs: list[GPUProcessUsage] = []
    if code == 0:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                procs.append(
                    GPUProcessUsage(
                        pid=int(parts[0]),
                        name=parts[1],
                        used_mb=int(float(parts[2])),
                    )
                )
            except ValueError:
                continue
    return analyze_vram_contention(total_mb, procs)
