"""Hardware attribute benchmark suites for Heavy AI/ML and Heavy Gaming workloads."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from gpuvet.backends import detect_hardware
from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.bench import lookup_rated_tflops

BenchProfile = Literal["ai", "gaming", "both"]


@dataclass(slots=True)
class TelemetrySummary:
    peak_power_w: float | None = None
    peak_temp_c: int | None = None
    avg_clock_mhz: int | None = None
    min_clock_mhz: int | None = None
    max_clock_mhz: int | None = None
    clock_drop_pct: float | None = None
    samples: int = 0


@dataclass(slots=True)
class AIMetrics:
    fp16_tflops: float | None = None
    rated_fp16_tflops: float | None = None
    spec_efficiency_pct: float | None = None
    tflops_per_watt: float | None = None
    vram_bandwidth_gbps: float | None = None
    pcie_h2d_gbps: float | None = None
    pcie_d2h_gbps: float | None = None
    sdpa_latency_ms: float | None = None


@dataclass(slots=True)
class GamingMetrics:
    fp32_tflops: float | None = None
    frame_p50_ms: float | None = None
    frame_p99_ms: float | None = None
    frame_jitter_pct: float | None = None
    frames_measured: int = 0


@dataclass(slots=True)
class HardwareSuiteReport:
    gpu_name: str
    backend: str
    profile: BenchProfile
    vram_total_mb: int | None = None
    ai: AIMetrics | None = None
    gaming: GamingMetrics | None = None
    telemetry: TelemetrySummary = field(default_factory=TelemetrySummary)
    verdicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        lines = [
            f"gpuvet hardware benchmark [{self.profile.upper()}] — "
            f"{self.gpu_name} ({self.backend.upper()})",
        ]
        if self.vram_total_mb:
            lines.append(f"  VRAM Total : {self.vram_total_mb} MB")

        if self.ai is not None:
            lines.append("")
            lines.append("  [Heavy AI/ML Attributes]")
            if self.ai.fp16_tflops is not None:
                rated = (
                    f" / {self.ai.rated_fp16_tflops:.1f} TFLOPS "
                    f"({self.ai.spec_efficiency_pct:.0f}% rated)"
                    if self.ai.rated_fp16_tflops and self.ai.spec_efficiency_pct is not None
                    else ""
                )
                tpw = (
                    f" · {self.ai.tflops_per_watt:.3f} TFLOPS/W"
                    if self.ai.tflops_per_watt is not None
                    else ""
                )
                lines.append(
                    f"  - Tensor Compute (FP16) : {self.ai.fp16_tflops:.2f} TFLOPS{rated}{tpw}"
                )
            if self.ai.vram_bandwidth_gbps is not None:
                lines.append(
                    f"  - VRAM Bandwidth        : {self.ai.vram_bandwidth_gbps:.1f} GB/s "
                    "(LLM token-gen ceiling)"
                )
            if self.ai.pcie_h2d_gbps is not None and self.ai.pcie_d2h_gbps is not None:
                lines.append(
                    f"  - PCIe Transfer         : H2D {self.ai.pcie_h2d_gbps:.1f} GB/s | "
                    f"D2H {self.ai.pcie_d2h_gbps:.1f} GB/s"
                )
            if self.ai.sdpa_latency_ms is not None:
                lines.append(f"  - Attention Kernel SDPA : {self.ai.sdpa_latency_ms:.2f} ms/step")

        if self.gaming is not None:
            lines.append("")
            lines.append("  [Heavy Gaming Attributes]")
            if self.gaming.fp32_tflops is not None:
                lines.append(f"  - Shader Compute (FP32) : {self.gaming.fp32_tflops:.2f} TFLOPS")
            if self.gaming.frame_p50_ms is not None and self.gaming.frame_p99_ms is not None:
                jitter = (
                    f" (jitter {self.gaming.frame_jitter_pct:.1f}%)"
                    if self.gaming.frame_jitter_pct is not None
                    else ""
                )
                lines.append(
                    f"  - Frame Pacing          : P50 {self.gaming.frame_p50_ms:.2f} ms | "
                    f"1% Low (P99) {self.gaming.frame_p99_ms:.2f} ms{jitter}"
                )

        t = self.telemetry
        if t.samples > 0:
            lines.append("")
            lines.append("  [Sustained Load Telemetry]")
            clk = (
                f"{t.avg_clock_mhz} MHz avg (min {t.min_clock_mhz} / max {t.max_clock_mhz} MHz, "
                f"drop {t.clock_drop_pct:.1f}%)"
                if t.avg_clock_mhz is not None and t.clock_drop_pct is not None
                else "N/A"
            )
            lines.append(f"  - Boost Clock : {clk}")
            lines.append(
                f"  - Peak Temp / Power : {t.peak_temp_c or 'N/A'} °C | "
                f"{f'{t.peak_power_w:.1f} W' if t.peak_power_w is not None else 'N/A'}"
            )

        if self.verdicts:
            lines.append("")
            lines.append("  [Hardware Verdict]")
            for v in self.verdicts:
                lines.append(f"  * {v}")
        return "\n".join(lines)


def summarize_telemetry(
    rows: list[tuple[float | None, int | None, int | None]],
) -> TelemetrySummary:
    """Aggregate (power_w, temp_c, clock_mhz) samples taken during sustained GPU load."""
    if not rows:
        return TelemetrySummary()
    powers = [r[0] for r in rows if r[0] is not None and r[0] > 0]
    temps = [r[1] for r in rows if r[1] is not None and r[1] > 0]
    clocks = [r[2] for r in rows if r[2] is not None and r[2] > 0]

    avg_clk = int(round(sum(clocks) / len(clocks))) if clocks else None
    min_clk = min(clocks) if clocks else None
    max_clk = max(clocks) if clocks else None
    drop_pct = (
        ((max_clk - min_clk) / max_clk) * 100.0
        if max_clk and min_clk is not None and max_clk > 0
        else None
    )
    return TelemetrySummary(
        peak_power_w=max(powers) if powers else None,
        peak_temp_c=max(temps) if temps else None,
        avg_clock_mhz=avg_clk,
        min_clock_mhz=min_clk,
        max_clock_mhz=max_clk,
        clock_drop_pct=drop_pct,
        samples=len(rows),
    )


def evaluate_suite_verdicts(
    *,
    vram_total_mb: int | None,
    ai: AIMetrics | None,
    gaming: GamingMetrics | None,
    telemetry: TelemetrySummary,
) -> list[str]:
    """Generate human-readable hardware verdicts from real measured attributes."""
    verdicts: list[str] = []

    if ai is not None:
        if vram_total_mb is not None:
            if vram_total_mb >= 20000:
                verdicts.append(
                    "AI/ML VRAM: High capacity (20+ GB) — ready for 14B–32B Q4 LLMs & HD video gen."
                )
            elif vram_total_mb >= 11000:
                verdicts.append(
                    "AI/ML VRAM: Mid-high capacity (12–16 GB) — solid for 7B–14B LLMs & SDXL/Flux."
                )
            else:
                verdicts.append(
                    f"AI/ML VRAM: Compact ({vram_total_mb} MB) — ideal for 7B–8B Q4 LLMs & "
                    "tiled diffusion; enable gradient checkpointing / VAE tiling."
                )
        if ai.vram_bandwidth_gbps is not None:
            tier = (
                "high-speed"
                if ai.vram_bandwidth_gbps >= 400
                else "balanced"
                if ai.vram_bandwidth_gbps >= 200
                else "bandwidth-constrained"
            )
            verdicts.append(
                f"AI/ML Memory Bandwidth: {ai.vram_bandwidth_gbps:.0f} GB/s ({tier} for token gen)."
            )

    if gaming is not None and gaming.frame_jitter_pct is not None:
        if gaming.frame_jitter_pct <= 8.0:
            verdicts.append(
                f"Gaming Frame Pacing: Smooth (P99 jitter {gaming.frame_jitter_pct:.1f}%)."
            )
        elif gaming.frame_jitter_pct <= 20.0:
            verdicts.append(
                f"Gaming Frame Pacing: Moderate (P99 jitter {gaming.frame_jitter_pct:.1f}%) "
                "— check background apps or power plan."
            )
        else:
            verdicts.append(
                f"Gaming Frame Pacing: High stutter (P99 jitter {gaming.frame_jitter_pct:.1f}%) "
                "— inspect thermal throttling or VRAM contention."
            )

    if telemetry.clock_drop_pct is not None and telemetry.clock_drop_pct >= 12.0:
        verdicts.append(
            f"Sustained Clocks: Dropped {telemetry.clock_drop_pct:.1f}% under load "
            f"(peak {telemetry.peak_temp_c or '?'} °C) — thermal or power-limit throttling active."
        )
    elif telemetry.avg_clock_mhz is not None:
        verdicts.append(
            f"Sustained Clocks: Stable boost around {telemetry.avg_clock_mhz} MHz "
            f"(peak {telemetry.peak_temp_c or '?'} °C)."
        )

    return verdicts


def _poll_nvidia_telemetry(runner: CommandRunner) -> tuple[float | None, int | None, int | None]:
    code, out, _ = runner(
        [
            "nvidia-smi",
            "--query-gpu=power.draw,temperature.gpu,clocks.current.graphics",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0:
        return None, None, None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pwr = float(parts[0]) if parts[0] not in {"", "N/A"} else None
        except ValueError:
            pwr = None
        try:
            tmp = int(float(parts[1])) if parts[1] not in {"", "N/A"} else None
        except ValueError:
            tmp = None
        try:
            clk = int(float(parts[2])) if parts[2] not in {"", "N/A"} else None
        except ValueError:
            clk = None
        return pwr, tmp, clk
    return None, None, None


def _build_suite_script(device_str: str, profile: BenchProfile, duration_sec: float) -> str:
    run_ai = profile in {"ai", "both"}
    run_gaming = profile in {"gaming", "both"}
    return f"""
import json, time, torch
import torch.nn.functional as F

dev = "{device_str}"
sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize
out = {{}}

if {run_ai!r}:
    # 1. FP16 Tensor Core GEMM
    n = 4096
    a = torch.randn((n, n), device=dev, dtype=torch.float16)
    b = torch.randn((n, n), device=dev, dtype=torch.float16)
    _ = a @ b; sync()
    t0 = time.perf_counter(); iters = 0
    while iters < 30 or (time.perf_counter() - t0) < {duration_sec}:
        _ = a @ b; iters += 1
    sync()
    dt = time.perf_counter() - t0
    out["fp16_tflops"] = (2.0 * (n ** 3) * iters / dt) / 1e12
    del a, b

    # 2. VRAM Memory Bandwidth (256 MB read+write streaming copy)
    numel = 64 * 1024 * 1024  # 64M fp32 = 256 MB
    src = torch.empty(numel, device=dev, dtype=torch.float32)
    dst = torch.empty_like(src)
    dst.copy_(src); sync()
    t0 = time.perf_counter(); bw_iters = 20
    for _ in range(bw_iters):
        dst.copy_(src)
    sync()
    dt_bw = time.perf_counter() - t0
    # Read + write = 2 * 256 MB per copy
    out["vram_bandwidth_gbps"] = (2.0 * src.numel() * 4 * bw_iters / dt_bw) / 1e9
    del src, dst

    # 3. PCIe H2D / D2H Transfer (128 MB pinned host buffer)
    if dev == "cuda":
        host = torch.empty(32 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
        gpu_buf = torch.empty_like(host, device="cuda")
        gpu_buf.copy_(host); sync()
        t0 = time.perf_counter()
        for _ in range(10):
            gpu_buf.copy_(host, non_blocking=False)
        sync()
        out["pcie_h2d_gbps"] = (host.numel() * 4 * 10 / (time.perf_counter() - t0)) / 1e9

        t0 = time.perf_counter()
        for _ in range(10):
            host.copy_(gpu_buf, non_blocking=False)
        sync()
        out["pcie_d2h_gbps"] = (host.numel() * 4 * 10 / (time.perf_counter() - t0)) / 1e9
        del host, gpu_buf

    # 4. Scaled Dot-Product Attention (SDPA) latency
    q = torch.randn((4, 16, 512, 64), device=dev, dtype=torch.float16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    _ = F.scaled_dot_product_attention(q, k, v); sync()
    t0 = time.perf_counter()
    for _ in range(25):
        _ = F.scaled_dot_product_attention(q, k, v)
    sync()
    out["sdpa_latency_ms"] = ((time.perf_counter() - t0) / 25.0) * 1000.0
    del q, k, v

if {run_gaming!r}:
    # 1. FP32 Shader Compute throughput
    n = 3072
    a = torch.randn((n, n), device=dev, dtype=torch.float32)
    b = torch.randn((n, n), device=dev, dtype=torch.float32)
    _ = a @ b; sync()
    t0 = time.perf_counter(); iters = 0
    while iters < 20 or (time.perf_counter() - t0) < {duration_sec}:
        _ = a @ b; iters += 1
    sync()
    dt = time.perf_counter() - t0
    out["fp32_tflops"] = (2.0 * (n ** 3) * iters / dt) / 1e12

    # 2. Frame-pacing & 1% Low (P99) stability across 90 fixed synthetic frames
    frame_a = torch.randn((2048, 2048), device=dev, dtype=torch.float32)
    frame_b = torch.randn((2048, 2048), device=dev, dtype=torch.float32)
    _ = frame_a @ frame_b; sync()
    times_ms = []
    for _ in range(90):
        ft0 = time.perf_counter()
        _ = frame_a @ frame_b
        sync()
        times_ms.append((time.perf_counter() - ft0) * 1000.0)
    times_ms.sort()
    p50 = times_ms[len(times_ms) // 2]
    p99 = times_ms[min(len(times_ms) - 1, int(len(times_ms) * 0.99))]
    out["frame_p50_ms"] = p50
    out["frame_p99_ms"] = p99
    out["frame_jitter_pct"] = ((p99 - p50) / p50) * 100.0 if p50 > 0 else 0.0
    out["frames_measured"] = len(times_ms)

print(json.dumps(out))
"""


def run_hardware_suite(
    *,
    profile: BenchProfile = "both",
    duration_sec: float = 2.0,
    python_exe: str | None = None,
    runner: CommandRunner | None = None,
) -> HardwareSuiteReport:
    """Run Heavy AI/ML and/or Heavy Gaming hardware attribute benchmarks with live telemetry."""
    run = runner or default_command_runner
    hw = detect_hardware(runner=run)
    if hw.backend == "cpu" or not hw.devices:
        raise RuntimeError("No GPU detected for hardware benchmarking.")

    dev = hw.devices[0]
    device_str = "mps" if hw.backend == "mps" else "cuda"
    py = python_exe or sys.executable
    script = _build_suite_script(device_str, profile, duration_sec)

    telemetry_rows: list[tuple[float | None, int | None, int | None]] = []
    stop_event = threading.Event()

    def _poll() -> None:
        while not stop_event.is_set():
            row = _poll_nvidia_telemetry(run)
            if any(x is not None for x in row):
                telemetry_rows.append(row)
            stop_event.wait(0.25)

    sampler = threading.Thread(target=_poll, daemon=True)
    if hw.backend == "cuda":
        sampler.start()

    try:
        code, stdout, stderr = run([py, "-c", script])
    finally:
        stop_event.set()
        if sampler.is_alive():
            sampler.join(timeout=1.0)

    if code != 0:
        raise RuntimeError(f"Hardware benchmark failed: {stderr.strip() or stdout.strip()}")

    raw = json.loads(stdout.strip().splitlines()[-1])
    telemetry = summarize_telemetry(telemetry_rows)

    ai_metrics: AIMetrics | None = None
    if profile in {"ai", "both"}:
        fp16 = float(raw["fp16_tflops"]) if "fp16_tflops" in raw else None
        rated = lookup_rated_tflops(dev.name)
        eff = (fp16 / rated) * 100.0 if fp16 and rated else None
        tpw = (
            (fp16 / telemetry.peak_power_w)
            if fp16 and telemetry.peak_power_w and telemetry.peak_power_w > 0
            else None
        )
        ai_metrics = AIMetrics(
            fp16_tflops=fp16,
            rated_fp16_tflops=rated,
            spec_efficiency_pct=eff,
            tflops_per_watt=tpw,
            vram_bandwidth_gbps=raw.get("vram_bandwidth_gbps"),
            pcie_h2d_gbps=raw.get("pcie_h2d_gbps"),
            pcie_d2h_gbps=raw.get("pcie_d2h_gbps"),
            sdpa_latency_ms=raw.get("sdpa_latency_ms"),
        )

    gaming_metrics: GamingMetrics | None = None
    if profile in {"gaming", "both"}:
        gaming_metrics = GamingMetrics(
            fp32_tflops=raw.get("fp32_tflops"),
            frame_p50_ms=raw.get("frame_p50_ms"),
            frame_p99_ms=raw.get("frame_p99_ms"),
            frame_jitter_pct=raw.get("frame_jitter_pct"),
            frames_measured=int(raw.get("frames_measured", 0)),
        )

    verdicts = evaluate_suite_verdicts(
        vram_total_mb=dev.vram_total_mb,
        ai=ai_metrics,
        gaming=gaming_metrics,
        telemetry=telemetry,
    )
    return HardwareSuiteReport(
        gpu_name=dev.name,
        backend=hw.backend,
        profile=profile,
        vram_total_mb=dev.vram_total_mb,
        ai=ai_metrics,
        gaming=gaming_metrics,
        telemetry=telemetry,
        verdicts=verdicts,
    )
