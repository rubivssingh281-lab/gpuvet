"""Fast FP16/BF16 GEMM micro-benchmark and FLOPS/Watt efficiency score."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import asdict, dataclass
from importlib import resources
from typing import Any

from gpuvet.backends import detect_hardware
from gpuvet.backends.base import CommandRunner, default_command_runner


@dataclass(slots=True)
class BenchResult:
    gpu_name: str
    backend: str
    dtype: str
    matrix_size: int
    iterations: int
    elapsed_sec: float
    achieved_tflops: float
    rated_tflops: float | None = None
    spec_efficiency_pct: float | None = None
    power_draw_w: float | None = None
    tflops_per_watt: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_card(self) -> str:
        rated_part = (
            f" / {self.rated_tflops:.1f} TFLOPS ({self.spec_efficiency_pct:.0f}% of rated)"
            if self.rated_tflops and self.spec_efficiency_pct is not None
            else ""
        )
        power_part = (
            f"{self.power_draw_w:.1f} W · {self.tflops_per_watt:.3f} TFLOPS/W"
            if self.power_draw_w and self.tflops_per_watt is not None
            else "power telemetry unavailable"
        )
        return "\n".join(
            [
                f"gpuvet bench — {self.gpu_name} ({self.backend.upper()} · {self.dtype})",
                f"  Throughput : {self.achieved_tflops:.2f} TFLOPS{rated_part}",
                f"  Efficiency : {power_part}",
                f"  Workload   : {self.matrix_size}x{self.matrix_size} GEMM "
                f"x {self.iterations} iters ({self.elapsed_sec:.2f}s)",
            ]
        )


def _load_gpu_specs() -> dict[str, dict[str, float]]:
    raw = resources.files("gpuvet.data").joinpath("gpu_specs.json").read_text(encoding="utf-8")
    parsed = json.loads(raw)
    gpus = parsed.get("gpus", {})
    return dict(gpus) if isinstance(gpus, dict) else {}


def lookup_rated_tflops(gpu_name: str) -> float | None:
    """Match a reported GPU name against curated FP16 Tensor TFLOPS specs (longest key first)."""
    upper = gpu_name.upper()
    specs = _load_gpu_specs()
    for key in sorted(specs.keys(), key=len, reverse=True):
        if key.upper() in upper:
            val = specs[key].get("fp16_tflops")
            return float(val) if val is not None else None
    return None


def compute_bench_result(
    *,
    gpu_name: str,
    backend: str,
    dtype: str,
    matrix_size: int,
    iterations: int,
    elapsed_sec: float,
    power_draw_w: float | None = None,
) -> BenchResult:
    """Compute achieved TFLOPS, rated spec %, and TFLOPS/Watt from GEMM timing."""
    if elapsed_sec <= 0:
        raise ValueError("elapsed_sec must be positive")
    # Standard dense GEMM FLOPs: 2 * N^3 per matmul
    total_flops = 2.0 * (matrix_size**3) * iterations
    achieved = (total_flops / elapsed_sec) / 1e12
    rated = lookup_rated_tflops(gpu_name)
    eff_pct = (achieved / rated) * 100.0 if rated and rated > 0 else None
    tpw = (achieved / power_draw_w) if power_draw_w and power_draw_w > 0 else None
    return BenchResult(
        gpu_name=gpu_name,
        backend=backend,
        dtype=dtype,
        matrix_size=matrix_size,
        iterations=iterations,
        elapsed_sec=elapsed_sec,
        achieved_tflops=achieved,
        rated_tflops=rated,
        spec_efficiency_pct=eff_pct,
        power_draw_w=power_draw_w,
        tflops_per_watt=tpw,
    )


def _sample_power_once(runner: CommandRunner) -> float | None:
    code, out, _ = runner(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"])
    if code != 0:
        return None
    for line in out.splitlines():
        try:
            return float(line.strip())
        except ValueError:
            continue
    return None


def run_benchmark(
    *,
    matrix_size: int = 4096,
    iterations: int = 40,
    duration_sec: float = 2.0,
    dtype: str = "fp16",
    python_exe: str | None = None,
    runner: CommandRunner | None = None,
) -> BenchResult:
    """Run an isolated PyTorch GEMM micro-benchmark with concurrent active power sampling."""
    run = runner or default_command_runner
    hw = detect_hardware(runner=run)
    if hw.backend == "cpu" or not hw.devices:
        raise RuntimeError("No GPU detected for benchmarking.")

    device_name = hw.devices[0].name
    device_str = "mps" if hw.backend == "mps" else "cuda"
    torch_dtype = "torch.bfloat16" if dtype == "bf16" else "torch.float16"
    py = python_exe or sys.executable

    # Run at least `iterations` and keep GPU loaded for `duration_sec` so power telemetry peaks
    script = (
        "import json, time, torch; "
        f"dev = '{device_str}'; "
        f"dt = {torch_dtype}; "
        f"a = torch.randn(({matrix_size}, {matrix_size}), device=dev, dtype=dt); "
        f"b = torch.randn(({matrix_size}, {matrix_size}), device=dev, dtype=dt); "
        "sync = torch.mps.synchronize if dev == 'mps' else torch.cuda.synchronize; "
        "_ = a @ b; sync(); "
        "t0 = time.perf_counter(); iters = 0; "
        f"while iters < {iterations} or (time.perf_counter() - t0) < {duration_sec}: "
        "    _ = a @ b; iters += 1; "
        "sync(); "
        "dt_s = time.perf_counter() - t0; "
        "print(json.dumps({'elapsed_sec': dt_s, 'iterations': iters}))"
    )

    power_samples: list[float] = []
    stop_event = threading.Event()

    def _poll_power() -> None:
        while not stop_event.is_set():
            val = _sample_power_once(run)
            if val is not None and val > 0:
                power_samples.append(val)
            stop_event.wait(0.2)

    sampler = threading.Thread(target=_poll_power, daemon=True)
    if hw.backend == "cuda":
        sampler.start()

    try:
        code, stdout, stderr = run([py, "-c", script])
    finally:
        stop_event.set()
        if sampler.is_alive():
            sampler.join(timeout=1.0)

    if code != 0:
        raise RuntimeError(f"Benchmark subprocess failed: {stderr.strip() or stdout.strip()}")

    payload = json.loads(stdout.strip().splitlines()[-1])
    elapsed_sec = float(payload["elapsed_sec"])
    actual_iters = int(payload.get("iterations", iterations))

    # Use peak active power captured during the GEMM loop (fallback to hardware probe)
    power_w = max(power_samples) if power_samples else hw.devices[0].power_draw_w

    return compute_bench_result(
        gpu_name=device_name,
        backend=hw.backend,
        dtype=dtype,
        matrix_size=matrix_size,
        iterations=actual_iters,
        elapsed_sec=elapsed_sec,
        power_draw_w=power_w,
    )
