"""NVIDIA CUDA backend probe (nvidia-smi + nvcc)."""

from __future__ import annotations

import re

from gpuvet.backends.base import CommandRunner, HardwareProbe
from gpuvet.models import BackendKind, GPUDevice

_CUDA_HEADER_RE = re.compile(r"CUDA\s+Version\s*:\s*(\d+\.\d+)", re.IGNORECASE)
_DRIVER_HEADER_RE = re.compile(r"Driver\s+Version\s*:\s*([\d.]+)", re.IGNORECASE)
_NVCC_RE = re.compile(r"release\s+(\d+\.\d+)")


def _safe_int(val: str) -> int | None:
    val = val.strip()
    if not val or val.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _safe_float(val: str) -> float | None:
    val = val.strip()
    if not val or val.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(val)
    except ValueError:
        return None


class CudaBackend:
    name: BackendKind = "cuda"

    def is_available(self, runner: CommandRunner) -> bool:
        code, stdout, _ = runner(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        return code == 0 and bool(stdout.strip())

    def probe(self, runner: CommandRunner) -> HardwareProbe:
        driver_version: str | None = None
        driver_max_cuda: str | None = None
        nvcc_version: str | None = None
        devices: list[GPUDevice] = []

        # 1. Header probe for driver + max supported CUDA version
        code, header_out, _ = runner(["nvidia-smi"])
        if code == 0:
            if m := _DRIVER_HEADER_RE.search(header_out):
                driver_version = m.group(1)
            if m := _CUDA_HEADER_RE.search(header_out):
                driver_max_cuda = m.group(1)

        # 1b. Fallback to `nvidia-smi -q` if table header omitted/truncated CUDA Version on Windows
        if driver_max_cuda is None:
            q_hdr_code, q_hdr_out, _ = runner(["nvidia-smi", "-q"])
            if q_hdr_code == 0:
                if m := _CUDA_HEADER_RE.search(q_hdr_out):
                    driver_max_cuda = m.group(1)
                if driver_version is None and (m := _DRIVER_HEADER_RE.search(q_hdr_out)):
                    driver_version = m.group(1)

        # 2. Structured per-GPU query
        q_code, q_out, _ = runner(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.used,"
                "temperature.gpu,power.draw,compute_cap",
                "--format=csv,noheader,nounits",
            ]
        )
        if q_code == 0:
            for line in q_out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 8:
                    continue
                idx = _safe_int(parts[0])
                if idx is None:
                    continue
                if driver_version is None and parts[2]:
                    driver_version = parts[2]
                devices.append(
                    GPUDevice(
                        index=idx,
                        name=parts[1],
                        vendor="NVIDIA",
                        vram_total_mb=_safe_int(parts[3]),
                        vram_used_mb=_safe_int(parts[4]),
                        temperature_c=_safe_int(parts[5]),
                        power_draw_w=_safe_float(parts[6]),
                        compute_capability=parts[7] if parts[7] not in {"", "N/A"} else None,
                    )
                )

        # 3. Optional local nvcc version (informational unless --check-nvcc)
        nv_code, nv_out, _ = runner(["nvcc", "--version"])
        if nv_code == 0:
            if m := _NVCC_RE.search(nv_out):
                nvcc_version = m.group(1)

        return HardwareProbe(
            backend="cuda",
            driver_version=driver_version,
            driver_max_cuda=driver_max_cuda,
            nvcc_version=nvcc_version,
            devices=devices,
        )
