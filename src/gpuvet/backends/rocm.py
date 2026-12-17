"""AMD ROCm 6/7 backend probe (Windows & Linux via rocm-smi + hipconfig)."""

from __future__ import annotations

import json
import re

from gpuvet.backends.base import CommandRunner, HardwareProbe
from gpuvet.models import BackendKind, GPUDevice

_HIP_VER_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")


def _to_mb(val: object) -> int | None:
    if val is None:
        return None
    try:
        num = float(str(val).strip())
        # rocm-smi reports bytes when large
        return int(num / (1024 * 1024)) if num > 1_000_000 else int(num)
    except ValueError:
        return None


def _to_int(val: object) -> int | None:
    if val is None:
        return None
    try:
        return int(float(str(val).strip()))
    except ValueError:
        return None


def _to_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).strip())
    except ValueError:
        return None


class RocmBackend:
    name: BackendKind = "rocm"

    def is_available(self, runner: CommandRunner) -> bool:
        code, stdout, _ = runner(["rocm-smi", "--showproductname", "--json"])
        return code == 0 and bool(stdout.strip())

    def probe(self, runner: CommandRunner) -> HardwareProbe:
        devices: list[GPUDevice] = []
        driver_version: str | None = None
        hip_version: str | None = None

        code, out, _ = runner(
            [
                "rocm-smi",
                "--showproductname",
                "--showdriverversion",
                "--showmeminfo",
                "vram",
                "--showtemp",
                "--showpower",
                "--json",
            ]
        )
        if code == 0:
            try:
                parsed = json.loads(out)
                if isinstance(parsed, dict):
                    sys_info = parsed.get("system", {})
                    if isinstance(sys_info, dict):
                        driver_version = sys_info.get("Driver version")
                    idx = 0
                    for key, val in sorted(parsed.items()):
                        if not key.startswith("card") or not isinstance(val, dict):
                            continue
                        name = val.get("Card series") or val.get("Card model") or key
                        gfx = val.get("GFX Version") or val.get("Card SKU")
                        vram_total = _to_mb(val.get("VRAM Total Memory (B)"))
                        vram_used = _to_mb(val.get("VRAM Total Used Memory (B)"))
                        temp_c = _to_int(
                            val.get("Temperature (Sensor edge) (C)")
                            or val.get("Temperature (Sensor junction) (C)")
                        )
                        power_w = _to_float(val.get("Average Graphics Package Power (W)"))
                        devices.append(
                            GPUDevice(
                                index=idx,
                                name=str(name),
                                vendor="AMD",
                                vram_total_mb=vram_total,
                                vram_used_mb=vram_used,
                                temperature_c=temp_c,
                                power_draw_w=power_w,
                                compute_capability=str(gfx) if gfx else None,
                            )
                        )
                        idx += 1
            except json.JSONDecodeError:
                pass

        hip_code, hip_out, _ = runner(["hipconfig", "--version"])
        if hip_code == 0 and (m := _HIP_VER_RE.search(hip_out)):
            hip_version = m.group(1)

        return HardwareProbe(
            backend="rocm",
            driver_version=driver_version,
            driver_max_cuda=hip_version,
            devices=devices,
        )
