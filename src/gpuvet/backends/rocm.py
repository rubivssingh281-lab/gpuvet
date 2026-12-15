"""AMD ROCm backend probe (foundation for v1 auto-detect and v2 deep ROCm 7 diagnostics)."""

from __future__ import annotations

import json

from gpuvet.backends.base import CommandRunner, HardwareProbe
from gpuvet.models import BackendKind, GPUDevice


class RocmBackend:
    name: BackendKind = "rocm"

    def is_available(self, runner: CommandRunner) -> bool:
        code, stdout, _ = runner(["rocm-smi", "--showproductname", "--json"])
        return code == 0 and bool(stdout.strip())

    def probe(self, runner: CommandRunner) -> HardwareProbe:
        devices: list[GPUDevice] = []
        driver_version: str | None = None

        code, out, _ = runner(["rocm-smi", "--showproductname", "--showdriverversion", "--json"])
        if code == 0:
            try:
                parsed = json.loads(out)
                if isinstance(parsed, dict):
                    sys_info = parsed.get("system", {})
                    if isinstance(sys_info, dict):
                        driver_version = sys_info.get("Driver version")
                    idx = 0
                    for key, val in parsed.items():
                        if key.startswith("card") and isinstance(val, dict):
                            name = val.get("Card series") or val.get("Card model") or key
                            devices.append(GPUDevice(index=idx, name=str(name), vendor="AMD"))
                            idx += 1
            except json.JSONDecodeError:
                pass

        return HardwareProbe(
            backend="rocm",
            driver_version=driver_version,
            devices=devices,
        )
