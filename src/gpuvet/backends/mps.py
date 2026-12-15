"""Apple Silicon MPS backend probe."""

from __future__ import annotations

import platform

from gpuvet.backends.base import CommandRunner, HardwareProbe
from gpuvet.models import BackendKind, GPUDevice


class MpsBackend:
    name: BackendKind = "mps"

    def is_available(self, runner: CommandRunner) -> bool:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return False
        code, out, _ = runner(["sysctl", "-n", "machdep.cpu.brand_string"])
        return code == 0 and "Apple" in out

    def probe(self, runner: CommandRunner) -> HardwareProbe:
        code, out, _ = runner(["sysctl", "-n", "machdep.cpu.brand_string"])
        chip = out.strip() if code == 0 and out.strip() else "Apple Silicon"
        return HardwareProbe(
            backend="mps",
            driver_version=platform.mac_ver()[0] or None,
            devices=[GPUDevice(index=0, name=chip, vendor="Apple")],
        )
