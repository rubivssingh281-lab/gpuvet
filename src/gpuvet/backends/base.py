"""Backend protocol and command runner helpers for pluggable GPU providers."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from gpuvet.models import BackendKind, GPUDevice

CommandRunner = Callable[[list[str]], tuple[int, str, str]]


def default_command_runner(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    """Run a subprocess safely without raising on missing binary or timeout."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out: {' '.join(cmd)}"
    except OSError as exc:
        return 1, "", str(exc)


@dataclass(slots=True)
class HardwareProbe:
    backend: BackendKind
    driver_version: str | None = None
    driver_max_cuda: str | None = None
    nvcc_version: str | None = None
    devices: list[GPUDevice] = field(default_factory=list)


class GPUBackend(Protocol):
    name: BackendKind

    def is_available(self, runner: CommandRunner) -> bool: ...

    def probe(self, runner: CommandRunner) -> HardwareProbe: ...
