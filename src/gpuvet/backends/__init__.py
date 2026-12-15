"""Auto-detecting GPU backend registry (CUDA -> ROCm -> MPS -> CPU fallback)."""

from __future__ import annotations

from gpuvet.backends.base import CommandRunner, HardwareProbe, default_command_runner
from gpuvet.backends.cuda import CudaBackend
from gpuvet.backends.mps import MpsBackend
from gpuvet.backends.rocm import RocmBackend


def detect_hardware(runner: CommandRunner | None = None) -> HardwareProbe:
    """Probe the local machine using the first available GPU backend."""
    run = runner or default_command_runner
    for backend in (CudaBackend(), RocmBackend(), MpsBackend()):
        if backend.is_available(run):
            return backend.probe(run)
    return HardwareProbe(backend="cpu")
