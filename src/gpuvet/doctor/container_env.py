"""WSL2 GPU passthrough and Docker / NVIDIA Container Toolkit diagnostics (GPUVET012, GPUVET013)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from gpuvet.models import DiagnosticFinding


@dataclass(slots=True)
class ContainerProbeSnapshot:
    is_wsl2: bool
    is_container: bool
    wsl_libcuda_present: bool
    linux_nvidia_driver_conflict: bool
    dev_nvidia_present: bool
    nvidia_visible_devices: str | None


def probe_container_runtime(
    *,
    proc_version_path: Path = Path("/proc/version"),
    dockerenv_path: Path = Path("/.dockerenv"),
    cgroup_path: Path = Path("/proc/1/cgroup"),
    wsl_libcuda_path: Path = Path("/usr/lib/wsl/lib/libcuda.so.1"),
    linux_nvidia_lib_path: Path = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
    dev_dir: Path = Path("/dev"),
    env: Mapping[str, str] | None = None,
) -> ContainerProbeSnapshot:
    """Collect read-only WSL2 and container GPU passthrough signals."""
    cur_env = env if env is not None else os.environ

    proc_ver = ""
    if proc_version_path.is_file():
        try:
            proc_ver = proc_version_path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            proc_ver = ""
    is_wsl2 = "microsoft" in proc_ver and ("wsl2" in proc_ver or "microsoft-standard" in proc_ver)

    cgroup_txt = ""
    if cgroup_path.is_file():
        try:
            cgroup_txt = cgroup_path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            cgroup_txt = ""
    is_container = dockerenv_path.exists() or any(
        tok in cgroup_txt for tok in ("docker", "kubepods", "containerd", "podman")
    )

    wsl_libcuda_present = wsl_libcuda_path.is_file()
    linux_conflict = (
        is_wsl2 and linux_nvidia_lib_path.is_file() and not linux_nvidia_lib_path.is_symlink()
    )

    dev_nvidia_present = False
    if dev_dir.is_dir():
        try:
            dev_nvidia_present = any(p.name.startswith("nvidia") for p in dev_dir.iterdir())
        except OSError:
            dev_nvidia_present = False

    visible = cur_env.get("NVIDIA_VISIBLE_DEVICES")
    return ContainerProbeSnapshot(
        is_wsl2=is_wsl2,
        is_container=is_container,
        wsl_libcuda_present=wsl_libcuda_present,
        linux_nvidia_driver_conflict=linux_conflict,
        dev_nvidia_present=dev_nvidia_present,
        nvidia_visible_devices=visible,
    )


def evaluate_container_environment(
    snapshot: ContainerProbeSnapshot,
    *,
    backend: str,
) -> list[DiagnosticFinding]:
    """Produce GPUVET012 (WSL2) and GPUVET013 (Docker/Container) diagnostic findings."""
    findings: list[DiagnosticFinding] = []

    if snapshot.is_wsl2:
        if snapshot.linux_nvidia_driver_conflict:
            findings.append(
                DiagnosticFinding(
                    code="GPUVET012",
                    severity="error",
                    title="Conflicting native Linux NVIDIA driver installed inside WSL2",
                    detail=(
                        "Detected a non-symlink /usr/lib/x86_64-linux-gnu/libcuda.so.1 inside "
                        "WSL2. WSL2 must exclusively use the Windows host driver bridged via "
                        "/usr/lib/wsl/lib/libcuda.so.1; native Linux driver packages break CUDA."
                    ),
                    fix_command="sudo apt-get purge -y 'nvidia-driver-*' 'libnvidia-*'",
                    auto_fixable=False,
                    requires_reboot=False,
                )
            )
        elif backend == "cpu" and not snapshot.wsl_libcuda_present:
            findings.append(
                DiagnosticFinding(
                    code="GPUVET012",
                    severity="warn",
                    title="WSL2 GPU passthrough library missing (/usr/lib/wsl/lib/libcuda.so.1)",
                    detail=(
                        "Running under WSL2 without /usr/lib/wsl/lib/libcuda.so.1. Ensure a "
                        "WSL-enabled NVIDIA Windows driver is installed on the host and restart "
                        "WSL with `wsl --shutdown`."
                    ),
                    auto_fixable=False,
                )
            )

    if snapshot.is_container and backend == "cpu":
        if (
            snapshot.nvidia_visible_devices in {None, "", "void"}
            and not snapshot.dev_nvidia_present
        ):
            findings.append(
                DiagnosticFinding(
                    code="GPUVET013",
                    severity="info",
                    title="Container has no NVIDIA GPU passthrough devices (/dev/nvidia*)",
                    detail=(
                        "Running in a container without /dev/nvidia* or NVIDIA_VISIBLE_DEVICES. "
                        "If this host has an NVIDIA GPU, launch with `docker run --gpus all` and "
                        "ensure nvidia-container-toolkit is configured."
                    ),
                    auto_fixable=False,
                )
            )
        elif snapshot.nvidia_visible_devices and not snapshot.dev_nvidia_present:
            findings.append(
                DiagnosticFinding(
                    code="GPUVET013",
                    severity="error",
                    title="NVIDIA_VISIBLE_DEVICES is set but /dev/nvidia* is absent in container",
                    detail=(
                        f"NVIDIA_VISIBLE_DEVICES={snapshot.nvidia_visible_devices!r}, yet no "
                        "/dev/nvidia* device nodes were mounted. The NVIDIA Container Runtime "
                        "hook is likely not enabled in Docker/containerd."
                    ),
                    fix_command="sudo nvidia-ctk runtime configure --runtime=docker",
                    auto_fixable=False,
                )
            )

    return findings
