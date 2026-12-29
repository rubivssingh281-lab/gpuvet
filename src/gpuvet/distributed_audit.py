"""Multi-GPU NCCL / DDP topology and environment variable readiness auditor."""

from __future__ import annotations

import os
import platform
from collections.abc import Mapping
from dataclasses import dataclass, field

from gpuvet.models import GPUDevice


@dataclass(slots=True)
class DistributedAuditReport:
    gpu_count: int
    recommended_backend: str
    nvlink_detected: bool
    warnings: list[str] = field(default_factory=list)
    recommended_env: dict[str, str] = field(default_factory=dict)
    torchrun_hint: str = ""


def parse_nvlink_from_topo(topo_text: str) -> bool:
    """Return True if ``nvidia-smi topo -m`` output reports any NVLink (NV1..NV18) links."""
    for line in topo_text.splitlines():
        if not line.strip().startswith("GPU"):
            continue
        tokens = line.split()
        if any(tok.startswith("NV") and tok[2:].isdigit() for tok in tokens[1:]):
            return True
    return False


def audit_distributed_readiness(
    devices: list[GPUDevice],
    *,
    os_name: str | None = None,
    env: Mapping[str, str] | None = None,
    topo_output: str = "",
) -> DistributedAuditReport:
    """Audit multi-GPU DDP/NCCL readiness, interconnect topology, and env flags."""
    active_os = os_name or platform.system()
    source_env = os.environ if env is None else env
    gpu_count = len(devices)
    nvlink = parse_nvlink_from_topo(topo_output)
    warnings: list[str] = []
    rec_env: dict[str, str] = {}

    if active_os == "Windows":
        backend = "gloo"
        if gpu_count > 1:
            warnings.append(
                "PyTorch NCCL is unsupported natively on Windows; use backend='gloo' "
                "or run multi-GPU DDP inside WSL2 / Linux."
            )
    elif gpu_count >= 1:
        backend = "nccl"
    else:
        backend = "gloo"

    if gpu_count > 1:
        unique_names = {d.name for d in devices}
        if len(unique_names) > 1:
            warnings.append(
                f"Heterogeneous GPU topology detected ({', '.join(sorted(unique_names))}). "
                "DDP step time will bottleneck on the slowest GPU."
            )
        if not nvlink and active_os != "Windows":
            warnings.append(
                "No NVLink interconnect detected in GPU topology; AllReduce will traverse PCIe."
            )
        if source_env.get("NCCL_P2P_DISABLE") == "1":
            warnings.append("NCCL_P2P_DISABLE=1 is set; peer-to-peer GPU transfers are disabled.")
        if source_env.get("TORCH_NCCL_ASYNC_ERROR_HANDLING") != "1" and backend == "nccl":
            rec_env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        if "NCCL_DEBUG" not in source_env and backend == "nccl":
            rec_env["NCCL_DEBUG"] = "WARN"

    visible = source_env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() == "":
        warnings.append("CUDA_VISIBLE_DEVICES is set to an empty string, hiding all CUDA GPUs.")

    nproc = max(1, gpu_count)
    torchrun_hint = f"torchrun --standalone --nproc_per_node={nproc} train.py"

    return DistributedAuditReport(
        gpu_count=gpu_count,
        recommended_backend=backend,
        nvlink_detected=nvlink,
        warnings=warnings,
        recommended_env=rec_env,
        torchrun_hint=torchrun_hint,
    )
