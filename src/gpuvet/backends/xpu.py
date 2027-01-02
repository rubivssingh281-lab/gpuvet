"""Intel XPU / Arc hardware probe via xpu-smi (with sycl-ls fallback)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from gpuvet.backends.base import CommandRunner, default_command_runner

_SYCL_INTEL_RE = re.compile(r"\[(?:level_zero|opencl):gpu\]\s+Intel.*?,([^\r\n]+)", re.IGNORECASE)


@dataclass(frozen=True)
class XpuDeviceSummary:
    """Detected Intel Arc / Data Center GPU Max device summary."""

    index: int
    name: str
    vendor: str = "intel"
    pci_bdf: str | None = None
    uuid: str | None = None
    vram_total_mb: int | None = None
    driver_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_xpu_smi_json(raw: str) -> list[XpuDeviceSummary]:
    """Parse `xpu-smi discovery -j` JSON payload into XpuDeviceSummary records."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    dev_list = data.get("device_list")
    if not isinstance(dev_list, list):
        return []

    results: list[XpuDeviceSummary] = []
    for idx, item in enumerate(dev_list):
        if not isinstance(item, dict):
            continue
        name = str(item.get("device_name") or f"Intel XPU {idx}").strip()
        dev_id = item.get("device_id")
        index = int(dev_id) if isinstance(dev_id, int) else idx
        mem_raw = item.get("memory_physical_size_byte")
        vram_mb: int | None = None
        if isinstance(mem_raw, (int, float)) and mem_raw > 0:
            vram_mb = int(mem_raw // (1024 * 1024))
        elif isinstance(mem_raw, str) and mem_raw.strip().isdigit():
            vram_mb = int(int(mem_raw.strip()) // (1024 * 1024))
        results.append(
            XpuDeviceSummary(
                index=index,
                name=name,
                pci_bdf=str(item["pci_bdf_address"]) if item.get("pci_bdf_address") else None,
                uuid=str(item["uuid"]) if item.get("uuid") else None,
                vram_total_mb=vram_mb,
                driver_version=str(item["driver_version"]) if item.get("driver_version") else None,
            )
        )
    return results


def probe_xpu(runner: CommandRunner | None = None) -> list[XpuDeviceSummary]:
    """Probe Intel Arc / Data Center GPUs via `xpu-smi discovery -j` or `sycl-ls`."""
    run = runner or default_command_runner
    code, stdout, _ = run(["xpu-smi", "discovery", "-j"])
    if code == 0 and stdout.strip():
        parsed = _parse_xpu_smi_json(stdout)
        if parsed:
            return parsed

    code_sycl, out_sycl, _ = run(["sycl-ls"])
    if code_sycl == 0 and out_sycl.strip():
        devices: list[XpuDeviceSummary] = []
        for idx, match in enumerate(_SYCL_INTEL_RE.finditer(out_sycl)):
            label = match.group(1).strip()
            devices.append(XpuDeviceSummary(index=idx, name=label))
        return devices

    return []
