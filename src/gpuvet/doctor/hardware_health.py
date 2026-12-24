"""Hardware link and reliability diagnostics: PCIe gen/width, BAR1 (ReBAR), ECC, compute mode."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.models import DiagnosticFinding


@dataclass(slots=True)
class GPUHardwareHealth:
    index: int
    name: str
    pcie_gen_max: int | None = None
    pcie_gen_current: int | None = None
    pcie_width_max: int | None = None
    pcie_width_current: int | None = None
    bar1_total_mb: int | None = None
    vram_total_mb: int | None = None
    ecc_enabled: bool | None = None
    ecc_uncorrected_volatile: int | None = None
    ecc_uncorrected_aggregate: int | None = None
    retired_pages_double_bit: int | None = None
    compute_mode: str | None = None
    persistence_mode: str | None = None


def _parse_int(text: str | None) -> int | None:
    if not text:
        return None
    cleaned = text.strip().split()[0].replace(",", "").rstrip("xX")
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _parse_mib(text: str | None) -> int | None:
    if not text:
        return None
    parts = text.strip().split()
    if len(parts) >= 2 and parts[0].replace(",", "").isdigit():
        val = int(parts[0].replace(",", ""))
        unit = parts[1].lower()
        if unit in {"mib", "mb"}:
            return val
        if unit in {"gib", "gb"}:
            return val * 1024
    return _parse_int(text)


def _text(node: ET.Element | None, path: str) -> str | None:
    if node is None:
        return None
    found = node.find(path)
    if found is None or found.text is None:
        return None
    raw = found.text.strip()
    return None if raw in {"", "N/A", "Unknown"} else raw


def parse_nvidia_smi_health_xml(xml_text: str) -> list[GPUHardwareHealth]:
    """Parse ``nvidia-smi -q -x`` output into per-GPU hardware health snapshots."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    records: list[GPUHardwareHealth] = []
    for idx, gpu in enumerate(root.findall("gpu")):
        name = _text(gpu, "product_name") or f"GPU {idx}"
        ecc_raw = _text(gpu, "ecc_mode/current_ecc")
        ecc_enabled: bool | None = None
        if ecc_raw is not None:
            ecc_enabled = ecc_raw.lower() == "enabled"

        records.append(
            GPUHardwareHealth(
                index=idx,
                name=name,
                pcie_gen_max=_parse_int(_text(gpu, "pci/pci_gpu_link_info/pcie_gen/max_link_gen")),
                pcie_gen_current=_parse_int(
                    _text(gpu, "pci/pci_gpu_link_info/pcie_gen/current_link_gen")
                ),
                pcie_width_max=_parse_int(
                    _text(gpu, "pci/pci_gpu_link_info/link_widths/max_link_width")
                ),
                pcie_width_current=_parse_int(
                    _text(gpu, "pci/pci_gpu_link_info/link_widths/current_link_width")
                ),
                bar1_total_mb=_parse_mib(_text(gpu, "bar1_memory_usage/total")),
                vram_total_mb=_parse_mib(_text(gpu, "fb_memory_usage/total")),
                ecc_enabled=ecc_enabled,
                ecc_uncorrected_volatile=_parse_int(
                    _text(gpu, "ecc_errors/volatile/dram_uncorrectable")
                ),
                ecc_uncorrected_aggregate=_parse_int(
                    _text(gpu, "ecc_errors/aggregate/dram_uncorrectable")
                ),
                retired_pages_double_bit=_parse_int(
                    _text(gpu, "retired_pages/multiple_single_bit_retirement/retired_count")
                ),
                compute_mode=_text(gpu, "compute_mode"),
                persistence_mode=_text(gpu, "persistence_mode"),
            )
        )
    return records


def probe_hardware_health(*, runner: CommandRunner | None = None) -> list[GPUHardwareHealth]:
    """Run ``nvidia-smi -q -x`` and parse PCIe, BAR1, ECC, and mode telemetry."""
    run = runner or default_command_runner
    rc, stdout, _ = run(["nvidia-smi", "-q", "-x"])
    if rc != 0 or not stdout.strip():
        return []
    return parse_nvidia_smi_health_xml(stdout)


def evaluate_hardware_health(
    records: list[GPUHardwareHealth],
) -> list[DiagnosticFinding]:
    """Evaluate PCIe link downgrades, ECC errors, and small BAR1 (ReBAR disabled)."""
    findings: list[DiagnosticFinding] = []
    for rec in records:
        label = f"GPU {rec.index} ({rec.name})"

        if (
            rec.pcie_width_current is not None
            and rec.pcie_width_max is not None
            and rec.pcie_width_current < rec.pcie_width_max
        ):
            findings.append(
                DiagnosticFinding(
                    code="GPUVET014",
                    severity="warn",
                    title="PCIe link width downgraded",
                    detail=(
                        f"{label} is linked at x{rec.pcie_width_current} "
                        f"instead of its maximum x{rec.pcie_width_max} width. "
                        "Host-to-device transfers and multi-GPU collectives may lose bandwidth."
                    ),
                    fix_command="Reseat GPU/riser or verify BIOS PCIe lane bifurcation settings.",
                    auto_fixable=False,
                )
            )
        elif (
            rec.pcie_gen_current is not None
            and rec.pcie_gen_max is not None
            and rec.pcie_gen_current < rec.pcie_gen_max
        ):
            # Idle power saving often drops PCIe gen; surface as info rather than warn.
            findings.append(
                DiagnosticFinding(
                    code="GPUVET014",
                    severity="info",
                    title="PCIe link currently below max generation",
                    detail=(
                        f"{label} is running at PCIe Gen{rec.pcie_gen_current} "
                        f"(max Gen{rec.pcie_gen_max}). This is normal at idle due to ASPM "
                        "power saving; verify under active load if bandwidth looks capped."
                    ),
                    auto_fixable=False,
                )
            )

        uncorr = (rec.ecc_uncorrected_volatile or 0) + (rec.ecc_uncorrected_aggregate or 0)
        if uncorr > 0:
            findings.append(
                DiagnosticFinding(
                    code="GPUVET015",
                    severity="error",
                    title="Uncorrected GPU ECC memory errors detected",
                    detail=(
                        f"{label} reports {uncorr} uncorrected DRAM ECC error(s) "
                        f"(volatile={rec.ecc_uncorrected_volatile or 0}, "
                        f"aggregate={rec.ecc_uncorrected_aggregate or 0}). "
                        "Training runs may silently corrupt or crash with Xid errors."
                    ),
                    fix_command=(
                        "Inspect `nvidia-smi -q -d ECC,PAGE_RETIREMENT` and schedule RMA/drain."
                    ),
                    auto_fixable=False,
                )
            )

        if (
            rec.bar1_total_mb is not None
            and rec.vram_total_mb is not None
            and rec.vram_total_mb >= 4096
            and rec.bar1_total_mb <= 256
        ):
            findings.append(
                DiagnosticFinding(
                    code="GPUVET016",
                    severity="info",
                    title="Resizable BAR (ReBAR) appears disabled",
                    detail=(
                        f"{label} exposes a {rec.bar1_total_mb} MiB BAR1 window for "
                        f"{rec.vram_total_mb} MiB VRAM. Enabling Resizable BAR / Above 4G "
                        "Decoding can improve large texture streaming and CPU-to-GPU copies."
                    ),
                    auto_fixable=False,
                )
            )

    return findings
