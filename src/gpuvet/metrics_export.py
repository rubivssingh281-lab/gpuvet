"""Prometheus exposition format (text/plain; version=0.0.4) exporter for GPU health."""

from __future__ import annotations

from gpuvet.health_score import compute_health_score
from gpuvet.models import Fingerprint


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_prometheus_metrics(fp: Fingerprint) -> str:
    """Render a Fingerprint and its composite health score in Prometheus text format."""
    score_rep = compute_health_score(fp.findings)
    lines: list[str] = [
        "# HELP gpuvet_health_score Composite GPU environment health score (0-100).",
        "# TYPE gpuvet_health_score gauge",
        f'gpuvet_health_score{{backend="{_escape_label(fp.backend)}"}} {score_rep.score}',
        "# HELP gpuvet_findings_total Active diagnostic findings grouped by severity.",
        "# TYPE gpuvet_findings_total gauge",
        f'gpuvet_findings_total{{severity="error"}} {score_rep.error_count}',
        f'gpuvet_findings_total{{severity="warn"}} {score_rep.warn_count}',
        f'gpuvet_findings_total{{severity="info"}} {score_rep.info_count}',
        "# HELP gpuvet_gpu_vram_total_bytes Total GPU VRAM in bytes.",
        "# TYPE gpuvet_gpu_vram_total_bytes gauge",
        "# HELP gpuvet_gpu_vram_used_bytes Used GPU VRAM in bytes.",
        "# TYPE gpuvet_gpu_vram_used_bytes gauge",
        "# HELP gpuvet_gpu_temperature_celsius GPU temperature in Celsius.",
        "# TYPE gpuvet_gpu_temperature_celsius gauge",
        "# HELP gpuvet_gpu_power_draw_watts GPU power draw in watts.",
        "# TYPE gpuvet_gpu_power_draw_watts gauge",
    ]

    for dev in fp.devices:
        labels = f'index="{dev.index}",name="{_escape_label(dev.name)}"'
        if dev.vram_total_mb is not None:
            lines.append(f"gpuvet_gpu_vram_total_bytes{{{labels}}} {dev.vram_total_mb * 1048576}")
        if dev.vram_used_mb is not None:
            lines.append(f"gpuvet_gpu_vram_used_bytes{{{labels}}} {dev.vram_used_mb * 1048576}")
        if dev.temperature_c is not None:
            lines.append(f"gpuvet_gpu_temperature_celsius{{{labels}}} {dev.temperature_c}")
        if dev.power_draw_w is not None:
            lines.append(f"gpuvet_gpu_power_draw_watts{{{labels}}} {dev.power_draw_w:.2f}")

    return "\n".join(lines) + "\n"
