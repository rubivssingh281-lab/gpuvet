"""Unit tests for Prometheus exposition format metrics exporter."""

from __future__ import annotations

import unittest

from gpuvet.metrics_export import render_prometheus_metrics
from gpuvet.models import DiagnosticFinding, Fingerprint, GPUDevice


class TestMetricsExport(unittest.TestCase):
    def test_renders_valid_prometheus_metrics(self) -> None:
        fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-31T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            devices=[
                GPUDevice(
                    index=0,
                    name="NVIDIA GeForce RTX 5070 Laptop GPU",
                    vendor="nvidia",
                    vram_total_mb=8151,
                    vram_used_mb=512,
                    temperature_c=46,
                    power_draw_w=27.5,
                )
            ],
            findings=[
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title="Shadowed DLL",
                    detail="PATH shadow.",
                )
            ],
        )
        out = render_prometheus_metrics(fp)
        self.assertIn('gpuvet_health_score{backend="cuda"} 88', out)
        self.assertIn('gpuvet_findings_total{severity="warn"} 1', out)
        self.assertIn('gpuvet_gpu_temperature_celsius{index="0"', out)
        self.assertIn("27.50", out)


if __name__ == "__main__":
    unittest.main()
