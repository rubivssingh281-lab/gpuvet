"""Tests for Heavy AI/ML and Heavy Gaming hardware benchmark suites."""

from __future__ import annotations

import json
import unittest

from gpuvet.bench_suite import (
    AIMetrics,
    GamingMetrics,
    evaluate_suite_verdicts,
    run_hardware_suite,
    summarize_telemetry,
)


class TestBenchSuite(unittest.TestCase):
    def test_summarize_telemetry_detects_clock_drop(self) -> None:
        rows = [
            (95.0, 68, 2500),
            (110.0, 76, 2300),
            (112.0, 82, 2000),
        ]
        summary = summarize_telemetry(rows)
        self.assertEqual(summary.peak_power_w, 112.0)
        self.assertEqual(summary.peak_temp_c, 82)
        self.assertEqual(summary.max_clock_mhz, 2500)
        self.assertEqual(summary.min_clock_mhz, 2000)
        self.assertIsNotNone(summary.clock_drop_pct)
        assert summary.clock_drop_pct is not None
        self.assertAlmostEqual(summary.clock_drop_pct, 20.0, places=1)

    def test_verdicts_flag_stutter_and_throttling(self) -> None:
        telemetry = summarize_telemetry([(115.0, 86, 2400), (115.0, 88, 1900)])
        verdicts = evaluate_suite_verdicts(
            vram_total_mb=8151,
            ai=AIMetrics(fp16_tflops=40.0, vram_bandwidth_gbps=384.0),
            gaming=GamingMetrics(
                fp32_tflops=21.0, frame_p50_ms=4.0, frame_p99_ms=5.4, frame_jitter_pct=35.0
            ),
            telemetry=telemetry,
        )
        joined = " ".join(verdicts)
        self.assertIn("Compact (8151 MB)", joined)
        self.assertIn("High stutter", joined)
        self.assertIn("throttling", joined)

    def test_run_hardware_suite_end_to_end_with_mocked_runner(self) -> None:
        fake_payload = {
            "fp16_tflops": 40.5,
            "vram_bandwidth_gbps": 360.0,
            "pcie_h2d_gbps": 24.5,
            "pcie_d2h_gbps": 23.1,
            "sdpa_latency_ms": 1.42,
            "fp32_tflops": 20.8,
            "frame_p50_ms": 3.2,
            "frame_p99_ms": 3.35,
            "frame_jitter_pct": 4.7,
            "frames_measured": 90,
        }

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "nvidia-smi":
                if "--query-gpu=name" in cmd:
                    return 0, "NVIDIA GeForce RTX 5070 Laptop GPU\n", ""
                if len(cmd) == 1:
                    return 0, "Driver Version: 621.47  CUDA Version: 13.5\n", ""
                if "--query-gpu=power.draw,temperature.gpu,clocks.current.graphics" in cmd:
                    return 0, "105.0, 71, 2400\n", ""
                return (
                    0,
                    "0, NVIDIA GeForce RTX 5070 Laptop GPU, 621.47, 8151, 512, 55, 45.0, 12.0\n",
                    "",
                )
            if "-c" in cmd:
                return 0, json.dumps(fake_payload) + "\n", ""
            return 1, "", ""

        report = run_hardware_suite(profile="both", duration_sec=0.5, runner=fake_runner)
        self.assertEqual(report.profile, "both")
        self.assertIsNotNone(report.ai)
        self.assertIsNotNone(report.gaming)
        assert report.ai is not None and report.gaming is not None
        self.assertAlmostEqual(report.ai.vram_bandwidth_gbps or 0.0, 360.0)
        self.assertAlmostEqual(report.gaming.frame_jitter_pct or 0.0, 4.7)
        text = report.format_report()
        self.assertIn("Heavy AI/ML Attributes", text)
        self.assertIn("Heavy Gaming Attributes", text)
        self.assertIn("Hardware Verdict", text)
