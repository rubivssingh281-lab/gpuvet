"""Tests for multi-GPU consistency, live-slope thermal headroom, and VRAM contention."""

from __future__ import annotations

import unittest

from gpuvet.models import GPUDevice
from gpuvet.monitor import (
    GPUProcessUsage,
    analyze_vram_contention,
    check_multi_gpu_consistency,
    predict_thermal_headroom,
)


class TestMonitor(unittest.TestCase):
    def test_multi_gpu_flags_mixed_cards(self) -> None:
        devices = [
            GPUDevice(
                index=0,
                name="RTX 4090",
                vendor="NVIDIA",
                vram_total_mb=24576,
                compute_capability="8.9",
            ),
            GPUDevice(
                index=1,
                name="RTX 3060",
                vendor="NVIDIA",
                vram_total_mb=12288,
                compute_capability="8.6",
            ),
        ]
        findings = check_multi_gpu_consistency(devices)
        self.assertEqual(findings[0].code, "GPUVET010")
        self.assertIn("non-determinism", findings[0].title)

    def test_multi_gpu_homogeneous_is_ok(self) -> None:
        devices = [
            GPUDevice(
                index=0,
                name="RTX 4090",
                vendor="NVIDIA",
                vram_total_mb=24576,
                compute_capability="8.9",
            ),
            GPUDevice(
                index=1,
                name="RTX 4090",
                vendor="NVIDIA",
                vram_total_mb=24576,
                compute_capability="8.9",
            ),
        ]
        findings = check_multi_gpu_consistency(devices)
        self.assertEqual(findings[0].code, "GPUVET000")

    def test_thermal_headroom_predicts_minutes_from_live_slope(self) -> None:
        # +1 deg C every 30 seconds => +2 deg C/min; from 67 C to 87 C => ~10 min
        samples = [(0.0, 65.0), (30.0, 66.0), (60.0, 67.0)]
        pred = predict_thermal_headroom(samples, slowdown_temp_c=87.0)
        self.assertEqual(pred.status, "warming")
        self.assertIsNotNone(pred.minutes_to_throttle)
        assert pred.minutes_to_throttle is not None
        self.assertAlmostEqual(pred.minutes_to_throttle, 10.0, places=1)

    def test_thermal_headroom_stable_when_flat(self) -> None:
        samples = [(0.0, 52.0), (30.0, 52.0), (60.0, 52.0)]
        pred = predict_thermal_headroom(samples, slowdown_temp_c=87.0)
        self.assertEqual(pred.status, "stable")
        self.assertIsNone(pred.minutes_to_throttle)

    def test_vram_contention_flags_starvation(self) -> None:
        procs = [
            GPUProcessUsage(pid=7733, name="vllm", used_mb=14000),
            GPUProcessUsage(pid=4821, name="train.py", used_mb=2000),
        ]
        report = analyze_vram_contention(total_vram_mb=16384, processes=procs)
        self.assertIsNotNone(report.starvation_warning)
        assert report.starvation_warning is not None
        self.assertIn("PID 7733", report.starvation_warning)
        self.assertIn("PID 4821", report.starvation_warning)
