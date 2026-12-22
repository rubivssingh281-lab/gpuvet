"""Unit tests for benchmark history persistence and regression detection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.bench_history import compare_bench_runs, load_bench_history, record_bench_run


class TestBenchHistory(unittest.TestCase):
    def test_record_load_and_detect_tflops_and_fps_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = Path(tmp) / "bench_history.jsonl"
            record_bench_run(
                {
                    "device_name": "RTX 5070 Laptop",
                    "ai": {"fp16_tflops": 42.0, "vram_bandwidth_gbs": 380.0},
                    "gaming": {"avg_fps": 140.0, "p1_low_fps": 115.0},
                    "telemetry": {"peak_temp_c": 70.0},
                },
                profile="both",
                history_path=hist_path,
            )
            record_bench_run(
                {
                    "device_name": "RTX 5070 Laptop",
                    "ai": {"fp16_tflops": 33.0, "vram_bandwidth_gbs": 372.0},
                    "gaming": {"avg_fps": 135.0, "p1_low_fps": 95.0},
                    "telemetry": {"peak_temp_c": 82.0},
                },
                profile="both",
                history_path=hist_path,
            )
            history = load_bench_history(hist_path)
            self.assertEqual(len(history), 2)
            # newest first -> history[1] is baseline, history[0] is current
            report = compare_bench_runs(history[1], history[0], regression_threshold_pct=10.0)
            self.assertTrue(report.has_regression)
            regressed = {d.metric for d in report.deltas if d.regressed}
            self.assertIn("ai_fp16_tflops", regressed)
            self.assertIn("gaming_p1_low_fps", regressed)
            self.assertIn("peak_temp_c", regressed)
            self.assertIn("REGRESSION DETECTED", report.format_text())
